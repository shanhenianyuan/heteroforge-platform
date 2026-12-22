"""Static, dataflow-driven extraction. Never execute a model or import remote code."""

import hashlib
import math
from collections import defaultdict
from .execution_atoms import dump, digest
from .model_hardware_profiles import build_unified_model_ir


def onnx_document(raw):
    """Offline conversion of a self-contained ONNX export to typed platform IR."""
    import onnx
    from onnx import helper, numpy_helper, TensorProto as T

    if not 0 < len(raw) <= 512 * 1024**2:
        raise ValueError("expected a bounded, self-contained ONNX file")
    model = onnx.load_from_string(raw)
    if any(x.external_data or x.data_location == T.EXTERNAL for x in model.graph.initializer):
        raise ValueError("external weights require a separate verified importer")
    onnx.checker.check_model(model)
    graph = onnx.shape_inference.infer_shapes(model, strict_mode=True).graph
    opsets = {x.domain: x.version for x in model.opset_import}
    dtypes = {T.FLOAT: "fp32", T.FLOAT16: "fp16", T.DOUBLE: "fp64", T.BFLOAT16: "bf16"}
    tensors = {}
    for t in [*graph.input, *graph.value_info, *graph.output]:
        tt = t.type.tensor_type
        tensors[t.name] = {
            "shape": [d.dim_value or None for d in tt.shape.dim],
            "dtype": dtypes.get(tt.elem_type, "unknown"),
        }
    for w in graph.initializer:
        spec = {"shape": list(w.dims), "dtype": dtypes.get(w.data_type, "unknown"), "constant": True}
        if math.prod(w.dims) == 1 and spec["dtype"] != "unknown":
            spec["scalar"] = float(numpy_helper.to_array(w).item())
        tensors[w.name] = spec
    nodes = []
    for i, n in enumerate(graph.node):
        attrs = {}
        for a in n.attribute:
            if a.type in (a.INT, a.INTS, a.FLOAT):
                attrs[a.name] = helper.get_attribute_value(a)
            else:
                attrs[a.name] = "opaque"
        spec = tensors.get(n.output[0], {}) if n.output else {}
        nodes.append(
            dict(
                id=f"op{i}",
                op_type=n.op_type,
                domain=n.domain or "ai.onnx",
                opset_version=opsets[n.domain],
                inputs=list(n.input),
                outputs=list(n.output),
                attributes=attrs,
                dtype=spec.get("dtype", "unknown"),
                shape=spec.get("shape"),
            )
        )
    return {
        "model_artifact_hash": hashlib.sha256(raw).hexdigest(),
        "nodes": nodes,
        "tensors": tensors,
        "graph_inputs": [x.name for x in graph.input],
        "graph_outputs": [x.name for x in graph.output],
    }


def extract(doc):
    if not isinstance(doc, dict) or len(dump(doc).encode()) > 4 * 1024**2:
        raise ValueError("invalid graph or >4 MiB")
    nodes = doc.get("nodes")
    if not isinstance(nodes, list) or not 1 <= len(nodes) <= 2000 or doc.get("control_flow"):
        raise ValueError("expected a static exported graph with 1..2000 operators")
    ts = doc["tensors"]
    producers = {}
    consumers = defaultdict(list)
    inputs = set(doc["graph_inputs"])
    outputs = set(doc["graph_outputs"])
    if not outputs or not isinstance(ts, dict):
        raise ValueError("missing graph outputs or tensor metadata")
    constants = {k for k, v in ts.items() if v.get("constant") is True}
    bound = inputs | constants
    for n in nodes:
        if (
            not isinstance(n.get("inputs"), list)
            or not isinstance(n.get("outputs"), list)
            or not all(isinstance(t, str) for t in n["inputs"] + n["outputs"])
        ):
            raise ValueError("typed tensor names required")
        if not isinstance(n.get("id"), str) or not n["id"].strip() or n["id"] != n["id"].strip():
            raise ValueError("invalid node id")
        for name in n["outputs"]:
            if not name:
                continue
            if name in producers or name in inputs or name in constants:
                raise ValueError("duplicate tensor producer")
            producers[name] = n
    edges = []
    for n in nodes:
        for t in n["inputs"]:
            if not t:
                continue
            if t in producers:
                edges.append(dict(source=producers[t]["id"], target=n["id"], tensor=t))
            elif t not in bound:
                raise ValueError("unbound tensor")
            consumers[t].append(n)
    if not outputs <= producers.keys() or len(edges) > 10000:
        raise ValueError("invalid graph boundary")
    if doc.get("edges") and {(e["source"], e["target"]) for e in doc["edges"]} != {
        (e["source"], e["target"]) for e in edges
    }:
        raise ValueError("edges disagree with tensor dataflow")
    # Tensor names are not node ids. Only the SSA-derived edges are authoritative.
    build_unified_model_ir({}, {"nodes": [dict(n, inputs=[]) for n in nodes], "edges": edges})
    live = set()
    stack = list(outputs)
    while stack:
        n = producers.get(stack.pop())
        if n and n["id"] not in live:
            live.add(n["id"])
            stack.extend(n["inputs"])

    def valid(n, op, arity):
        return (
            n
            and n.get("domain", "ai.onnx") in ("", "ai.onnx")
            and n["op_type"] == op
            and len(n["inputs"]) == arity
            and all(n["inputs"])
            and len(n["outputs"]) == 1
            and not n.get("dynamic")
            and not n.get("precision_constraints")
        )

    def shape(name):
        s = ts.get(name, {}).get("shape")
        if not isinstance(s, list) or not s or any(type(x) != int or x <= 0 for x in s):
            raise ValueError("dynamic or missing shape")
        return s

    def interior(n):
        t = n["outputs"][0]
        return len(consumers[t]) == 1 and t not in outputs

    units = []
    used = set()
    blocked = []
    graph_hash = digest(doc)

    def add(group, names, family, **dimensions):
        tensors = set(names + [x["outputs"][0] for x in group])
        types = {ts.get(t, {}).get("dtype") for t in tensors}
        if len(types) != 1 or not types <= {"fp16", "fp32", "fp64", "bf16"}:
            raise ValueError("mixed or unknown precision")
        if any(x["id"] in used for x in group):
            raise ValueError("overlapping subgraph")
        unit = dict(
            nodes=[x["id"] for x in group],
            inputs=names,
            output=group[-1]["outputs"][0],
            graph_hash=graph_hash,
            model_atom="matmul_semantics" if family == "matmul" else "attention_semantics",
            workload=dict(semantic_family=family, dtype=types.pop(), **dimensions),
        )
        unit["unit_id"] = digest(unit)
        units.append(unit)
        used.update(unit["nodes"])

    def attention(group, q, k, v):
        h, d = shape(q)
        length, width = shape(k)
        if width != d or shape(v) != [length, d] or shape(group[-1]["outputs"][0]) != [h, d]:
            raise ValueError("Q/K/V dimensions disagree")
        if dump(doc.get("decode_contracts", {}).get(group[-1]["id"])) != dump(
            {
                "post_rope": True,
                "raw_kv_retained": True,
                "mask": "causal_prefix",
                "query_tokens": 1,
                "kv_heads": 1,
            }
        ):
            raise ValueError("missing explicit single-token post-RoPE causal KV contract")
        add(
            group,
            [q, k, v],
            "attention_decode",
            query_heads=h,
            head_dim=d,
            context_tokens=length,
            **doc["decode_contracts"][group[-1]["id"]],
        )

    # Match larger partitions first. Do not repartition a failed attention match.
    protected = set()
    for out in nodes:
        if out["id"] not in live:
            continue
        try:
            if valid(out, "Attention", 3):
                attrs = out.get("attributes", {})
                if attrs != {"is_causal": 1}:
                    raise ValueError("unsupported attention options")
                q, k, v = out["inputs"]
                sq = shape(q)
                sk = shape(k)
                if (
                    len(sq) != 4
                    or len(sk) != 4
                    or sq[0] != 1
                    or sq[2] != 1
                    or sk[:2] != [1, 1]
                    or sk[-1] != sq[-1]
                    or shape(v) != sk
                    or shape(out["outputs"][0]) != sq
                ):
                    raise ValueError("expected B=1, one KV head and one decode position")
                if dump(doc.get("decode_contracts", {}).get(out["id"])) != dump(
                    {"post_rope": True, "raw_kv_retained": True}
                ):
                    raise ValueError("post-RoPE and KV retention unconfirmed")
                add(
                    [out],
                    [q, k, v],
                    "attention_decode",
                    query_heads=sq[1],
                    head_dim=sq[-1],
                    context_tokens=sk[2],
                    query_tokens=1,
                    kv_heads=1,
                    post_rope=True,
                    raw_kv_retained=True,
                    mask="causal_prefix",
                )
                continue
            if not valid(out, "MatMul", 2):
                continue
            sm = producers.get(out["inputs"][0])
            if not valid(sm, "Softmax", 1):
                continue
            protected.add(out["id"])
            scale = producers.get(sm["inputs"][0])
            if not valid(scale, "Mul", 2):
                raise ValueError("unsupported attention scaling")
            x, y = scale["inputs"]
            if x in constants:
                x, y = y, x
            score = producers.get(x)
            if not valid(score, "MatMul", 2):
                raise ValueError("missing score matmul")
            protected.add(score["id"])
            q, kt = score["inputs"]
            tr = producers.get(kt)
            if not valid(tr, "Transpose", 1) or tr.get("attributes", {}) not in ({}, {"perm": [1, 0]}):
                raise ValueError("invalid key transpose")
            k = tr["inputs"][0]
            v = out["inputs"][1]
            h, d = shape(q)
            length, _ = shape(k)
            attrs = sm.get("attributes", {})
            if (
                any(x.get("attributes") for x in [score, scale, out])
                or set(attrs) - {"axis"}
                or attrs.get("axis", -1) not in (-1, 1)
                or not all(interior(x) for x in [tr, score, scale, sm])
                or shape(kt) != [d, length]
                or any(shape(t["outputs"][0]) != [h, length] for t in [score, scale, sm])
                or y not in constants
                or y in inputs
                or ts[y]["dtype"] != ts[q]["dtype"]
                or not math.isclose(ts[y].get("scalar", 0), 1 / math.sqrt(d), rel_tol=1e-6)
            ):
                raise ValueError("scale, softmax axis, tensor boundary or consumer mismatch")
            attention([tr, score, scale, sm, out], q, k, v)
        except ValueError as e:
            blocked.append({"node": out["id"], "reason": str(e)})
    from .recurrent_depth import recognize

    blocks = recognize(nodes, ts, live, consumers, outputs, inputs, constants, valid, interior)
    occupied = used | protected
    for block in blocks:
        occupied.update(block["nodes"])
        blocked.append(
            {"node": block["nodes"][0], "reason": "recurrent depth requires whole-block validation"}
        )
    for n in nodes:
        if n["id"] not in live or n["id"] in occupied:
            continue
        try:
            if not valid(n, "MatMul", 2) or n.get("attributes"):
                blocked.append({"node": n["id"], "reason": "no supported rewrite"})
                continue
            a, b = n["inputs"]
            m, k = shape(a)
            k2, width = shape(b)
            if k != k2 or shape(n["outputs"][0]) != [m, width]:
                raise ValueError("matmul dimensions disagree")
            add([n], [a, b], "matmul", m=m, n=width, k=k)
        except ValueError as e:
            blocked.append({"node": n["id"], "reason": str(e)})
    return {
        "graph_hash": graph_hash,
        "units": units,
        "blocked": blocked,
        **({"depth_blocks": blocks} if blocks else {}),
        "unreachable": len(nodes) - len(live),
    }


if __name__ == "__main__":
    import sys
    from pathlib import Path

    print(dump(onnx_document(Path(sys.argv[1]).read_bytes())))
