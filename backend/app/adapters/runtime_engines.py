"""Worker integration only. No shell, untrusted import path or remote model code."""

from importlib.metadata import version
from inspect import signature
from pathlib import Path
from ..services.engine_synthesis import engine_args, REVISION
from ..services.execution_atoms import digest


def build_arguments(config, local_model):
    key = config["engine"]
    if key not in {"vllm", "sglang"}:
        raise ValueError("requires a registered native adapter")
    model = Path(local_model).resolve(strict=True)
    if not model.is_dir() or not (model / "config.json").is_file():
        raise ValueError("local model required")
    if version(key) != config["version"]:
        raise ValueError("engine version changed")
    args = engine_args(
        key,
        set(config["components"]),
        config["batch"],
        config["chunk"],
        config["tp"],
        config["pp"],
        config["dp"],
    )
    if config["revision"] != REVISION or args != config["args"]:
        raise ValueError("argument drift")
    if key == "vllm":
        from vllm.engine.arg_utils import EngineArgs as Constructor

        args.update(model=str(model), trust_remote_code=False)
    else:
        from sglang.srt.server_args import ServerArgs as Constructor

        args.update(model_path=str(model), trust_remote_code=False)
    signature(Constructor).bind(**args)
    obj = Constructor(**args)
    if any(getattr(obj, k, None) != v for k, v in args.items()):
        raise ValueError("upstream rewrote the requested configuration")
    return obj


def bind_runtime(contract, local_model, adapter):
    """Adapter is supplied by the trusted hardware Worker, never a user string."""
    ev = contract["evolution"]
    cfg = ev["runtime"]
    if (
        cfg["backend"] != adapter.backend
        or cfg["version"] != adapter.engine_version
        or cfg["engine"] != adapter.engine_key
    ):
        raise ValueError("installed engine not compatible")
    ticket = None
    if "hardware_execution" in ev:
        from ..services.hardware_contract import admission

        ticket = admission(adapter, contract)
        if not callable(getattr(adapter, "bind_execution_ticket", None)):
            raise ValueError("runtime cannot enforce device execution ticket")
        adapter.bind_execution_ticket(ticket)
    elif "graph_capture" in cfg.get("components", []) or cfg.get("revision") == REVISION:
        raise ValueError("unbound production engine; probe and replan")
    args = (
        build_arguments(cfg, local_model)
        if cfg["engine"] in ("vllm", "sglang")
        and not any("patch" in x["manifest"] for x in cfg.get("plugins", []))
        else adapter.native_arguments(cfg, local_model)
    )
    handle = adapter.install_kernel(args, ev["unit"], ev["implementation"])
    if (
        (ticket and getattr(handle, "execution_binding", None) != ticket["binding"])
        or handle.source_hash != ev["implementation"]["source_hash"]
        or handle.unit_id != ev["unit"]["unit_id"]
        or handle.runtime_hash != digest(cfg)
    ):
        handle.close()
        raise ValueError("kernel binding failed")
    return handle


async def stream_replay(handle, requests, deadline_s):
    """Open-loop ingress. Handle yields one token id at a time, never text deltas."""
    import asyncio
    import time

    async def send(i, r):
        target = epoch + r["arrival_ms"] / 1000
        while (delay := target - time.perf_counter()) > 0:
            await asyncio.sleep(delay)
        start = (time.perf_counter() - epoch) * 1000
        output = []
        stamps = []
        async for token in handle.stream(
            i, tuple(r["prompt"]), r["max_new_tokens"], r["priority"], r["tenant"]
        ):
            if type(token) != int or not 0 <= token < 2**24 or len(stamps) >= r["max_new_tokens"]:
                raise ValueError("invalid streaming token")
            stamps.append((time.perf_counter() - epoch) * 1000)
            output.append(token)
        if len(output) != r["max_new_tokens"]:
            raise ValueError("incomplete stream")
        return dict(id=i, start_ms=start, tokens_ms=stamps, output_hash=digest(output))

    async with asyncio.timeout(deadline_s):
        await handle.reset()
        epoch = time.perf_counter()
        async with asyncio.TaskGroup() as tg:
            jobs = [tg.create_task(send(i, r)) for i, r in enumerate(requests)]
    return [j.result() for j in jobs]


async def measure_bound_engine(contract, adapter, local_model, requests, baseline, deadline_s=180):
    """For trusted vendor Workers. Fail on silent fallback, timeout or incomplete replay."""
    from ..services.runtime_trace import describe, summarize, SIDES
    from ..services.algorithm_atoms import _hash
    from contextlib import closing

    config = contract["evolution"]["runtime"]
    if (
        describe(requests) != config["trace"]
        or baseline.runtime_hash != contract["workload"]["engine_config_hash"]
    ):
        raise ValueError("workload or reference mismatch")
    if len({r["tenant"] for r in requests}) > 1 and not adapter.tenant_cache_isolation:
        raise ValueError("tenant isolation required")
    raw = {s: [] for s in SIDES}
    from .plugin_overlay import plugin_session

    with (
        plugin_session(contract, adapter) as session,
        closing(bind_runtime(contract, local_model, session)) as candidate,
    ):
        binary = _hash(candidate.binary_hash, "compiled kernel")
        for rep in range(config["repetitions"] + 1):
            for side in SIDES if rep % 2 else reversed(SIDES):
                handle = baseline if side == "baseline" else candidate
                events = await stream_replay(handle, requests, deadline_s)
                if side == "candidate" and (handle.executed_hash != binary or handle.kernel_calls <= 0):
                    raise ValueError("runtime bypassed the candidate kernel")
                if rep:
                    raw[side].append(events)
        result = dict(
            raw=raw,
            metrics=summarize(raw, config),
            observed_runtime_hash=candidate.runtime_hash,
            executed_artifact_hash=binary,
        )
    if config.get("plugins"):
        from ..services.inference_plugins import receipt

        restored = await stream_replay(baseline, requests, deadline_s)
        if baseline.runtime_hash != contract["workload"]["engine_config_hash"] or (
            [r["output_hash"] for r in restored] != [r["output_hash"] for r in raw["baseline"][0]]
        ):
            raise ValueError("baseline replay failed after teardown")
        result["plugin_receipt"] = receipt(contract, binary)
    return result
