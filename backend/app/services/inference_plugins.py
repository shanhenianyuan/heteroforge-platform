"""Declarative, project-scoped inference plugins. No imports or shell in a manifest."""

import json
from typing import Annotated, Literal

from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import Version
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..models import InferencePlugin as Row
from ..models import Project
from .algorithm_atoms import _catalog, _hash
from .execution_atoms import digest, dump

Hash = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Name = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_.-]{0,95}$")]
Names = Annotated[list[Name], Field(min_length=1, max_length=32)]
Label = Annotated[str, Field(min_length=1, max_length=120)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Scope(Strict):
    atoms: Names
    dtypes: Names
    models: list[Hash] = Field(default_factory=list, max_length=32)
    vendors: list[Label] = Field(min_length=1, max_length=32)
    devices: list[Label] = Field(default_factory=list, max_length=32)
    engine: Name
    versions: Label


class Tests(Strict):
    max_abs: float = Field(ge=0, le=1e6)
    max_kl: float = Field(ge=0, le=100)
    max_accuracy_drop: float = Field(ge=0, le=1)
    min_samples: int = Field(ge=32, le=100000000)


class Baseline(Strict):
    reference: Hash
    engine_config: Hash
    metric: Literal["request_p95_ms", "ttft_p95_ms", "requests_per_second", "goodput_rps"]
    min_speedup: float = Field(gt=0, le=1000)


class Kernel(Strict):
    kind: Literal["kernel"]
    backend: Name
    tiles: list[int] = Field(min_length=1, max_length=16)
    knowledge: Hash | None = None
    fusion: Literal["none", "local"] = "none"


class Algorithm(Strict):
    kind: Literal["algorithm"]
    algorithms: Names


class Memory(Strict):
    kind: Literal["memory"]
    prefetch_blocks: int | None = Field(default=None, ge=1, le=256)
    components: list[Literal["prefix", "paged", "tiered", "kv_fp8", "rolling_state"]] = Field(
        min_length=1, max_length=5
    )


class Scheduler(Strict):
    kind: Literal["scheduler"]
    recipe_hash: Hash | None = None
    experiment_hash: Hash | None = None
    policy: Literal["priority", "fcfs"]
    prefill: Literal["full", "chunked", "pipeline_prefill"]
    max_batch: int = Field(ge=1, le=8192)
    decode: Literal["dynamic_batch", "single", "speculative"]


class Communication(Strict):
    kind: Literal["communication"]
    parallel: Literal["tp", "ep", "pp"]
    overlap: bool = False


class Graph(Strict):
    kind: Literal["graph"]
    mode: Literal["eager", "graph_capture"]
    rewrite: Literal["none", "fuse_bias"] = "none"


class Hardware(Strict):
    kind: Literal["hardware"]
    backend: Literal["nvidia", "ascend", "muxi", "mthreads", "native", "cpu"]


class Patch(Strict):
    tree: Hash
    file: Annotated[
        str, Field(pattern=r"^[a-zA-Z0-9_-]+(/[a-zA-Z0-9_-]+)*\.(py|cu|cpp|h|cc|cuh)$", max_length=220)
    ]
    before: Hash
    after: Hash
    find: Annotated[str, Field(min_length=1, max_length=8192)]
    replace: Annotated[str, Field(max_length=8192)]


class Plugin(Strict):
    api: Literal["heteroforge.inference/v1"]
    name: Name
    version: Annotated[
        str, Field(pattern=r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$", max_length=40)
    ]
    scope: Scope
    tests: Tests
    baseline: Baseline
    depends: list[Hash] = Field(max_length=16)
    conflicts: list[Name] = Field(max_length=32)
    rollback: Literal["restore_baseline"]
    effect: Annotated[
        Kernel | Algorithm | Memory | Scheduler | Communication | Graph | Hardware,
        Field(discriminator="kind"),
    ]
    patch: Patch | None = None

    @model_validator(mode="after")
    def validate_definition(self):
        try:
            spec = SpecifierSet(self.scope.versions)
        except InvalidSpecifier as e:
            raise ValueError("invalid engine compatibility range") from e
        if not str(spec) or not any(x.operator in {">=", ">", "==", "~="} for x in spec):
            raise ValueError("pin minimum engine version")
        if self.patch:
            if (
                self.scope.versions != "==" + str(next(iter(spec)).version)
                or len(spec) != 1
                or any(x.operator != "==" or "*" in x.version for x in spec)
                or self.scope.engine == "cpu-linear"
            ):
                raise ValueError("patch requires an exact external engine version")
            if self.patch.before == self.patch.after:
                raise ValueError("empty patch")
        if isinstance(self.effect, Algorithm) and not set(self.effect.algorithms) <= _catalog().keys():
            raise ValueError("unknown algorithm")
        if isinstance(self.effect, Kernel) and not set(self.effect.tiles) <= {16, 32, 64, 128}:
            raise ValueError("unsupported tile")
        if len(set(self.depends)) != len(self.depends) or self.name in self.conflicts:
            raise ValueError("invalid dependency list")
        return self


def parse(data):
    if len(dump(data).encode()) > 65536:
        raise ValueError("plugin exceeds 64 KiB")
    return Plugin.model_validate(data).model_dump(exclude_none=True)


def get(db, pid, key):
    row = db.get(Row, (pid, _hash(key, "plugin digest")))
    if row is None:
        raise ValueError("plugin absent from this project")
    m = parse(json.loads(row.manifest_json))
    if digest(m) != key or (m["name"], m["version"]) != (row.name, row.version):
        raise ValueError("plugin integrity failure")
    return m


def resolve(db, pid, roots):
    if not isinstance(roots, list) or not 1 <= len(roots) <= 16:
        raise ValueError("expected 1..16 plugin digests")
    ordered = {}
    visiting = set()
    names = set()
    kinds = set()

    def visit(key):
        _hash(key, "plugin digest")
        if key in ordered:
            return
        if key in visiting or len(visiting) + len(ordered) >= 16:
            raise ValueError("cyclic or excessive plugin dependencies")
        visiting.add(key)
        m = get(db, pid, key)
        for dep in m["depends"]:
            visit(dep)
        if m["name"] in names or m["effect"]["kind"] in kinds:
            raise ValueError("duplicate plugin name or hook")
        names.add(m["name"])
        kinds.add(m["effect"]["kind"])
        visiting.remove(key)
        ordered[key] = m

    for key in roots:
        visit(key)
    if any(names.intersection(m["conflicts"]) for m in ordered.values()):
        raise ValueError("incompatible plugins")
    if sum("patch" in m for m in ordered.values()) > 1:
        raise ValueError("one reviewed patch per overlay")
    return [{"digest": k, "manifest": m} for k, m in ordered.items()]


def register(db, pid, data):
    if not db.get(Project, pid):
        raise ValueError("unknown project")
    m = parse(data)
    key = digest(m)
    row = db.query(Row).filter_by(project_id=pid, name=m["name"], version=m["version"]).first()
    if row and row.digest != key:
        raise ValueError("immutable plugin version already exists")
    with db.begin_nested():
        if not row:
            db.add(
                Row(project_id=pid, digest=key, name=m["name"], version=m["version"], manifest_json=dump(m))
            )
            db.flush()
        resolve(db, pid, [key])
    return {"digest": key, "manifest": m, "status": "research_only"}


def action(db, pid, args, read_only):
    op = args["action"]
    if op == "plugin_derive":
        from .evolution_governance import active

        knowledge = active(db, pid, _hash(args["digest"], "knowledge"))
        return {
            "source": knowledge["digest"],
            "status": "research_only",
            "assets": derive(knowledge["implementation"]),
        }
    if op == "plugin_schema":
        return Plugin.model_json_schema()
    if op == "plugin_list":
        return [
            {
                "digest": r.digest,
                "name": r.name,
                "version": r.version,
                "kind": json.loads(r.manifest_json)["effect"]["kind"],
            }
            for r in db.query(Row)
            .filter_by(project_id=pid)
            .order_by(Row.created_at.desc(), Row.digest)
            .limit(200)
        ]
    if op == "plugin_resolve":
        return resolve(db, pid, args["plugins"])
    if op == "plugin_register" and not read_only:
        return register(db, pid, args["manifest"])
    raise ValueError("operator endpoint required or unknown plugin action")


def requirements(stack):
    out = set()
    for entry in stack:
        e = entry["manifest"]["effect"]
        k = e["kind"]
        if k == "scheduler":
            out.update([e["policy"], e["prefill"], e["decode"]])
        if k == "memory":
            out.update(e["components"])
        if k == "communication":
            out.add(e["parallel"])
        if k == "hardware":
            out.add(e["backend"])
        if k == "graph":
            out.add(e["mode"])
    return out


def privileged_hook(e):
    return bool(e.get("overlap") or e.get("rewrite") == "fuse_bias" or e.get("prefetch_blocks"))


def batch_limit(stack):
    return min([8192] + [item["manifest"]["effect"].get("max_batch", 8192) for item in stack])


def constrain(stack, hw, unit, work, search, settings):
    from .engine_synthesis import inventory

    s = dict(settings)
    cap = inventory(hw, unit)
    for item in stack:
        m = item["manifest"]
        a = m["scope"]
        b = m["baseline"]
        e = m["effect"]
        engine = a["engine"]
        if (
            s.get("engine", "auto") not in ("auto", engine)
            or engine not in cap
            or ("patch" in m and a["versions"] != "==" + cap[engine]["version"])
            or not SpecifierSet(a["versions"]).contains(Version(cap[engine]["version"]), prereleases=True)
        ):
            raise ValueError("incompatible engine version")
        if (
            unit["model_atom"] not in a["atoms"]
            or work["dtype"] not in a["dtypes"]
            or hw.vendor not in a["vendors"]
            or (a["devices"] and hw.name not in a["devices"])
            or (a["models"] and work["model_artifact_hash"] not in a["models"])
        ):
            raise ValueError("incompatible model or hardware")
        if (
            b["reference"] != work["baseline_implementation_hash"]
            or b["engine_config"] != work["engine_config_hash"]
        ):
            raise ValueError("plugin baseline changed")
        if privileged_hook(e) and item["digest"] not in cap[engine].get("hooks", []):
            raise ValueError("unregistered executable hook")
        if "patch" in m and item["digest"] not in cap[engine].get("hooks", []):
            raise ValueError("unregistered patch")
        s["engine"] = engine
        if e["kind"] == "algorithm":
            search["supported"] = {k: v for k, v in search["supported"].items() if k in e["algorithms"]}
        if e["kind"] == "kernel":
            for domain in search["supported"].values():
                d = domain["execution"]
                for key, values in [
                    ("backend", [e["backend"]]),
                    ("tile", e["tiles"]),
                    ("fusion", [e["fusion"]]),
                ]:
                    d[key] = [v for v in d[key] if v in values]
            search["supported"] = {
                k: v for k, v in search["supported"].items() if all(v["execution"].values())
            }
    if not search["supported"]:
        raise ValueError("empty plugin algorithm or kernel domain")
    if not isinstance(s.get("require", []), list) or not all(
        isinstance(x, str) for x in s.get("require", [])
    ):
        raise ValueError("invalid runtime requirements")
    s["require"] = sorted(requirements(stack) | set(s.get("require", [])))
    return s


def bind(space, stack):
    for item in stack:
        pin = item["manifest"]["effect"].get("recipe_hash")
        if pin:
            space["choices"] = [r for r in space["choices"] if digest(r)==pin]
    limit = batch_limit(stack)
    space["choices"] = [c for c in space["choices"] if c["batch"] <= limit]
    if not space["choices"]:
        raise ValueError("no recipe under plugin batch limit")
    space["plugins"] = stack


def receipt(contract, binary):
    ev = contract["evolution"]
    cfg = ev["runtime"]
    ids = [x["digest"] for x in cfg["plugins"]]
    return {
        "applied": ids,
        "removed": ids[::-1],
        "runtime": digest(cfg),
        "binary": binary,
        "source": ev["implementation"]["source_hash"],
        "restored": contract["workload"]["engine_config_hash"],
    }


def validate(contract, result, report, verified):
    cfg = contract["evolution"]["runtime"]
    expected = receipt(contract, result["executed_artifact_hash"])
    if (
        result.get("plugin_receipt") != expected
        or digest(expected) not in verified
        or report["system"]["rollback_regression"] is not True
    ):
        raise ValueError("missing plugin execution or rollback proof")
    if not requirements(cfg["plugins"]) <= set(cfg["components"]):
        raise ValueError("missing plugin component")
    for item in cfg["plugins"]:
        m = item["manifest"]
        t = m["tests"]
        e = m["effect"]
        model = report["model"]
        if digest(m) != item["digest"]:
            raise ValueError("plugin drift")
        if e["kind"] == "kernel":
            x = contract["execution_config"]
            if x["tile"] not in e["tiles"] or any(x[k] != e[k] for k in ["backend", "fusion"]):
                raise ValueError("kernel mismatch")
        if e["kind"] == "algorithm" and contract["algorithm"] not in e["algorithms"]:
            raise ValueError("algorithm mismatch")
        if cfg["batch"] > e.get("max_batch", 8192):
            raise ValueError("batch mismatch")
        if (
            report["operator"]["max_abs"] > t["max_abs"]
            or model["mean_kl"] > t["max_kl"]
            or model["samples"] < t["min_samples"]
            or model["baseline_accuracy"] - model["candidate_accuracy"] > t["max_accuracy_drop"]
        ):
            raise ValueError("plugin numerical gate failed: " + m["name"])
        b = m["baseline"]
        metric = b["metric"]
        base, candidate = [result[x + "_metrics"][metric] for x in ("baseline", "candidate")]
        if (
            min(base, candidate) <= 0
            or (base / candidate if metric.endswith("_ms") else candidate / base) < b["min_speedup"]
        ):
            raise ValueError("plugin performance gate failed: " + m["name"])


def derive(contract):
    """Extract reusable constraints from a previously measured configuration."""
    ev = contract["evolution"]
    cfg = ev.get("runtime")
    if not cfg:
        raise ValueError("knowledge has no runtime")
    if cfg.get("plugins"):
        return cfg["plugins"]
    w = contract["workload"]
    x = contract["execution_config"]
    parts = set(cfg["components"])
    q = ev["model_policy"]
    effects = [
        {"kind": "hardware", "backend": cfg["backend"]},
        {"kind": "algorithm", "algorithms": [contract["algorithm"]]},
        {"kind": "kernel", "backend": x["backend"], "tiles": [x["tile"]], "fusion": x["fusion"]},
        {"kind": "graph", "mode": "eager" if "eager" in parts else "graph_capture"},
        {
            "kind": "scheduler",
            "policy": "priority" if "priority" in parts else "fcfs",
            "prefill": "chunked" if "chunked" in parts else "full",
            "max_batch": cfg["batch"],
            "decode": "speculative"
            if "speculative" in parts
            else "dynamic_batch"
            if "dynamic_batch" in parts
            else "single",
        },
    ]
    memory = sorted(parts & {"prefix", "paged", "tiered", "kv_fp8", "rolling_state"})
    if memory:
        effects.append({"kind": "memory", "components": memory})
    axes = sorted(parts & {"ep", "tp", "pp"})
    if axes:
        effects.append({"kind": "communication", "parallel": axes[0]})
    result = []
    for effect in effects:
        m = parse(
            {
                "api": "heteroforge.inference/v1",
                "name": f"tec.{digest(contract)[:20]}.{effect['kind']}",
                "version": "1.0.0",
                "scope": {
                    "atoms": [contract["model_atom"]],
                    "models": [w["model_artifact_hash"]],
                    "dtypes": [w["dtype"]],
                    "vendors": [contract["hardware"]["vendor"]],
                    "devices": [contract["hardware"]["device_sku"]],
                    "engine": cfg["engine"],
                    "versions": "==" + cfg["version"],
                },
                "tests": {
                    "max_abs": contract["quality_policy"]["operator"]["max_abs"],
                    "max_kl": q["max_mean_kl"],
                    "max_accuracy_drop": q["max_accuracy_drop"],
                    "min_samples": max(q["min_samples"], 32),
                },
                "baseline": {
                    "reference": w["baseline_implementation_hash"],
                    "engine_config": w["engine_config_hash"],
                    "metric": "requests_per_second",
                    "min_speedup": 1.0,
                },
                "effect": effect,
                "depends": [],
                "conflicts": [],
                "rollback": "restore_baseline",
            }
        )
        result.append({"digest": digest(m), "manifest": m})
    return result


def pinned_kernel(db, pid, unit, space):
    """Resolve approved source again at every execution boundary."""
    from .evolution_governance import active

    for x in (space or {}).get("plugins", []):
        effect = x["manifest"]["effect"]
        if not effect.get("knowledge"):
            continue
        c = active(db, pid, effect["knowledge"])["implementation"]
        if c["evolution"]["unit"] != unit or "runtime" not in c["evolution"]:
            raise ValueError("kernel knowledge is not for this graph unit")
        return c
    return None


def matches_kernel(c, seed):
    return all(
        c[k] == seed[k]
        for k in (
            "hardware",
            "model_atom_digest",
            "workload",
            "algorithm",
            "algorithm_digest",
            "algorithm_config",
            "execution_config",
            "execution_atoms",
        )
    )


def matches_engine(cfg, seed):
    old = seed["evolution"]["runtime"]
    return all(
        cfg[k] == old[k]
        for k in (
            "engine",
            "version",
            "backend",
            "profile_hash",
            "inventory_hash",
            "args",
            "components",
            "draft_hash",
        )
    )
