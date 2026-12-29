"""Small deterministic linker. Only local factories can supply executable units."""

from contextlib import contextmanager
from dataclasses import dataclass
from threading import RLock
from types import MappingProxyType
from typing import Literal
from .execution_atoms import digest

ABI = "hf.engine/1"


@dataclass(frozen=True)
class Unit:
    name: str
    package: str
    version: str
    kind: Literal["state", "logic"]
    needs: tuple[str, ...]
    parameters: dict
    abi: str = ABI


def link(units, root="dispatch"):
    by_name = {u.name: u for u in units}
    if not 1 <= len(units) <= 64 or len(by_name) != len(units):
        raise ValueError("duplicate or oversized assembly")
    ordered = {}
    visiting = set()

    def visit(name):
        if name in ordered:
            return ordered[name]["id"]
        if name in visiting or name not in by_name:
            raise ValueError("cyclic or missing dependency: " + name)
        u = by_name[name]
        if (
            u.abi != ABI
            or u.kind not in ("logic", "state")
            or not u.package
            or not u.version
            or len(set(u.needs)) != len(u.needs)
        ):
            raise ValueError("invalid unit contract")
        visiting.add(name)
        deps = {dep: visit(dep) for dep in sorted(u.needs)}
        visiting.remove(name)
        if u.kind == "state" and any(by_name[d].kind != "state" for d in deps):
            raise ValueError("state cannot depend on replaceable logic")
        record = dict(
            name=name,
            package=u.package,
            version=u.version,
            kind=u.kind,
            depends=deps,
            parameters=u.parameters,
            abi=ABI,
        )
        ordered[name] = {**record, "id": digest(record)}
        return ordered[name]["id"]

    visit(root)
    if len(ordered) != len(units):
        raise ValueError("unreachable package")
    body = dict(abi=ABI, root=root, units=list(ordered.values()))
    return {**body, "lock": digest(body)}


def verify(lock):
    rebuilt = link(
        [
            Unit(
                u["name"],
                u["package"],
                u["version"],
                u["kind"],
                tuple(u["depends"]),
                u["parameters"],
                u["abi"],
            )
            for u in lock["units"]
        ],
        lock["root"],
    )
    if digest(rebuilt) != digest(lock):
        raise ValueError("package lock drift")


def delta(previous, current):
    verify(current)
    if previous:
        verify(previous)
    old = {x["name"]: x for x in (previous or {}).get("units", [])}
    new = {x["name"]: x for x in current["units"]}
    keep = sorted(k for k in new if k in old and new[k]["id"] == old[k]["id"])
    changed = sorted((set(new) | set(old)) - set(keep))
    cold = any(
        item[k]["kind"] == "state" for k in changed for item in (old, new) if k in item
    )
    return dict(
        reuse=keep,
        replace=changed,
        mode="initial"
        if not previous
        else "rebuild"
        if cold
        else "switch"
        if changed
        else "reuse",
    )


class Microkernel:
    """Single-writer, scoped binding. State and durable artifacts belong to the host."""

    def __init__(self):
        self._guard = RLock()
        self._current = None
        self._objects = {}
        self._busy = False

    @contextmanager
    def activate(self, lock, factories):
        from copy import deepcopy

        with self._guard:
            if self._busy:
                raise RuntimeError("active assembly")
            lock = deepcopy(lock)
            change = delta(self._current, lock)
            if change["mode"] == "rebuild":
                raise ValueError("new resident state required")
            self._busy = True
            staged = {}
            try:
                for unit in lock["units"]:
                    name = unit["name"]
                    if name in change["reuse"]:
                        staged[name] = self._objects[name]
                    else:
                        factory = factories.get((unit["package"], unit["version"]))
                        if not factory:
                            raise ValueError("uninstalled package: " + unit["package"])
                        deps = MappingProxyType({d: staged[d] for d in unit["depends"]})
                        staged[name] = factory(deepcopy(unit["parameters"]), deps)
                        if staged[name] is None:
                            raise ValueError("empty binding")
                yield staged[lock["root"]], change
                self._objects = staged
                self._current = lock
            finally:
                self._busy = False
