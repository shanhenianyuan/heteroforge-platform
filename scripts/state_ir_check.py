"""Reproduce the mixed-state IR preview locally, without any accelerator."""
import copy
import json
from pathlib import Path

from app.services.model_hardware_profiles import build_unified_model_ir
from app.services.state_ir import compare, transition


def example():
    root = Path(__file__).resolve().parents[1]
    before = json.loads((root / "frontend/src/state-example.json").read_text())
    after = copy.deepcopy(before)
    after["slots"][1]["storage"].update(layout="channel_major", strides=[1, 4])
    remote = dict(after, device="muxi/0")
    steps = []

    def step(event, **kwargs):
        cursor = steps[-1]["cursor"] if steps else None
        item = transition(before, event, "example-request", cursor, **kwargs)
        steps.append(dict(event=event, **item))
        return item["cursor"]

    step("initialize")
    step("update", tokens=3)
    snapshot = step("freeze")
    step("resume")
    step("update", tokens=17)
    step("freeze")
    step("rollback", tokens=3, snapshot=snapshot)
    step("release")
    return dict(
        evidence="synthetic_contract_only",
        before=before, after=after, remote=remote,
        ir=build_unified_model_ir(dict(num_hidden_layers=4, state_manifest=before))["state_ir"],
        hot=compare(before, after, "hot"),
        pd=compare(before, remote, "pd"),
        migration=compare(before, remote, "migration"),
        lifecycle=steps,
    )


if __name__ == "__main__":
    print(json.dumps(example(), ensure_ascii=False, indent=2))
