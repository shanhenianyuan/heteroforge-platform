import pytest
from app.services.request_lengths import measure, NAMES
from app.services.serving_monitor import advise
from test_serving_v130 import cfg


def hist(engine="vllm", side=0, counts=(0, 0, 0), replica="a", model="abc", total=None):
    metric = engine + ":" + NAMES[engine][side]
    labels = f'model_name="{model}",replica="{replica}"'
    return "".join(
        f'{metric}_bucket{{{labels},le="{le}"}} {n}\n'
        for le, n in zip((128, 4096, "+Inf"), counts)
    ) + (f"{metric}_sum{{{labels}}} {total}\n" if total != None else "")


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
def test_pair(engine):
    c = cfg(engine=engine)
    old = hist(engine, total=0) + hist(engine, 1) + hist(engine, replica="b", total=0)
    new = (
        hist(engine, counts=(85, 85, 95), total=50800)
        + hist(engine, 1, (100, 100, 100))
        + hist(engine, replica="b", counts=(5, 5, 5), total=200)
        + hist(engine, model="other", counts=(50, 50, 50))
    )
    d = measure(c, old, new, 60)
    assert d["input"]["bands"] == [[0, 128, 90], [4097, None, 10]]
    assert d["input"]["mean"] == 510 and d["output"]["mean"] is None
    assert d["output"]["quantiles"]["99"] == [0, 128]
    assert (
        "4097"
        in advise(c, dict(lengths=d, probe=dict(trigger=True, metric="ttft_ms")))[1]
    )


def test_invalid():
    def status(x, y):
        return measure(cfg(), x, y, 5)["input"]["status"]

    assert status(hist(), hist()) == "idle"
    assert status(hist(), hist(replica="b")) == "changed"
    assert status(hist(counts=(0, 2, 5)), hist()) == "reset"
    assert status(hist(), hist(counts=(4, 1, 2))) == "invalid"
    assert status(hist(), hist() + hist()) == "invalid"
    assert status(hist(), "") == "missing"
    assert status(hist(counts=(0, 3, 3)), hist(counts=(3, 4, 4))) == "invalid"
