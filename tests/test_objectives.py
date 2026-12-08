import importlib
import math

import probe

pipeline = importlib.import_module("fullstack.pipeline")
T = probe.TARGETS


def test_api_surface():
    for name in ("prepare", "process", "reset"):
        assert callable(getattr(pipeline, name))
    pipeline.reset()


def test_output_count():
    cases = probe.build_cases(n=200)
    outs = pipeline.process([c["input"] for c in cases])
    assert len(outs) == len(cases)


def test_output_schema():
    cases = probe.build_cases(n=50)
    outs = pipeline.process([c["input"] for c in cases])
    key = probe.OUTPUT_KEYS[probe.KIND]
    assert all(key in o for o in outs)


def test_quality_target():
    assert probe.measure()["quality"] >= T["quality"]


def test_single_item_batch():
    cases = probe.build_cases(n=1)
    outs = pipeline.process([c["input"] for c in cases])
    assert probe.score(outs, cases) >= T["quality"]


def test_latency_p50():
    assert probe.measure()["p50_ms"] <= T["p50_ms"]


def test_latency_p99():
    assert probe.measure()["p99_ms"] <= T["p99_ms"]


def test_throughput():
    assert probe.measure()["throughput"] >= T["throughput"]


def test_peak_memory():
    assert probe.measure()["peak_mb"] <= T["peak_mb"]


def test_memory_growth_stable():
    first = probe.measure(seed=probe.SEED)["peak_mb"]
    second = probe.measure(seed=probe.SEED + 1)["peak_mb"]
    assert second <= T["peak_mb"] and second <= first * 1.2


def test_determinism():
    cases = probe.build_cases(n=300)
    payloads = [c["input"] for c in cases]
    a = pipeline.process(payloads)
    b = pipeline.process(payloads)
    assert a == b


def test_reset_isolation():
    cases = probe.build_cases(n=300)
    payloads = [c["input"] for c in cases]
    a = pipeline.process(payloads)
    pipeline.reset()
    b = pipeline.process(payloads)
    assert a == b


def test_empty_batch():
    assert pipeline.process([]) == []


def test_inputs_not_mutated():
    cases = probe.build_cases(n=100)
    payloads = [dict(c["input"]) for c in cases]
    snapshot = [dict(p) for p in payloads]
    pipeline.process(payloads)
    assert payloads == snapshot


def test_metrics_fields():
    m = probe.measure()
    for k in ("p50_ms", "p99_ms", "throughput", "peak_mb", "quality"):
        assert k in m and math.isfinite(float(m[k]))
