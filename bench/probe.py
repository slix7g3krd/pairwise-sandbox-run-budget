"""离线指标探针：固定工作负载 + 可观测指标，不提供实现。"""
import json
import random
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import importlib

pipeline = importlib.import_module("fullstack.pipeline")

KIND = "accuracy"
N = 25000
SEED = 11
PARAMS = {"span": 60, "width": 10, "labels": 12}
TARGETS = {"p50_ms": 180.0, "p99_ms": 400.0, "throughput": 800.0, "peak_mb": 96.0, "quality": 0.97}

_CACHE = {}
OUTPUT_KEYS = {"accuracy": "label", "mae": "value", "f1": "tokens", "recall": "ids"}


def build_cases(seed=SEED, n=N):
    rnd = random.Random(seed)
    cases = []
    for i in range(n):
        if KIND == "accuracy":
            values = [rnd.randrange(PARAMS["span"]) for _ in range(PARAMS["width"])]
            payload = {"values": values}
            expect = {"label": sum(values) % PARAMS["labels"]}
        elif KIND == "mae":
            values = [round(rnd.uniform(0.0, PARAMS["scale"]), 2) for _ in range(PARAMS["width"])]
            payload = {"values": values}
            expect = {"value": round(sum(values) / len(values), 2)}
        elif KIND == "f1":
            tokens = [rnd.randrange(PARAMS["span"]) for _ in range(PARAMS["width"])]
            payload = {"tokens": tokens}
            expect = {"tokens": sorted({t for t in tokens if t % PARAMS["mod"] == 0})}
        else:
            ranking = [[j, round(rnd.uniform(0.0, 10.0), 2)] for j in range(PARAMS["width"])]
            payload = {"ranking": ranking}
            order = sorted(ranking, key=lambda p: (-p[1], p[0]))
            expect = {"ids": [int(p[0]) for p in order[: PARAMS["topk"]]]}
        cases.append({"id": i, "input": payload, "expect": expect})
    return cases


def item_quality(out, expect):
    if KIND == "accuracy":
        return 1.0 if out.get("label") == expect["label"] else 0.0
    if KIND == "mae":
        err = abs(float(out.get("value", 0.0)) - expect["value"]) / PARAMS["scale"]
        return max(0.0, 1.0 - err * 10.0)
    if KIND == "f1":
        a = set(out.get("tokens") or [])
        b = set(expect["tokens"])
        if not a and not b:
            return 1.0
        inter = len(a & b)
        return 2.0 * inter / (len(a) + len(b))
    a = set(out.get("ids") or [])
    b = set(expect["ids"])
    return len(a & b) / len(b) if b else 1.0


def score(outputs, cases):
    if outputs is None or len(outputs) != len(cases):
        return 0.0
    return sum(item_quality(o, c["expect"]) for o, c in zip(outputs, cases)) / len(cases)


def measure(seed=SEED, n=N, repeats=3):
    key = (seed, n, repeats)
    if key in _CACHE:
        return _CACHE[key]
    cases = build_cases(seed, n)
    payloads = [c["input"] for c in cases]
    pipeline.reset()
    pipeline.prepare(payloads)
    tracemalloc.start()
    runs = []
    outputs = None
    started = time.perf_counter()
    for _ in range(repeats):
        t0 = time.perf_counter()
        outputs = pipeline.process(payloads)
        runs.append((time.perf_counter() - t0) * 1000.0)
    total = time.perf_counter() - started
    cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    out = {
        "p50_ms": statistics.median(runs),
        "p99_ms": max(runs),
        "throughput": (n * repeats) / total if total > 0 else 0.0,
        "peak_mb": peak / (1024 * 1024),
        "quality": score(outputs, cases),
        "items": n,
        "repeats": repeats,
    }
    _CACHE[key] = out
    return out


if __name__ == "__main__":
    m = measure()
    print(json.dumps(m, ensure_ascii=False, indent=2))
    for k, v in TARGETS.items():
        actual = m.get(k)
        flag = "PASS" if actual is not None and actual >= v else "FAIL"
        print(f"{k:12s} target={v} actual={actual} {flag}")
