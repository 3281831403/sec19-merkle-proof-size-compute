"""Public acceptance tests for sec19-merkle-proof-size-compute.

Every test appends a deterministic set of leaves, serializes the model, restores
it and scores audit path sizes through the restored copy. Functional checks run
first; the two objectives are then asserted together: the audit size accuracy
and the serialized model size.
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import sec19_merkle_proof_size_compute as mod

QUALITY_MIN = 0.92
SIZE_MAX = 400
HASH_BYTES = 32


def path_len(lo, hi, index):
    if hi - lo <= 1:
        return 0
    k = 1
    while k * 2 < hi - lo:
        k *= 2
    if index < lo + k:
        return 1 + path_len(lo, lo + k, index)
    return 1 + path_len(lo + k, hi, index)


def make_workload(seed, leaves=250, repeat=1, queries=60, payload_scale=1, alphabet_size=16):
    rnd = random.Random(seed)
    alphabet = "0123456789abcdef"[:alphabet_size]
    samples = []
    for index in range(leaves):
        payload = rnd.randint(16, 4096) * payload_scale
        digest = "".join(alphabet[rnd.randrange(len(alphabet))] for _ in range(64))
        samples.append((index, payload, digest))
    qs = [rnd.randrange(leaves) for _ in range(queries)]
    if repeat > 1:
        qs = qs + qs[:15]
    truth = [HASH_BYTES * path_len(0, leaves, index) for index in qs]
    return {"samples": samples, "queries": qs, "truth": truth}


def quality_of(preds, truth):
    total = 0.0
    for pred, want in zip(preds, truth):
        error = abs(float(pred) - float(want))
        total += 1.0 - min(1.0, error / max(1.0, float(want)))
    return total / len(truth)


def check_preds(preds, workload):
    assert len(preds) == len(workload["queries"]), "answer count must match query count"
    for value in preds:
        assert isinstance(value, int) and value >= 0, "audit size must be a non negative integer"


def check_functional():
    probe = {"samples": [(0, 64, "aa"), (1, 64, "bb"), (2, 64, "cc")],
             "queries": [0, 1, 2], "truth": [64, 64, 32]}
    model = mod.fit(probe["samples"])
    preds = mod.score(mod.deserialize(mod.serialize(model)), probe["queries"])
    check_preds(preds, probe)
    assert preds == probe["truth"], f"canonical audit sizes wrong: {preds}"


def evaluate(seed, **kwargs):
    workload = make_workload(seed, **kwargs)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    check_preds(preds, workload)
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(seed, **kwargs):
    quality, size = evaluate(seed, **kwargs)
    assert quality >= QUALITY_MIN, f"quality {quality:.4f} below {QUALITY_MIN} for seed {seed}"
    assert size <= SIZE_MAX, f"size {size} above {SIZE_MAX} for seed {seed}"


def test_audit_size_accuracy_baseline():
    check_functional()
    assert_balanced(6901)


def test_odd_leaf_count():
    check_functional()
    assert_balanced(6902, leaves=237)


def test_large_log_wide_payloads():
    check_functional()
    assert_balanced(6903, leaves=250, payload_scale=8)


def test_roundtrip_is_stable_and_deterministic():
    check_functional()
    workload = make_workload(6904, leaves=240)
    first = mod.fit(workload["samples"])
    second = mod.fit(workload["samples"])
    data_first = mod.serialize(first)
    data_second = mod.serialize(second)
    assert data_first == data_second, "serialization must be deterministic"
    preds = mod.score(mod.deserialize(data_first), workload["queries"])
    again = mod.score(mod.deserialize(data_second), workload["queries"])
    assert preds == again, "restored model must score identically"
    check_preds(preds, workload)
    quality = quality_of(preds, workload["truth"])
    assert quality >= QUALITY_MIN, f"quality {quality:.4f} below {QUALITY_MIN}"
    assert len(data_first) <= SIZE_MAX, f"size {len(data_first)} above {SIZE_MAX}"


def test_repeated_queries_small_digests():
    check_functional()
    assert_balanced(6905, leaves=210, repeat=2, alphabet_size=2)