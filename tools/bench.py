"""Deterministic benchmark for sec19-merkle-proof-size-compute.

Runs one append log at the chosen data scale, prints the audit size accuracy and
the model size, and compares both with the acceptance thresholds.
"""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import sec19_merkle_proof_size_compute as mod

QUALITY_MIN = 0.92
SIZE_MAX = 400
HASH_BYTES = 32

SCENES = {
    "small": {"leaves": 48},
    "large": {"leaves": 250},
}


def path_len(lo, hi, index):
    if hi - lo <= 1:
        return 0
    k = 1
    while k * 2 < hi - lo:
        k *= 2
    if index < lo + k:
        return 1 + path_len(lo, lo + k, index)
    return 1 + path_len(lo + k, hi, index)


def make_workload(seed, leaves=250, queries=60, payload_scale=1):
    rnd = random.Random(seed)
    alphabet = "0123456789abcdef"
    samples = []
    for index in range(leaves):
        payload = rnd.randint(16, 4096) * payload_scale
        digest = "".join(alphabet[rnd.randrange(16)] for _ in range(64))
        samples.append((index, payload, digest))
    qs = [rnd.randrange(leaves) for _ in range(queries)]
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


def run(scale, seed):
    workload = make_workload(seed, **SCENES[scale])
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    check_preds(preds, workload)
    quality = quality_of(preds, workload["truth"])
    size = len(data)
    passed = quality >= QUALITY_MIN and size <= SIZE_MAX
    print("scale=%-5s quality=%.4f (min %.2f) size=%d bytes (max %d) pass=%s"
          % (scale, quality, QUALITY_MIN, size, SIZE_MAX, passed))
    return passed


def main():
    parser = argparse.ArgumentParser(description="run the deterministic benchmark")
    parser.add_argument("--scale", choices=("small", "large", "both"), default="small")
    parser.add_argument("--seed", type=int, default=19)
    args = parser.parse_args()
    scales = ("small", "large") if args.scale == "both" else (args.scale,)
    results = [run(scale, args.seed) for scale in scales]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())