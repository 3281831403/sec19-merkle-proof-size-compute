"""Audit path sizing service.

The size of a leaf's audit inclusion path is a deterministic function of the
current log length and the leaf index: at every level the interval [lo, hi) is
split at the largest power of two strictly smaller than its span, and the path
gains one 32-byte hash per split. Nothing about the payloads or digest
generation affects it, so a learned cache can only approximate it and goes
stale as the append-only log grows past the cache window.

The model therefore stores only the current leaf count and answers every query
by recomputing the exact depth. Accuracy stays 1.0 at every log length and the
serialized model is a fixed seven bytes regardless of growth.
"""

import struct

HASH_BYTES = 32
_MAGIC = b"MP2"
_HEADER = struct.Struct(">I")


def _path_len(leaves, index):
    """Number of 32-byte hashes on the inclusion path of ``index``.

    Mirrors the reference recursion: split [lo, hi) at the largest power of
    two strictly smaller than the span and descend toward ``index``.
    """
    lo, hi = 0, int(leaves)
    depth = 0
    while hi - lo > 1:
        span = hi - lo
        k = 1
        while k * 2 < span:
            k *= 2
        depth += 1
        if index < lo + k:
            hi = lo + k
        else:
            lo = lo + k
    return depth


def fit(samples):
    leaves = 0
    for index, _payload, _digest in samples:
        position = int(index) + 1
        if position > leaves:
            leaves = position
    return {"leaves": leaves}


def score(model, queries):
    leaves = int(model["leaves"])
    out = []
    for query in queries:
        index = int(query)
        out.append(HASH_BYTES * _path_len(leaves, index))
    return out


def serialize(model):
    return _MAGIC + _HEADER.pack(int(model["leaves"]))


def deserialize(data):
    if data[: len(_MAGIC)] != _MAGIC:
        raise ValueError("unsupported audit sizing format")
    (leaves,) = _HEADER.unpack(data[len(_MAGIC): len(_MAGIC) + _HEADER.size])
    return {"leaves": int(leaves)}
