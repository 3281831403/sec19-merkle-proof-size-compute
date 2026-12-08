"""Audit path sizing service (initial implementation).

The service warms a bounded cache of per leaf audit path sizes for a prefix of
the log and answers later leaves with the average of the cached sizes. Short
logs fit entirely inside the cache and are answered exactly.
"""

import struct

_CAPACITY = 64
HASH_BYTES = 32
_MAGIC = b"MP1"


def _path_len(lo, hi, index):
    total = 0
    while hi - lo > 1:
        span = hi - lo
        k = 1
        while k * 2 < span:
            k *= 2
        total += 1
        if index < lo + k:
            hi = lo + k
        else:
            lo = lo + k
    return total


def fit(samples):
    leaves = 0
    for index, _payload, _digest in samples:
        if int(index) + 1 > leaves:
            leaves = int(index) + 1
    snapshot = min(leaves, _CAPACITY)
    sizes = [HASH_BYTES * _path_len(0, snapshot, index) for index in range(snapshot)]
    average = int(round(sum(sizes) / len(sizes))) if sizes else 0
    return {"leaves": leaves, "sizes": sizes, "average": average}


def score(model, queries):
    sizes = model["sizes"]
    average = model["average"]
    out = []
    for query in queries:
        index = int(query)
        out.append(sizes[index] if 0 <= index < len(sizes) else average)
    return out


def serialize(model):
    sizes = model["sizes"]
    parts = [_MAGIC, struct.pack(">IHH", int(model["leaves"]), len(sizes), int(model["average"]))]
    for size in sizes:
        parts.append(struct.pack(">H", int(size)))
    return b"".join(parts)


def deserialize(data):
    if data[:3] != _MAGIC:
        raise ValueError("unsupported audit sizing format")
    leaves, count, average = struct.unpack(">IHH", data[3:11])
    sizes = [struct.unpack(">H", data[11 + 2 * i:13 + 2 * i])[0] for i in range(count)]
    return {"leaves": int(leaves), "sizes": sizes, "average": int(average)}