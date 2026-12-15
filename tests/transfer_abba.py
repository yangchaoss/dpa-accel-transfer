# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exercise Trainer.get_data after sampling and separately test preselected pairs."""

import json
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from deepmd.dpmodel.utils.batch import split_batch
from deepmd.pt_expt.train.batch_transfer import _convert, _leaf, create_transfer
from deepmd.pt_expt.train.training import DEFAULT_TASK_KEY as KEY
from deepmd.pt_expt.train.training import Trainer
from deepmd.pt_expt.utils.env import DEVICE
from deepmd.pt_expt.utils.env import GLOBAL_PT_FLOAT_PRECISION as DT

rng = np.random.default_rng(941)
batches = [
    {
        "coord": rng.normal(size=(16, 64, 3)).astype("float32"),
        "atype": rng.integers(0, 5, (16, 64), dtype="int32"),
        "energy": rng.normal(size=(16, 1)),
        "force": rng.normal(size=(16, 64, 3)),
        "box": None,
        "find_force": np.bool_(True),
        "weight": 0.25,
        "fparam": np.ones(16),
        "find_fparam": np.bool_(False),
    }
    for i in range(4)
]
fake = SimpleNamespace(multi_task=False, training_data_by_task={KEY: object()})
cache = create_transfer(
    {"preload_gpu": "required", "cache_budget_bytes": 512 * 1024}, DEVICE, DT
)
assert create_transfer({}, DEVICE, DT) is None
trace = []


def get(i, on):
    fake._batch_transfer = cache if on else None

    def select(sys, key):
        trace.append(i)
        return batches[i]

    fake._next_training_batch = select
    return Trainer.get_data(fake)


def check(x, y):
    for a, b in zip(x, y):
        assert a.keys() == b.keys()
        for k in a:
            if a[k] is None:
                assert b[k] is None
            else:
                assert torch.equal(a[k], b[k]) and a[k].dtype == b[k].dtype
    coord = y[0]["coord"]
    assert coord.is_leaf and coord.requires_grad and coord.grad is None
    coord.square().sum().backward()
    assert torch.equal(coord.grad, coord.detach() * 2)


for i in (0, 1, 1, 0):
    x, y = get(i, False), get(i, True)
    assert "fparam" not in y[0]
    check(x, y)
    y[1]["energy"].zero_()
assert trace == [0, 0, 1, 1, 1, 1, 0, 0]
batches[0]["coord"][0, 0, 0] += 1
check(get(0, False), get(0, True))
cache.clear()
pairs = [split_batch(b) for b in batches]
for i in range(2):
    assert cache.submit(pairs[i])
try:
    cache.submit(pairs[2])
except RuntimeError as exc:
    assert "queue_full" in str(exc)
else:
    raise AssertionError("Required double buffering accepted a third slot")
for i in range(2):
    check(_leaf(_convert(pairs[i], DEVICE, DT)), cache.take())
assert cache.submit(pairs[1])
cache.clear()
assert not cache.queue and cache.pool.stats()["external_bytes"] == 0
cache.limit = 1
get(0, True)
get(1, True)
assert len(cache.cache) == 1
cache.clear()
assert cache.pool.reserve("pressure", 512 * 1024)
try:
    get(1, True)
except RuntimeError as exc:
    assert "workspace_pressure" in str(exc)
else:
    raise AssertionError("Required preload silently fell back")
assert cache.refused == 2
cache.pool.release("pressure")
cache.limit = 64
print(
    "CHECK",
    DEVICE,
    DT,
    "resident, staging, mutation, eviction, pressure, clean boundary",
)


def run(mode, n):
    for i in range(0, n, 2):
        indices = (i % 4, (i + 1) % 4)
        if mode == "async":
            for j in indices:
                assert cache.submit(pairs[j])
        for j in indices:
            if mode == "async":
                value = cache.take()
            elif mode == "sync":
                value = _leaf(_convert(pairs[j], DEVICE, DT))
            else:
                value = get(j, mode == "cache")
            _ = value[0]["coord"].square().sum()


for modes in (("native", "cache"), ("sync", "async")):
    row = []
    for m in [*modes, *reversed(modes)] * 2:
        run(m, 8)
        torch.musa.synchronize()
        start = perf_counter()
        run(m, 80)
        torch.musa.synchronize()
        row.append([m, (perf_counter() - start) * 1000 / 80])
    a, b = [np.median([t for name, t in row if name == m]) for m in modes]
    print(
        "RESULT",
        json.dumps(
            {
                "arms": row,
                "ratio": a / b,
                "reference_ms": a,
                "candidate_ms": b,
                "atoms": 1024,
            }
        ),
    )
cache.clear()
print(
    "COUNTERS",
    cache.hits,
    cache.misses,
    cache.evictions,
    cache.refused,
    cache.pool.stats(),
)
assert cache.pool.stats()["external_bytes"] == 0
