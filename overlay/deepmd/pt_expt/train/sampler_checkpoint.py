# SPDX-License-Identifier: LGPL-3.0-or-later
"""Checkpoint only completed synchronous NPY draws, independent of the model."""

import hashlib
import json
import math
from collections import defaultdict, deque
from copy import copy

import numpy as np


def _digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def _fields(data):
    n = len(data["coord"])
    return sorted(
        k
        for k, v in data.items()
        if isinstance(v, np.ndarray)
        and v.ndim == 2
        and len(v) == n
        and "find_" not in k
    )


def _file_id(data):
    h = hashlib.sha256()
    for k, v in sorted(data.items()):
        a = np.ascontiguousarray(v)
        if a.dtype.hasobject:
            raise ValueError("expected plain numeric NPY data")
        h.update(repr((k, a.dtype.str, a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def _permutation(raw, cache):
    fields = _fields(raw)

    def key(d, i):
        h = hashlib.sha256()
        for k in fields:
            h.update(np.ascontiguousarray(d[k][i]).tobytes())
        return h.digest()

    index = defaultdict(deque)
    for i in range(len(raw["coord"])):
        index[key(raw, i)].append(i)
    if len(raw["coord"]) != len(cache["coord"]):
        raise ValueError("unexpected frame count")
    try:
        return np.array(
            [index[key(cache, i)].popleft() for i in range(len(cache["coord"]))],
            dtype=np.int64,
        )
    except IndexError as e:
        raise ValueError("reader does not match the current data") from e


def random_state(generator):
    name, keys, pos, cached, gaussian = generator.get_state()
    if name != "MT19937":
        raise ValueError("expected MT19937")
    return [keys.tolist(), int(pos), int(cached), float(gaussian)]


def _decode(state):
    keys, pos, cached, value = state
    if (
        len(keys) != 624
        or any(type(x) is not int or not 0 <= x < 2**32 for x in keys)
        or not any(keys)
        or type(pos) is not int
        or not 0 <= pos <= 624
        or type(cached) is not int
        or cached not in (0, 1)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError("invalid sampler generator")
    result = ("MT19937", np.asarray(keys, dtype=np.uint32), pos, cached, value)
    np.random.RandomState(0).set_state(result)
    return result


class SamplerCheckpoint:
    """One trainer owns the shared reader generator. No background draws allowed."""

    @classmethod
    def for_trainer(cls, t, config, state):
        from deepmd.utils import random as dp_random

        if (
            t.multi_task
            or t.is_distributed
            or t.change_bias_after_training
            or (config.get("training_data") or {}).get("min_pair_dist", 0) > 0
            or (t.restart_training and state is None)
        ):
            raise ValueError(
                "checkpoint_sampler needs synchronous single-task data and sampler state on restart"
            )
        policy = [
            config.get("seed"),
            t.disp_freq,
            t.display_in_training,
            int(t.valid_numb_batch),
        ]
        return cls(
            t.training_data,
            t.validation_data,
            dp_random._RANDOM_GENERATOR,
            policy,
            state,
            int(t.start_step),
            schedule=[
                [v.start_step, v.validation_freq]
                for v in (
                    getattr(t, "full_validator", None),
                    getattr(t, "ema_full_validator", None),
                )
                if v is not None and v.enabled
            ],
        )

    def __init__(
        self, train, valid, generator, policy, state=None, step=0, *, schedule=None
    ):
        self.generator = generator
        self.publisher = None
        self.readers = []
        self.layout = []
        self.validation = []
        self.schedule = schedule or []
        active = []
        if step and state is None:
            raise ValueError("missing saved sampler")
        rng_before = generator.get_state()
        try:
            for pool in (train, valid):
                if pool is None:
                    self.layout.append(None)
                    continue
                if (
                    pool.mixed_systems
                    or not hasattr(pool, "data_systems")
                    or type(pool).__name__ != "DeepmdDataSystem"
                ):
                    raise ValueError("unsupported sampler layout")
                systems = []
                for reader, batch_size in zip(
                    pool.data_systems, pool.batch_size, strict=True
                ):
                    if (
                        type(reader).__name__ != "DeepmdData"
                        or reader.modifier is not None
                        or getattr(reader, "mixed_type", False)
                        or not reader.dirs
                        or int(batch_size) < 1
                        or hasattr(reader, "_checkpoint_order")
                    ):
                        raise ValueError(
                            "expected an idle synchronous fixed-type NPY reader"
                        )
                    sizes = []
                    content = []
                    idx = None
                    for j, path in enumerate(reader.dirs):
                        raw = reader._load_set(path)
                        n = len(raw["coord"])
                        if not n or not np.all(np.asarray(raw["numb_copy"]) == 1):
                            raise ValueError(
                                "only nonempty sets with unit copies are supported"
                            )
                        sizes.append(n)
                        content.append(_file_id(raw))
                        if (
                            not state
                            and hasattr(reader, "batch_set")
                            and j == (reader.set_count - 1) % len(reader.dirs)
                        ):
                            idx = _permutation(raw, reader.batch_set)
                    self.readers.append((reader, int(batch_size), sizes))
                    if pool is valid:
                        self.validation.append((reader, sum(sizes)))
                    systems.append([int(batch_size), bool(reader.pbc), sizes, content])
                    active.append(idx)
                self.layout.append(
                    [np.asarray(pool.sys_probs, dtype=float).tolist(), systems]
                )
            if len({id(r) for r, _, _ in self.readers}) != len(self.readers):
                raise ValueError("shared mutable readers")
            self.signature = _digest([policy, self.layout])
            if state is not None:
                self._restore(state, step)
            else:
                for (r, _, _), order in zip(self.readers, active, strict=True):
                    r._checkpoint_order = order
                for reader, _ in self.validation:
                    order = None
                    if reader.shuffle_test and hasattr(reader, "test_set"):
                        raw = copy(reader)
                        raw._load_test_set(False)
                        order = _permutation(raw.test_set, reader.test_set)
                    reader._checkpoint_test_order = order
                generator.set_state(rng_before)
        except Exception:
            generator.set_state(rng_before)
            raise

    def _validate(self, readers):
        for (_, batch, sizes), (count, pos, ids) in zip(
            self.readers, readers, strict=True
        ):
            if (
                type(count) is not int
                or count < 0
                or type(pos) is not int
                or pos < 0
                or type(ids) is not list
                or any(type(x) is not int for x in ids)
            ):
                raise ValueError("invalid reader cursor")
            if not count:
                if pos or ids:
                    raise ValueError("unopened reader has data")
                continue
            n = sizes[(count - 1) % len(sizes)]
            if pos > max(batch, n) or len(ids) != n or sorted(ids) != list(range(n)):
                raise ValueError("invalid reader position or permutation")

    def _test_orders(self):
        # None means the first get_test() still has to consume its normal RNG draw.
        orders = []
        for reader, _ in self.validation:
            order = None
            if hasattr(reader, "test_set"):
                order = (
                    reader._checkpoint_test_order.tolist()
                    if reader.shuffle_test
                    else []
                )
            orders.append([bool(reader.shuffle_test), order])
        return orders

    def _load_tests(self, orders):
        if type(orders) is not list or len(orders) != len(self.validation):
            raise ValueError("invalid validation reader count")
        pending = []
        for (reader, n), row in zip(self.validation, orders, strict=True):
            if (
                type(row) is not list
                or len(row) != 2
                or row[0] is not bool(reader.shuffle_test)
            ):
                raise ValueError("incompatible validation shuffle policy")
            ids = row[1]
            data = order = None
            if ids is not None:
                if (
                    type(ids) is not list
                    or any(type(i) is not int for i in ids)
                    or sorted(ids) != (list(range(n)) if reader.shuffle_test else [])
                ):
                    raise ValueError("invalid validation permutation")
                # Stage the merged test set without drawing or mutating a live reader.
                temp = copy(reader)
                temp._load_test_set(False)
                data = temp.test_set
                if ids:
                    order = np.asarray(ids, dtype=np.int64)
                    for k in _fields(data):
                        data[k] = data[k][order]
            pending.append((reader, data, order))
        return pending

    def encode(self, step, rng, readers):
        if type(step) is not int or step < 0:
            raise ValueError("invalid sampler step")
        self._validate(readers)
        _decode(rng)
        body = {
            "version": 2,
            "validation": self._test_orders(),
            "schedule": [row.copy() for row in self.schedule],
            "step": step,
            "dataset": self.signature,
            "random": rng,
            "readers": readers,
        }
        return {**body, "digest": _digest(body)}

    def snapshot(self, step):
        if self.publisher is not None:
            return self.publisher(step)
        rows = []
        for r, _, _ in self.readers:
            order = r._checkpoint_order
            rows.append(
                [
                    int(r.set_count),
                    int(r.iterator),
                    [] if order is None else order.tolist(),
                ]
            )
        return self.encode(step, random_state(self.generator), rows)

    def _restore(self, state, step):
        if not isinstance(state, dict):
            raise TypeError("invalid sampler checkpoint")
        body = dict(state)
        digest = body.pop("digest", None)
        version = body.get("version")
        keys = {"version", "step", "dataset", "random", "readers"}
        if version == 2:
            keys.update(("validation", "schedule"))
        if (
            type(version) is not int
            or version not in (1, 2)
            or body.keys() != keys
            or type(body["step"]) is not int
            or body["step"] < 0
            or body["step"] != step
            or body["dataset"] != self.signature
            or _digest(body) != digest
        ):
            raise ValueError("incompatible or corrupt sampler checkpoint")
        self._validate(body["readers"])
        rng = _decode(body["random"])
        if version == 1:
            # A v1 checkpoint has no record of an already shuffled full test set.
            if any(step >= (start or freq) for start, freq in self.schedule) and any(
                r.shuffle_test for r, _ in self.validation
            ):
                raise ValueError(
                    "v1 sampler lacks the shuffled validation order; restart from before full validation or disable checkpoint_sampler"
                )
            orders = [[bool(r.shuffle_test), None] for r, _ in self.validation]
        else:
            if body["schedule"] != self.schedule:
                raise ValueError("incompatible full validation schedule")
            orders = body["validation"]
        tests = self._load_tests(orders)
        pending = []
        for (r, _, sizes), (count, pos, ids) in zip(
            self.readers, state["readers"], strict=True
        ):
            data = order = None
            if count:
                data = r._load_set(r.dirs[(count - 1) % len(sizes)])
                order = np.asarray(ids, dtype=np.int64)
                for k in _fields(data):
                    data[k] = data[k][order]
            pending.append((r, count, pos, data, order))
        # All files and permutations must pass before touching any live reader.
        self.generator.set_state(rng)
        for r, count, pos, data, order in pending:
            r.set_count, r.iterator, r._checkpoint_order = count, pos, order
            if data is not None:
                r.batch_set = data
            elif hasattr(r, "batch_set"):
                del r.batch_set
        for r, data, order in tests:
            r._checkpoint_test_order = order
            if data is not None:
                r.test_set = data
            elif hasattr(r, "test_set"):
                del r.test_set
