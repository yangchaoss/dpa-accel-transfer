# SPDX-License-Identifier: LGPL-3.0-or-later
"""Device staging of already selected, normalized, filtered and split batches."""

from __future__ import annotations

import hashlib
import os
import weakref
from collections import OrderedDict, deque
from contextlib import ExitStack

import numpy as np
import torch
from deepmd.pt_expt.accelerator import fallback, policy, resolve_provider


def _tensor(v, dtype):
    if isinstance(v, np.ndarray):
        src = torch.from_numpy(v)
        if np.issubdtype(v.dtype, np.integer):
            return src, src.dtype
        return src, dtype
    if isinstance(v, (float, np.bool_)):
        return torch.tensor(float(v), device="cpu", dtype=dtype), dtype
    return None, None


def _leaf(pair):
    x = pair[0].get("coord")
    if x is not None:
        pair[0]["coord"] = x.detach().requires_grad_(True)
    return pair


def _convert(pair, device, dtype, *, pending=None):
    out = []
    for data in pair:
        values = {}
        for key, value in data.items():
            src, dt = _tensor(value, dtype)
            if src is None:
                values[key] = value
                continue
            if pending is not None:
                src = src.pin_memory(device=device.type)
                pending.append(src)
            values[key] = src.to(
                device=device, dtype=dt, non_blocking=pending is not None
            )
        out.append(values)
    return tuple(out)


def signature(pair, dtype):
    """Hash content, including non-tensor metadata, to tolerate recycled host buffers."""
    key = []
    size = 0
    for i, data in enumerate(pair):
        for name, v in data.items():
            if isinstance(v, np.ndarray) and not v.dtype.hasobject:
                key.append(
                    (
                        i,
                        name,
                        v.dtype.str,
                        v.shape,
                        hashlib.sha256(v.tobytes()).digest(),
                    )
                )
                size += v.size * (
                    v.itemsize if np.issubdtype(v.dtype, np.integer) else dtype.itemsize
                )
            elif v is None or isinstance(v, (bool, float, np.bool_, int, str)):
                key.append((i, name, type(v), repr(v)))
                if isinstance(v, (float, np.bool_)):
                    size += dtype.itemsize
            else:
                return None, 0
    return tuple(key), size


def _retire(pool, ticket, event):
    """Wait for the owner of the storage, then drop the accounting ticket."""
    try:
        event.synchronize()
    finally:
        pool.release(ticket)


def _retire_entry(pool, entry):
    # Retain cached data and pinned sources until the completion event is done.
    _retire(pool, entry[0], entry[-1])


def _drain(pool, cache, queue):
    """Release every owned ticket, even if one completion event fails."""
    with ExitStack() as cleanup:
        while cache:
            _, entry = cache.popitem(last=False)
            cleanup.callback(_retire_entry, pool, entry)
        while queue:
            cleanup.callback(_retire_entry, pool, queue.popleft())


class BatchTransfer:
    """One trainer owns its private cached tensors and two pending H2D slots."""

    def __init__(self, provider, pool, device, dtype, limit=64, *, mode="auto"):
        if limit < 1:
            raise ValueError("limit must be positive")
        self.provider, self.pool, self.device, self.dtype = (
            provider,
            pool,
            device,
            dtype,
        )
        self.mode = policy(mode)
        self.limit = limit
        self.cache = OrderedDict()
        self.queue = deque()
        # Cover construction failures and direct clients that never call Trainer.run.
        # Never call the device runtime during interpreter shutdown.
        finalizer = weakref.finalize(self, _drain, pool, self.cache, self.queue)
        finalizer.atexit = False
        self.copy_stream = None
        self.hits = self.misses = self.refused = self.evictions = 0

    def _evict(self):
        _, entry = self.cache.popitem(last=False)
        _retire_entry(self.pool, entry)
        self.evictions += 1

    def _refuse(self, reason):
        self.refused += 1
        fallback(
            "preload_gpu",
            self.mode,
            reason,
            task="transfer",
            rank=int(os.environ.get("LOCAL_RANK", "0")),
        )

    def get(self, pair):
        key, n = signature(pair, self.dtype)
        if not n:
            self._refuse("unsupported_metadata" if key is None else "empty_batch")
            return _leaf(_convert(pair, self.device, self.dtype))
        current = self.provider.current_stream(self.device)
        if key in self.cache:
            self.hits += 1
            ticket, data, event = self.cache.pop(key)
            try:
                current.wait_event(event)
            except BaseException:
                _retire(self.pool, ticket, event)
                raise
        else:
            self.misses += 1
            ticket = object()
            while len(self.cache) >= self.limit:
                self._evict()
            while not self.pool.reserve(ticket, n):
                if not self.cache:
                    self._refuse("workspace_pressure")
                    return _leaf(_convert(pair, self.device, self.dtype))
                self._evict()
            event = None
        try:
            if event is None:
                data = _convert(pair, self.device, self.dtype)
                event = self.provider.new_event()
            # Keep all cached values private, including the coordinate leaf.
            result = _leaf(
                tuple(
                    {k: v.clone() if torch.is_tensor(v) else v for k, v in d.items()}
                    for d in data
                )
            )
            event.record(current)
            self.cache[key] = ticket, data, event
            return result
        except BaseException:
            # A failed clone or record may already have submitted work.
            _retire(self.pool, ticket, current)
            raise

    def submit(self, pair):
        """Accept only preselected work. False leaves the entire request with the caller."""
        if len(self.queue) == 2:
            self._refuse("queue_full")
            return False
        key, n = signature(pair, self.dtype)
        if not n:
            self._refuse("unsupported_metadata" if key is None else "empty_batch")
            return False
        ticket = object()
        if not self.pool.reserve(ticket, n):
            self._refuse("workspace_pressure")
            return False
        try:
            if self.copy_stream is None:
                self.copy_stream = self.provider.new_stream(self.device)
            pinned = []
            with self.provider.stream(self.copy_stream):
                data = _convert(pair, self.device, self.dtype, pending=pinned)
                event = self.provider.new_event()
                event.record(self.copy_stream)
            self.queue.append((ticket, data, pinned, event))
            return True
        except BaseException:
            if self.copy_stream is None:
                self.pool.release(ticket)
            else:
                _retire(self.pool, ticket, self.copy_stream)
            raise

    def take(self):
        ticket, data, _pinned, event = self.queue.popleft()
        try:
            stream = self.provider.current_stream(self.device)
            stream.wait_event(event)
            for d in data:
                for v in d.values():
                    if torch.is_tensor(v):
                        v.record_stream(stream)
            return _leaf(data)
        finally:
            _retire(self.pool, ticket, event)

    def clear(self):
        _drain(self.pool, self.cache, self.queue)


def create_transfer(options, device, dtype):
    mode = policy(options.get("preload_gpu", "off"))
    if mode == "off":
        return None
    try:
        provider = resolve_provider("device", device.type)
        if provider.memory_info(device) is not None:
            pool = provider.get_workspace(
                device,
                budget_bytes=options.get("cache_budget_bytes"),
                reserve_bytes=options.get("reserve_bytes", 1 << 30),
            )
            return BatchTransfer(provider, pool, device, dtype, mode=mode)
        reason = "memory_query_unavailable"
    except (ImportError, AttributeError) as exc:
        reason = type(exc).__name__
    fallback(
        "preload_gpu",
        mode,
        reason,
        task="transfer",
        rank=int(os.environ.get("LOCAL_RANK", "0")),
    )
    return None
