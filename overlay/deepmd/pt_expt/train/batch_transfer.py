# SPDX-License-Identifier: LGPL-3.0-or-later
"""Device staging of already selected, normalized, filtered and split batches."""

from __future__ import annotations

import hashlib
import os
from collections import OrderedDict, deque

import numpy as np
import torch

from deepmd.pt_expt.accelerator import fallback, resolve_provider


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


class BatchTransfer:
    """One trainer owns its private cached tensors and two pending H2D slots."""

    def __init__(self, provider, pool, device, dtype, limit=64):
        if limit < 1:
            raise ValueError("limit must be positive")
        self.provider, self.pool, self.device, self.dtype = (
            provider,
            pool,
            device,
            dtype,
        )
        self.limit = limit
        self.cache = OrderedDict()
        self.queue = deque()
        self.copy_stream = None
        self.hits = self.misses = self.refused = self.evictions = 0

    def _evict(self):
        _, (ticket, _, event) = self.cache.popitem(last=False)
        event.synchronize()
        self.pool.release(ticket)
        self.evictions += 1

    def get(self, pair):
        key, n = signature(pair, self.dtype)
        if not n:
            return _leaf(_convert(pair, self.device, self.dtype))
        current = self.provider.current_stream(self.device)
        if key in self.cache:
            self.hits += 1
            ticket, data, event = self.cache.pop(key)
            current.wait_event(event)
        else:
            self.misses += 1
            ticket = object()
            while len(self.cache) >= self.limit:
                self._evict()
            while not self.pool.reserve(ticket, n):
                if not self.cache:
                    self.refused += 1
                    return _leaf(_convert(pair, self.device, self.dtype))
                self._evict()
            try:
                data = _convert(pair, self.device, self.dtype)
                event = self.provider.new_event()
            except BaseException:
                self.pool.release(ticket)
                raise
        # The caller may mutate coordinates or labels. Keep cached tensors private.
        result = tuple(
            {k: v.clone() if torch.is_tensor(v) else v for k, v in d.items()}
            for d in data
        )
        event.record(current)
        self.cache[key] = ticket, data, event
        return _leaf(result)

    def submit(self, pair):
        """Accept only preselected work. False leaves the entire request with the caller."""
        if len(self.queue) == 2:
            return False
        _, n = signature(pair, self.dtype)
        ticket = object()
        if not n or not self.pool.reserve(ticket, n):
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
            self.pool.release(ticket)
            raise

    def take(self):
        ticket, data, pinned, event = self.queue.popleft()
        stream = self.provider.current_stream(self.device)
        stream.wait_event(event)
        for d in data:
            for v in d.values():
                if torch.is_tensor(v):
                    v.record_stream(stream)
        # Do not refund the in-flight copy budget before the DMA completes.
        event.synchronize()
        self.pool.release(ticket)
        return _leaf(data)

    def clear(self):
        while self.queue:
            self.take()
        while self.cache:
            self._evict()


def create_transfer(options, device, dtype):
    mode = options.get("preload_gpu", "off")
    if mode == "off":
        return None
    try:
        provider = resolve_provider("device", device.type)
        pool = provider.get_workspace(
            device,
            budget_bytes=options.get("cache_budget_bytes"),
            reserve_bytes=options.get("reserve_bytes", 1 << 30),
        )
        if provider.memory_info(device) is None:
            raise RuntimeError("memory_query_unavailable")
    except (ImportError, AttributeError, RuntimeError) as exc:
        if mode == "required":
            raise
        fallback(
            "preload_gpu",
            mode,
            type(exc).__name__,
            task="transfer",
            rank=int(os.environ.get("LOCAL_RANK", "0")),
        )
        return None
    return BatchTransfer(provider, pool, device, dtype)
