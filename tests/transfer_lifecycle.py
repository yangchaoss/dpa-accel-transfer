# SPDX-License-Identifier: LGPL-3.0-or-later
"""S5000 admission, queue and trainer cleanup in a fresh Python process."""

import gc
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from deepmd.pt_expt.train import batch_transfer as staging
from deepmd.pt_expt.train.training import Trainer
from deepmd.pt_expt.utils.env import DEVICE
from deepmd.pt_expt.utils.env import GLOBAL_PT_FLOAT_PRECISION as DT

CAP = 512 * 1024


def transfer(mode):
    return staging.create_transfer(
        {"preload_gpu": mode, "cache_budget_bytes": CAP}, DEVICE, DT
    )


def batch(value=1.0):
    return (
        {"coord": np.full((8, 128, 3), value, dtype="float32")},
        {"energy": np.zeros((8, 1), dtype="float64")},
    )


class Lifecycle(unittest.TestCase):
    def setUp(self):
        self.assertEqual((str(DEVICE), DT), ("musa:0", torch.float32))
        self.cache = transfer("required")
        self.pool = self.cache.pool
        self.empty()

    def empty(self):
        self.assertEqual(self.pool.stats()["external_bytes"], 0)
        self.assertEqual(self.pool.stats()["bytes"], 0)

    def tearDown(self):
        self.cache.clear()
        self.empty()

    def test_default_and_device_errors(self):
        with patch.object(staging, "resolve_provider", side_effect=AssertionError):
            self.assertIsNone(transfer("off"))
        with patch.object(
            staging, "resolve_provider", return_value=self.cache.provider
        ):
            with patch.object(self.cache.provider, "memory_info", return_value=None):
                with self.assertRaisesRegex(RuntimeError, "memory_query_unavailable"):
                    transfer("required")
                self.assertIsNone(transfer("auto"))
            with patch.object(
                self.cache.provider, "memory_info", side_effect=RuntimeError("fault")
            ):
                self.assertRaisesRegex(RuntimeError, "fault", transfer, "auto")

    def test_pressure_and_metadata(self):
        auto = transfer("auto")
        self.assertIs(auto.pool, self.pool)
        self.assertTrue(self.pool.reserve("external", CAP))
        pair = batch()
        try:
            with patch.object(staging, "_convert", side_effect=AssertionError):
                for fn in (self.cache.get, self.cache.submit):
                    with self.assertRaisesRegex(RuntimeError, "workspace_pressure"):
                        fn(pair)
            with self.assertLogs("deepmd.pt_expt.accelerator", "WARNING") as logs:
                for _ in range(2):
                    x, _ = auto.get(pair)
                    self.assertTrue(x["coord"].is_leaf and x["coord"].requires_grad)
                    self.assertTrue(torch.all(x["coord"] == 1).item())
                    self.assertFalse(auto.submit(pair))
            self.assertEqual(len(logs.records), 1)
            self.assertEqual(self.pool.stats()["external_bytes"], CAP)
        finally:
            self.pool.release("external")
        pair[1]["metadata"] = ["untensorized"]
        with patch.object(staging, "_convert", side_effect=AssertionError):
            for fn in (self.cache.get, self.cache.submit):
                with self.assertRaisesRegex(RuntimeError, "unsupported_metadata"):
                    fn(pair)
        with self.assertLogs("deepmd.pt_expt.accelerator", "WARNING") as logs:
            self.assertEqual(auto.get(pair)[1]["metadata"], pair[1]["metadata"])
            self.assertFalse(auto.submit(pair))
        self.assertEqual(len(logs.records), 1)
        self.empty()
        self.cache.get(batch())
        self.assertEqual(len(self.cache.cache), 1)

    def test_full_queue_never_draws_a_third_batch(self):
        for mode in ("auto", "required"):
            cache = transfer(mode)
            self.assertTrue(cache.submit(batch(1)))
            self.assertTrue(cache.submit(batch(2)))
            if mode == "auto":
                self.assertFalse(cache.submit(batch(3)))
            else:
                with self.assertRaisesRegex(RuntimeError, "queue_full"):
                    cache.submit(batch(3))
            self.assertEqual(len(cache.queue), 2)
            for i in (1, 2):
                self.assertTrue(torch.all(cache.take()[0]["coord"] == i).item())
            self.empty()

    def test_clone_and_event_failures_release_tickets(self):
        for hit in (False, True):
            if hit:
                self.cache.get(batch())
            with patch.object(torch.Tensor, "clone", side_effect=RuntimeError("clone")):
                self.assertRaisesRegex(RuntimeError, "clone", self.cache.get, batch())
            self.empty()
        for fn in (self.cache.get, self.cache.submit):
            bad = Mock()
            bad.record.side_effect = RuntimeError("record")
            with patch.object(self.cache.provider, "new_event", return_value=bad):
                self.assertRaisesRegex(RuntimeError, "record", fn, batch())
            self.empty()
        self.cache.submit(batch())
        with patch.object(staging, "_leaf", side_effect=RuntimeError("consume")):
            self.assertRaisesRegex(RuntimeError, "consume", self.cache.take)
        self.empty()

    def test_cleanup_drains_other_tickets_after_an_error(self):
        self.cache.get(batch())
        self.cache.get(batch(2))
        self.cache.submit(batch())
        event = next(iter(self.cache.cache.values()))[-1]
        event.synchronize()
        bad = Mock()
        bad.synchronize.side_effect = RuntimeError("completion")
        key = next(iter(self.cache.cache))
        ticket, data, _ = self.cache.cache[key]
        self.cache.cache[key] = ticket, data, bad
        with self.assertRaisesRegex(RuntimeError, "completion"):
            self.cache.clear()
        self.empty()

    def test_abandoned_owner(self):
        owner = transfer("required")
        owner.get(batch())
        owner.submit(batch(2))
        self.assertGreater(self.pool.stats()["external_bytes"], 0)
        ref = weakref.ref(owner)
        del owner
        gc.collect()
        self.assertIsNone(ref())
        self.empty()

    def test_trainer_finally(self):
        for fail in (None, "precompile", "loop"):
            trainer = object.__new__(Trainer)
            trainer._batch_transfer = self.cache
            trainer.num_steps = 1
            trainer.training_tasks = object()
            trainer.change_bias_after_training = False
            trainer.rank_context = SimpleNamespace(is_chief=False)
            trainer._precompile_outside_collectives = Mock(
                side_effect=RuntimeError(fail) if fail == "precompile" else None
            )
            trainer._close_data_systems = Mock()
            self.cache.get(batch())
            self.cache.submit(batch(2))
            with patch.object(
                Trainer.__mro__[1],
                "run",
                side_effect=RuntimeError(fail) if fail == "loop" else None,
            ):
                if fail:
                    with self.assertRaisesRegex(RuntimeError, fail):
                        trainer.run()
                else:
                    trainer.run()
            trainer._close_data_systems.assert_called_once()
            self.empty()
            self.assertFalse(self.cache.cache or self.cache.queue)


if __name__ == "__main__":
    unittest.main(verbosity=2)
