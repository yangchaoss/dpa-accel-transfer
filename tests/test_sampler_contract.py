# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exercise the trainer writer and the shared training/validation draw stream."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from deepmd.pt_expt.train.sampler_checkpoint import SamplerCheckpoint
from deepmd.pt_expt.train.training import Trainer
from deepmd.utils import random as dp_random
from deepmd.utils.argcheck import gen_json_schema, training_args
from test_sampler_checkpoint import make_pool

import torch


class SamplerContract(unittest.TestCase):
    def setUp(self):
        self.rng = dp_random._RANDOM_GENERATOR
        self.addCleanup(self.rng.set_state, self.rng.get_state())
        self.rng.seed(31)

    def test_schema_defaults_off(self):
        schema = json.loads(gen_json_schema())
        field = schema["properties"]["training"]["properties"]["checkpoint_sampler"]
        self.assertIn(field["type"], ("boolean", ["boolean"]))
        self.assertIs(training_args().sub_fields["checkpoint_sampler"].default, False)

    def test_native_writer(self):
        sampler = SamplerCheckpoint(make_pool([7], 1), None, self.rng, [31])
        t = SimpleNamespace(
            model_ema=None,
            rank=0,
            _unwrapped=SimpleNamespace(train_infos={}, model={}),
            _collect_checkpoint_states=lambda _, include_optimizer: (
                {"param": torch.tensor(3)},
                {} if include_optimizer else None,
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "state.pt"

            def save(optimizer):
                Trainer._write_checkpoint(
                    t, target, step=0, include_optimizer=optimizer
                )
                return torch.load(target, map_location="cpu", weights_only=True)

            self.assertEqual(set(save(True)), {"model", "optimizer"})
            t.sampler_checkpoint = sampler
            self.assertEqual(set(save(False)), {"model"})
            result = save(True)
            self.assertEqual(result["sampler"], sampler.snapshot(0))
            self.assertEqual(result["model"]["param"].item(), 3)

    def test_shared_draws(self):
        train = make_pool([13], 2)
        valid = make_pool([5, 8], 1, offset=400)
        sampler = SamplerCheckpoint(train, valid, self.rng, [31, 5])
        start = sampler.snapshot(0)

        def draws(a, b):
            result = []
            for step in range(a, b):
                for pool in (train, valid) if step % 5 == 0 else (train,):
                    entry = pool.data_systems[0].get_batch(pool.batch_size[0])
                    result.append(entry["coord"].tolist())
            return result

        draws(0, 17)
        mark = sampler.snapshot(17)
        expected = draws(17, 81)
        end = sampler.snapshot(81)
        for keep in ((), ("random",), ("readers",), ("random", "readers")):
            state = sampler.encode(
                17,
                *[
                    copy.deepcopy((mark if k in keep else start)[k])
                    for k in ("random", "readers")
                ],
            )
            sampler._restore(state, 17)
            observed = draws(17, 81)
            if len(keep) == 2:
                self.assertEqual(observed, expected)
                self.assertEqual(sampler.snapshot(81), end)
            else:
                self.assertNotEqual(observed, expected)
