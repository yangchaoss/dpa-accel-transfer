# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exercise native get_batch, including cyclic shuffles and partial sets."""

import copy
import unittest
from types import SimpleNamespace

import numpy as np
from deepmd.pt_expt.train.sampler_checkpoint import SamplerCheckpoint
from deepmd.utils import random as dp_random
from deepmd.utils.data import DeepmdData
from deepmd.utils.data_system import DeepmdDataSystem


def make_pool(sizes, batch, *, offset=0, copies=1):
    d = DeepmdData.__new__(DeepmdData)
    d.dirs = list(range(len(sizes)))
    d.modifier = None
    d.pbc = False
    d.shuffle_test = True
    d.data_dict = {}
    d.set_count = d.iterator = 0

    def load(i):
        n = sizes[i]
        return {
            "coord": np.arange(n * 3, dtype=float).reshape(n, 3) + offset + 100 * i,
            "numb_copy": np.full((n, 1), copies, dtype=np.int64),
            "find_coord": np.float32(1),
        }

    d._load_set = load
    pool = DeepmdDataSystem.__new__(DeepmdDataSystem)
    pool.data_systems = [d]
    pool.sys_probs = np.array([1.0])
    pool.batch_size = [batch]
    pool.mixed_systems = False
    return pool


class NativeTests(unittest.TestCase):
    def setUp(self):
        self.rng = dp_random._RANDOM_GENERATOR
        self.addCleanup(self.rng.set_state, self.rng.get_state())
        self.rng.seed(9)

    def test_round_trip(self):
        for sizes, batch in (([5], 1), ([7], 3), ([4, 8], 3), ([3, 2], 6)):
            with self.subTest(sizes=sizes, batch=batch):

                def draw(d, batch=batch):
                    return d.data_systems[0].get_batch(batch)["coord"].tolist()

                pool = make_pool(sizes, batch)
                draw(pool)
                self.assertFalse(hasattr(pool.data_systems[0], "_checkpoint_order"))
                sam = SamplerCheckpoint(pool, None, self.rng, [9])
                for _ in range(7):
                    draw(pool)
                mark = sam.snapshot(7)
                expected = [draw(pool) for _ in range(15)]
                end = sam.snapshot(22)
                self.rng.seed(134)
                fresh = make_pool(sizes, batch)
                loaded = SamplerCheckpoint(fresh, None, self.rng, [9], mark, 7)
                self.assertEqual(expected, [draw(fresh) for _ in range(15)])
                self.assertEqual(loaded.snapshot(22), end)

    def test_corrupt_and_stale(self):
        pool = make_pool([5], 1)
        sam = SamplerCheckpoint(pool, None, self.rng, [9])
        initial = sam.snapshot(0)
        pool.data_systems[0].get_batch(1)
        mark = sam.snapshot(1)
        for fresh, policy in [
            (make_pool([5], 2), [9]),
            (make_pool([5], 1, offset=1), [9]),
            (make_pool([5], 1), [7]),
        ]:
            with self.assertRaises(ValueError):
                SamplerCheckpoint(fresh, None, self.rng, policy, mark, 1)
        bad = copy.deepcopy(mark)
        bad["readers"][0][2][0] = -1
        with self.assertRaises(ValueError):
            sam._restore(bad, 1)
        self.assertEqual(sam.snapshot(1), mark)
        sam._restore(initial, 0)
        self.assertFalse(hasattr(pool.data_systems[0], "batch_set"))

    def test_incompatible_modes(self):
        with self.assertRaises(ValueError):
            SamplerCheckpoint(make_pool([5], 1, copies=2), None, self.rng, [9])
        t = SimpleNamespace(
            multi_task=False,
            is_distributed=False,
            change_bias_after_training=False,
            restart_training=True,
        )
        with self.assertRaisesRegex(ValueError, "sampler state"):
            SamplerCheckpoint.for_trainer(t, {}, None)
        t.multi_task = True
        with self.assertRaises(ValueError):
            SamplerCheckpoint.for_trainer(t, {}, {})


if __name__ == "__main__":
    unittest.main()
