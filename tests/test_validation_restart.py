# SPDX-License-Identifier: LGPL-3.0-or-later
"""Full validation must not advance the training generator twice on restart."""

import copy
import json
import unittest

from deepmd.pt_expt.train.sampler_checkpoint import (
    SamplerCheckpoint,
    _digest,
    random_state,
)
from deepmd.utils import random as dp_random
from test_sampler_checkpoint import make_pool


def as_v1(state):
    body = {
        k: v for k, v in state.items() if k not in {"digest", "validation", "schedule"}
    }
    body["version"] = 1
    return {**body, "digest": _digest(body)}


class ValidationRestart(unittest.TestCase):
    def setUp(self):
        self.rng = dp_random._RANDOM_GENERATOR
        self.addCleanup(self.rng.set_state, self.rng.get_state())
        self.rng.seed(42)

    def setup_readers(self, shuffle=True, state=None, schedule=None, preload=False):
        train, valid = make_pool([7], 1), make_pool([5, 6], 1)
        v = valid.data_systems[0]
        v.shuffle_test = shuffle
        if preload:
            v.get_test()
        sampler = SamplerCheckpoint(
            train,
            valid,
            self.rng,
            [42],
            state,
            state["step"] if state else 0,
            schedule=[[0, 8]] if schedule is None else schedule,
        )
        return train.data_systems[0], v, sampler

    def segment(self, train, valid, first, last):
        trace = []
        for step in range(first, last + 1):
            data = train.get_batch(1)["coord"].tolist()
            if step == 1:
                valid.get_batch(1)
            full = valid.get_test()["coord"].tolist() if step % 8 == 0 else None
            trace.append((data, full, random_state(self.rng)))
        return trace

    def test_resume_after_full_validation(self):
        for shuffle in (True, False):
            for preload in (False, True):
                with self.subTest(shuffle=shuffle, preload=preload):
                    t, v, s = self.setup_readers(shuffle, preload=preload)
                    self.segment(t, v, 1, 20)
                    before = random_state(self.rng)
                    state = json.loads(json.dumps(s.snapshot(20)))
                    self.assertEqual(random_state(self.rng), before)
                    self.assertEqual(state["version"], 2)
                    self.assertEqual(
                        len(state["validation"][0][1]), 11 if shuffle else 0
                    )
                    expected = self.segment(t, v, 21, 40)
                    end = s.snapshot(40)
                    self.rng.seed(13)
                    a, b, r = self.setup_readers(shuffle, state)
                    self.assertEqual(random_state(self.rng), before)
                    self.assertEqual(state, r.snapshot(20))
                    self.assertEqual(self.segment(a, b, 21, 40), expected)
                    self.assertEqual(r.snapshot(40), end)

    def test_lazy_first_use(self):
        t, v, s = self.setup_readers()
        self.segment(t, v, 1, 4)
        mark = s.snapshot(4)
        self.assertEqual(mark["validation"], [[True, None]])
        expected = self.segment(t, v, 5, 16)
        for src in (mark, as_v1(mark)):
            a, b, _ = self.setup_readers(state=src, preload=True)
            self.assertFalse(hasattr(b, "test_set"))
            self.assertEqual(self.segment(a, b, 5, 16), expected)

    def test_legacy_checkpoints(self):
        for shuffle, schedule in ((True, []), (False, [[0, 8]]), (True, [[0, 8]])):
            t, v, s = self.setup_readers(shuffle, schedule=schedule)
            for step in range(1, 21):
                t.get_batch(1)
                if schedule and step % 8 == 0:
                    v.get_test()
            old = as_v1(s.snapshot(20))
            if shuffle and schedule:
                with self.assertRaisesRegex(ValueError, "v1 sampler"):
                    self.setup_readers(shuffle, old, schedule)
                continue
            ref = [t.get_batch(1)["coord"].tolist() for _ in range(20)]
            end = random_state(self.rng)
            a, b, r = self.setup_readers(shuffle, old, schedule)
            if schedule:
                b.get_test()
            self.assertEqual(ref, [a.get_batch(1)["coord"].tolist() for _ in range(20)])
            self.assertEqual(end, random_state(self.rng))
            self.assertEqual(r.snapshot(40)["version"], 2)

    def test_invalid_permutation_and_policy_are_atomic(self):
        t, v, s = self.setup_readers()
        self.segment(t, v, 1, 20)
        good = s.snapshot(20)
        for field, value in (
            ("validation", []),
            ("validation", [[True, [0] * 11]]),
            ("validation", [[True, [False, *range(1, 11)]]]),
            ("validation", [[False, []]]),
            ("schedule", [[0, 9]]),
        ):
            bad = copy.deepcopy(good)
            bad[field] = value
            del bad["digest"]
            bad["digest"] = _digest(bad)
            before = v.test_set
            with self.assertRaises(ValueError):
                s._restore(bad, 20)
            self.assertIs(before, v.test_set)
            self.assertEqual(s.snapshot(20), good)
        with self.assertRaises(ValueError):
            self.setup_readers(False, good)
        with self.assertRaises(ValueError):
            self.setup_readers(True, good, [[8, 8]])
