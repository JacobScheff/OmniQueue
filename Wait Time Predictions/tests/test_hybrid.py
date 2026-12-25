"""Regression tests for the local Disneyland hybrid experiment."""
import unittest
from collections import Counter
from types import SimpleNamespace

import numpy as np
import torch

from ml.availability import decode_availability_sequence
from ml.compare_hybrid import adjust, fit_median_shift, paired_counts, screen
from ml.compare_waits import score_pairs
from ml.data import CLOSED, DOWN, OVERFLOW, UNKNOWN, VOCAB_SIZE
from ml.hybrid import corrected_marginals, fit_shift, shift_distribution
from ml.hybrid_features import N, preference, recent_sources, snapshots
from ml.hybrid_folds import folds
from ml.hybrid_routes import PARK, app_matrix, export
from ml.hybrid_shadow import ShadowCorrection
from ml.run import summarize_probabilities


class HybridTests(unittest.TestCase):
    def test_folds_are_forward_and_disjoint(self):
        blocks = list(folds(range(426)))
        self.assertEqual([len(test) for _, _, test in blocks], [42]*4 + [78])
        self.assertEqual([t for _, _, test in blocks for t in test], list(range(180, 426)))
        for train, val, test in blocks:
            self.assertLess(max(train), min(val))
            self.assertLess(max(val), min(test))
            self.assertEqual(len(val), 28)
        with self.assertRaises(ValueError):
            export(SimpleNamespace(PARK_ID="other"), [])

    def test_directed_routes_queue_and_access(self):
        nodes = [dict(type="node", id=i, lat=33., lon=-117. + i*.0002) for i in range(3)]
        def way(ids, **tags):
            return dict(type="way", nodes=ids, tags=tags)
        graph = dict(entrance=0, elements=nodes + [way([0, 1, 2], **{"oneway:foot": "yes"}),
                                                 way([2, 0], footway="queue"),
                                                 way([2, 0], access="private")])
        matrix, fallback = app_matrix(graph, {0: (33., -117.), 1: (33., -116.9996)})
        self.assertEqual(fallback, [(1, 0)])
        self.assertAlmostEqual(matrix[1, 0] / matrix[0, 1], 1.3, places=4)
        self.assertEqual(matrix[0, 0], 0)
        self.assertEqual(matrix[0, 2], -1)

    def test_onsets_are_counted_once_and_expire(self):
        x = np.full((5, N), 6)
        x[1:, 0] = DOWN
        x[1:, 1] = CLOSED
        x[2:, 2] = DOWN
        x[:, 3] = DOWN
        prior, age = recent_sources(x[:4])
        self.assertEqual(prior[:4].tolist(), [30, -1, 30, -1])
        self.assertEqual(age[:4].tolist(), [2, 0, 1, 0])
        self.assertEqual(recent_sources(x)[0][0], -1)

    def test_no_future_or_interpolation_leakage(self):
        ids = list(map(str, range(N)))
        rides = [dict(id=i) for i in ids]
        day = dict(rides=rides, timestamps=[300, 600, 900, 1200], tokens=[[5]*N for _ in range(4)])
        day["tokens"][2][0] = DOWN
        profile = dict(expected=np.ones((7, 24, N)), load=np.ones((24, N)), attraction=np.ones(N))
        def at_origin():
            return dict(snapshots("2026-07-01", day, rides, profile, [[.1]*6]*N, ids)).get(2)
        state = at_origin()
        day["tokens"][3] = [UNKNOWN]*N
        changed = at_origin()
        day["tokens"].pop()
        day["timestamps"].pop()
        truncated = at_origin()
        for key in state:
            np.testing.assert_equal(state[key], changed[key])
            np.testing.assert_equal(state[key], truncated[key])
        day["interpolated_ticks"] = {"600": [300, 900]}
        self.assertIsNone(at_origin())
        del day["interpolated_ticks"]
        day["timestamps"][-1] += 300
        self.assertIsNone(at_origin())

    def test_shift_conserves_statuses_and_overflow(self):
        p = torch.rand(3, 6, N, VOCAB_SIZE).softmax(-1)
        p[0, :, :, :] = 0
        p[0, :, :, UNKNOWN] = 1
        shift = torch.randn(3, 6, N) * 4
        result = shift_distribution(p, shift)
        self.assertTrue(torch.equal(result[..., OVERFLOW:], p[..., OVERFLOW:]))
        self.assertTrue(torch.equal(shift_distribution(p, shift*0), p))
        self.assertTrue((result >= 0).all())
        torch.testing.assert_close(result.sum(-1), p.sum(-1))
        prev = torch.zeros(3, N, dtype=torch.long)
        a, b = [decode_availability_sequence(q, prev) for q in (p, result)]
        self.assertTrue(torch.equal(a.clamp_min(OVERFLOW), b.clamp_min(OVERFLOW)))
        self.assertLessEqual((a-b).abs().max(), 1)
        single = p[0]
        self.assertIs(corrected_marginals(single, None, {}, {}, {}, 4, "", None), single)

    def test_fit_direction_and_boundary(self):
        p = torch.zeros(8, VOCAB_SIZE)
        p[:, 4] = 1
        x = torch.ones(8, 1)
        w = fit_shift(x, p, torch.full((8,), 5))
        self.assertGreater(w.item(), 0)
        q = shift_distribution(p, (x @ w))
        # Ridge shrinkage retains some mass in bucket 4 but moves the median.
        self.assertTrue((q[:, 5] > .5).all())
        self.assertTrue((q[:, 5] < 1).all())
        p.zero_()
        p[:, 0] = 1
        self.assertTrue(torch.equal(p, shift_distribution(p, -torch.ones(8))))

    def test_shadow_reports_original_availability_exactly(self):
        p = torch.rand(6, 1, VOCAB_SIZE, generator=torch.Generator().manual_seed(7)).softmax(-1)
        shifted = shift_distribution(p, torch.ones(6, 1))
        args = (p, [{"id": "ride"}], range(6), torch.tensor([4]))
        before = summarize_probabilities(*args)
        after = summarize_probabilities(*args, wait_probabilities=shifted)
        for a, b in zip(before, after):
            old, new = a["rides"][0], b["rides"][0]
            self.assertNotEqual(old.pop("wait_minutes"), new.pop("wait_minutes"))
            self.assertEqual(old, new)

    def test_median_weighted_fit(self):
        p = torch.zeros(8, VOCAB_SIZE)
        p[:, 4] = .51
        p[:, 5] = .49
        w = fit_median_shift(torch.ones(8, 1), p, torch.full((8,), 5))
        self.assertTrue(torch.isfinite(w).all())
        self.assertGreater(w.item(), 0.)

    def test_simulator_must_beat_simpler_alternative(self):
        primary = dict(mae_delta=-.03, baseline=dict(mae=4.), day_bootstrap_95=[-.04, -.01])
        quantiles = dict(pinball=[1., 1., 1.], coverage=.8)
        arm = dict(primary=primary, by_lead={m: primary for m in (15, 30, 60, 120)}, affected=quantiles)
        results = dict(arms={"app_sim": arm}, affected_baseline=quantiles,
                       incremental={"app_sim_vs_app": dict(primary=dict(primary, mae_delta=-.002))})
        self.assertTrue(screen(results, "app_sim")["needs_forward_test"])
        self.assertEqual(screen(results, "app_sim", "app")["failed"], ["incremental simulator benefit"])

    def test_sparse_scores_equal_full_comparison(self):
        y = torch.tensor([5, 6, 2, DOWN, UNKNOWN, 7])
        a = torch.tensor([4, 7, 2, DOWN, CLOSED, CLOSED])
        b = torch.tensor([5, 6, 1, DOWN, CLOSED, CLOSED])
        changes = paired_counts(a[:3], b[:3], y[:3])
        self.assertEqual(adjust(score_pairs(a, a, y), Counter(), changes), score_pairs(a, b, y))

    def test_guest_mix_excludes_destination(self):
        x = np.zeros((12, N))
        x[:, 0] = 100
        contrast = preference(x, np.zeros(N, dtype=bool))
        self.assertEqual(contrast[0], 0)
        self.assertGreater(contrast[28], 0)
        self.assertLess(contrast[14], 0)
        self.assertFalse(preference(x[:11], np.zeros(N, dtype=bool)).any())

    def test_shadow_fallback_and_unchanged_leads(self):
        ids = list(map(str, range(N)))
        rides = [dict(id=i) for i in ids] + [dict(id="station")]
        profile = dict(expected=np.ones((7, 24, N)), load=np.ones((24, N)), attraction=np.ones(N))
        config = dict(profile=profile, matrices={}, parameters={}, draws=4, ids=ids,
                      hazards=[[.1]*6]*(N+1))
        weights = torch.zeros(22)
        weights[0] = 1
        bundle = dict(park=PARK.id, rides=ids + ["station"], config=config,
                      arms={"recalibration": dict(weights=weights)})
        shadow = ShadowCorrection(bundle, "recalibration", budget_ms=10000)
        history = dict(rides=rides, timestamps=[300, 600, 900], tokens=[[5]*(N+1) for _ in range(3)])
        p = torch.zeros((8, N+1, VOCAB_SIZE))
        p[:, :, 4] = 1
        self.assertIs(shadow(PARK, rides, "2026-01-01", history, p), p)
        history["tokens"][2][0] = DOWN
        q = shadow(PARK, rides, "2026-01-01", history, p)
        self.assertEqual(shadow.status, "applied")
        self.assertTrue(torch.equal(q[:, [0, N]], p[:, [0, N]]))
        self.assertTrue(torch.equal(q[[0, 6, 7]], p[[0, 6, 7]]))
        self.assertTrue((q[1:6, 1:N, 5] == 1).all())
        with self.assertWarns(UserWarning):
            self.assertIs(shadow(PARK, rides[::-1], "2026-01-01", history, p), p)
        shadow.budget_ms = 0
        with self.assertWarns(UserWarning):
            self.assertIs(shadow(PARK, rides, "2026-01-01", history, p), p)
