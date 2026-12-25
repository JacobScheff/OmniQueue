import unittest

import torch

from ml.compare_spikes import evaluation_dates, ranking
from ml.data import DOWN, OVERFLOW, UNKNOWN
from ml.events import EVENT_WIDTH, SPIKE, V4
from ml.fit_spikes import batch_loss, joint_optimizer, run_epoch
from ml.model import build_model
from ml.spikes import LAGS, SpikeHead, spike_targets


class SpikeTests(unittest.TestCase):
    def test_forward_holdout_excludes_every_split_and_checks_chronology(self):
        source = dict(train_dates=["01"], validation_dates=["02"], test_dates=["03"],
                      split={"method": "chronological"})
        days = {key: {"timestamps": [0, 300]} for key in ("00", "01", "02", "03", "04")}
        self.assertEqual(evaluation_dates(source, days, True), ["04"])
        self.assertEqual(evaluation_dates(source, days, False), ["03"])
        with self.assertRaisesRegex(ValueError, "out of order"):
            evaluation_dates(dict(source, train_dates=["05"]), days, True)
        with self.assertRaisesRegex(ValueError, "disjoint"):
            evaluation_dates(dict(source, train_dates=["02"]), days, False)
        with self.assertRaisesRegex(ValueError, "No later"):
            evaluation_dates(source, {}, True)

    def test_joint_training_updates_shared_weights_and_validation_changes_none(self):
        torch.manual_seed(12)
        model = build_model(architecture=SPIKE, num_rides=3, embedding_size=4, hidden_size=8,
                            predict_closed=True)
        tokens = torch.randint(0, 10, (2, 16, 3))
        features = torch.randn(2, 15, 6 + EVENT_WIDTH)
        dataset = torch.utils.data.TensorDataset(tokens[:, :-1], features, tokens[:, 1:])
        loader = torch.utils.data.DataLoader(dataset, batch_size=2)
        optimizer = joint_optimizer(model)
        initial = {k: v.clone() for k, v in model.state_dict().items()}
        run_epoch(model, loader, "cpu", optimizer, joint=True)
        trained = {k: v.clone() for k, v in model.state_dict().items()}
        for key in ("gru.weight_ih_l0", "attention.0.linear1.weight", "spike.summary.weight",
                    "spike.correction.weight", "availability_output.weight"):
            self.assertFalse(torch.equal(trained[key], initial[key]), key)
        score = run_epoch(model, loader, "cpu", joint=True)
        self.assertEqual(score, run_epoch(model, loader, "cpu", joint=True))
        self.assertFalse(model.training)
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, trained[key]), key)

    def test_labels_require_consecutive_readings_and_numeric_windows(self):
        origin = torch.tensor([3, 3, 3, DOWN, 3, 3])
        future = torch.tensor([[6, 7, 3, 12], [6, 3, 6, 3], [3, 6, 6, 6],
                               [3, 3, 3, 3], [6, 6, UNKNOWN, 3], [3, OVERFLOW, 3, 3]])
        valid, event, peak, duration = spike_targets(origin, future)
        self.assertEqual(valid.tolist(), [True]*3 + [False]*3)
        self.assertEqual(event[valid].tolist(), [True, False, True])
        self.assertEqual(peak[valid].tolist(), [20, 0, 15])
        self.assertEqual(duration[valid].tolist(), [10, 0, 15])

    def test_lagged_edges_are_directed_without_self_loops(self):
        head = SpikeHead(8, 4, 3, True)
        history = torch.ones(3, LAGS + 1)
        history[0, -1] = DOWN
        with torch.no_grad():
            head.edges[0, -1, 0, 0] = 10
            head.edges[0, -1, 0, 1] = 2
            head.edges[0, -1, 2, 0] = 3
            head.edges[0, -2, 0, 2] = 4
        self.assertEqual(head.messages(history)[:, 0].tolist(), [0, 2, 0])
        history[0, -2] = DOWN
        self.assertEqual(head.messages(history)[:, 0].tolist(), [0, 0, 4])
        history[0, -3] = UNKNOWN
        self.assertFalse(head.messages(history).any())

    def test_ties_have_no_arbitrary_ranking_advantage(self):
        metrics = ranking(torch.ones(4), torch.tensor([True, False, True, False]))
        self.assertEqual(metrics["average_precision"], .5)

    def test_streaming_matches_full_history_and_preserves_availability(self):
        torch.manual_seed(3)
        settings = dict(num_rides=3, embedding_size=4, hidden_size=8, predict_closed=True)
        base = build_model(architecture=V4, **settings).eval()
        tokens = torch.randint(0, 15, (2, 17, 3))
        tokens[0, 6:9, 2] = DOWN
        features = torch.randn(2, 17, 6 + EVENT_WIDTH)
        expected, _ = base(tokens, features)
        for graph in (False, True):
            model = build_model(architecture=SPIKE, graph=graph, **settings).eval()
            model.load_state_dict(base.state_dict(), strict=False)
            raw, _ = model(tokens, features)
            torch.testing.assert_close(raw.exp(), expected.exp())
            with torch.no_grad():
                model.spike.correction.weight.normal_()
                if graph:
                    model.spike.edges.normal_()
            full, states = model(tokens, features, return_state_sequence=True)
            torch.testing.assert_close(full[..., DOWN:], expected[..., DOWN:])
            torch.testing.assert_close(full[..., :DOWN].exp().sum(-1), expected[..., :DOWN].exp().sum(-1))
            first, hidden = model(tokens[:, :8], features[:, :8])
            last, final = model(tokens[:, 8:], features[:, 8:], hidden)
            torch.testing.assert_close(full, torch.cat((first, last), 1))
            torch.testing.assert_close(states[:, :, -1], final)
            args = (hidden, tokens[:, 7], features[:, 8:10], [3, 6])
            logits, (risk, peak, duration) = model.query(*args)
            self.assertTrue(torch.isfinite(risk).all())
            self.assertTrue((peak >= 15).all())
            self.assertTrue((duration >= 10).all() and (duration <= 30).all())
            torch.testing.assert_close(logits[..., DOWN:], base.horizon_logits(*args)[..., DOWN:])

    def test_fitting_only_updates_new_layers_and_handles_short_days(self):
        model = build_model(architecture=SPIKE, num_rides=3, embedding_size=4, hidden_size=8,
                            predict_closed=True, graph=True).eval()
        t = torch.randint(0, 10, (2, 10, 3))
        f = torch.randn(2, 9, 6 + EVENT_WIDTH)
        y = t[:, 1:].clone()
        y[1, 3:] = UNKNOWN
        wait, aux = batch_loss(model, (t[:, :-1], f, y), "cpu", training=True)
        (wait + aux).backward()
        self.assertTrue(torch.isfinite(wait + aux))
        self.assertIsNone(model.gru.weight_ih_l0.grad)
        self.assertGreater(float(model.spike.edges.grad.abs().sum()), 0)
        self.assertGreater(float(model.spike.correction.weight.grad.abs().sum()), 0)
        self.assertGreater(float(model.spike.summary.weight.grad.abs().sum()), 0)
