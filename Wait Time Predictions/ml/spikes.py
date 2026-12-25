"""Spike-aware wait forecasts with a schedule-aware v4 backbone."""
import torch
from torch import nn
from torch.nn import functional as F

from ml.data import DOWN, OVERFLOW, UNKNOWN, WAIT_STEP
from ml.events import SPIKE, V4
from ml.model import HorizonWaitPredictor

JUMP = 15 // WAIT_STEP
WINDOWS = (3, 6, 12)
LAGS = 6


def spike_targets(origin, future):
    """Label fully observed numeric windows. Ignore isolated one-tick peaks.

    future is [..., rides, ticks]. Duration counts all elevated ticks in
    qualifying runs within the window, including both ends of each run.
    """
    valid = (origin >= 0) & (origin < OVERFLOW)
    valid &= ((future >= 0) & (future < OVERFLOW)).all(-1)
    delta = future - origin.unsqueeze(-1)
    high = delta >= JUMP
    pairs = high[..., 1:] & high[..., :-1]
    sustained = F.pad(pairs, (1, 0)) | F.pad(pairs, (0, 1))
    peak = delta.masked_fill(~sustained, 0).amax(-1)
    return valid, sustained.any(-1), peak * WAIT_STEP, sustained.sum(-1) * 5


class SpikeHead(nn.Module):
    def __init__(self, hidden, embedding, rides, graph):
        super().__init__()
        self.hidden_size = hidden
        self.encoder = nn.Sequential(nn.Linear(hidden + embedding + 5 + (4 if graph else 0), 64),
                                     nn.GELU(), nn.Linear(64, 32), nn.GELU())
        self.summary = nn.Linear(32, 3)
        self.correction = nn.Linear(35, 2)
        nn.init.zeros_(self.correction.weight)
        nn.init.zeros_(self.correction.bias)
        if graph:
            # Each source -> destination has a distinct filter per event and age.
            self.edges = nn.Parameter(torch.zeros(4, LAGS, rides, rides))
            self.register_buffer("off_diagonal", 1 - torch.eye(rides), persistent=False)

    def messages(self, history):
        # Oldest to newest. Only measured transitions can send a message.
        a, b = history[..., :-1], history[..., 1:]
        numeric_a, numeric_b = (a >= 0) & (a < OVERFLOW), (b >= 0) & (b < OVERFLOW)
        events = torch.stack((numeric_a & (b == DOWN), (a == DOWN) & numeric_b,
                              numeric_a & numeric_b & (b - a >= JUMP),
                              numeric_a & numeric_b & (a - b >= JUMP)), -1)
        return torch.einsum("...sle,elsd->...de", events.float(), self.edges * self.off_diagonal)

    def forward(self, logits, states, identities, leads):
        """Adjust the shape of the conditional wait distribution only."""
        hidden = states[..., :self.hidden_size]
        current = states[..., self.hidden_size]
        numeric = (current >= 0) & (current < OVERFLOW)
        base = logits[..., :DOWN]
        log_mass = base.logsumexp(-1, keepdim=True)
        delta = torch.arange(DOWN, device=base.device) - current.unsqueeze(-1)
        tail = delta >= JUMP
        p = (base.softmax(-1) * tail).sum(-1).clamp(1e-5, 1 - 1e-5)
        lead = leads.float().expand(current.shape[:-1]).unsqueeze(-1).expand_as(current)
        features = [hidden, identities.expand(*current.shape, -1),
                    torch.stack((current / OVERFLOW, states[..., self.hidden_size + 1].log1p() / 5,
                                 lead.log1p() / 5, p, p.logit() / 5), -1)]
        if hasattr(self, "edges"):
            features.append(self.messages(states[..., -(LAGS + 1):]))
        encoded = self.encoder(torch.cat(features, -1))
        risk, magnitude, duration = self.summary(encoded).unbind(-1)
        risk = risk + p.logit()
        peak = 15 + 15 * F.softplus(magnitude)
        minutes = 10 + (lead * 5 - 10).clamp_min(0) * duration.sigmoid()
        summary = torch.stack((risk.sigmoid(), peak / 30, minutes / 60), -1)
        scale, slope = self.correction(torch.cat((encoded, summary), -1)).tanh().unbind(-1)
        adjustment = scale.unsqueeze(-1) * tail + slope.unsqueeze(-1) * (delta / 6).clamp(-2, 2)
        adjusted = (base + adjustment).log_softmax(-1) + log_mass
        waits = torch.where(numeric.unsqueeze(-1), adjusted, base)
        return torch.cat((waits, logits[..., DOWN:]), -1), (risk, peak, minutes)


class SpikePredictor(HorizonWaitPredictor):
    """Append the last seven observed tokens to each v4 state for lagged edges."""

    def __init__(self, *, architecture=SPIKE, graph=False, **settings):
        super().__init__(architecture=V4, **settings)
        self.architecture = architecture
        self.requires_grad_(False)
        self.spike = SpikeHead(self.hidden_size, self.ride_embedding.embedding_dim, self.num_rides, graph)

    def correct(self, logits, states, leads):
        return self.spike(logits, states, self.ride_embedding.weight, leads)

    def forward(self, tokens, next_time_features, hidden=None, *, return_state_sequence=False):
        raw, states = super().forward(tokens, next_time_features, hidden, return_state_sequence=True)
        prefix = (tokens.new_full((len(tokens), LAGS, self.num_rides), UNKNOWN) if hidden is None
                  else hidden[0, ..., -LAGS:].long().transpose(1, 2))
        history = torch.cat((prefix, tokens), 1).unfold(1, LAGS + 1, 1)
        states = torch.cat((states[0], history), -1)
        immediate, _ = self.correct(raw, states, tokens.new_ones(1))
        return immediate, (states if return_state_sequence else states[:, -1]).unsqueeze(0)

    def query(self, origin_states, origin_tokens, future_features, leads):
        """Return wait logits and (risk logit, peak increase, elevated minutes).

        Read the spike outputs for 3, 6 and 12 ticks with a numeric origin.
        Peak and elevated minutes are conditional on a sustained spike.
        """
        raw = super().horizon_logits(origin_states, origin_tokens, future_features, leads)
        states = origin_states[0].unsqueeze(1).expand(-1, raw.size(1), -1, -1)
        return self.correct(raw, states, torch.as_tensor(leads, device=raw.device))

    def horizon_logits(self, origin_states, origin_tokens, future_features, leads):
        return self.query(origin_states, origin_tokens, future_features, leads)[0]
