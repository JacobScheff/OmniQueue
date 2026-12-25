"""Descriptive wait-change tables for the local Disneyland rules experiment.

Each table counts actual five-minute sign changes at a given lead. The
calendar, crowd offsets, momentum bands and sample-size cutoffs are fixed
rules. No fitted parameters or checkpoint outputs enter these tables.
"""
from dataclasses import dataclass

import numpy as np

from ml.data import DOWN, OVERFLOW, TICK_SECONDS, WAIT_STEP
from ml.wait_rules import SLOTS, WaitRules, numeric, rolling


@dataclass
class DayLevels:
    normal: np.ndarray
    recent: np.ndarray
    sustained: np.ndarray
    short: np.ndarray
    medium: np.ndarray
    long: np.ndarray
    earlier: np.ndarray
    momentum: np.ndarray
    recovery: np.ndarray


def movement(tokens):
    """Classify a move over the last three posted readings, newest first."""
    known = numeric(tokens)
    change = np.zeros_like(tokens, dtype=float)
    change[1:] = np.where(known[1:] & known[:-1], np.diff(tokens, axis=0) * WAIT_STEP, 0)
    push = .18 * change + .1 * rolling(change, 2) + .03 * rolling(change, 3)
    return np.digitize(push, [-3, -1, -.1, .1, 1, 2.5, 4.5])


def recovery_age(tokens):
    """Number of ticks since a DOWN reading, capped beyond the rebound."""
    index = np.arange(len(tokens))[:, None]
    last = np.maximum.accumulate(np.where(tokens == DOWN, index, -100), axis=0)
    return np.minimum(index - last, 10)


class Changes:
    """Distribution of observed movements, in buckets relative to the current sign."""
    radius = 10
    bins = 39  # gap from -9.5 to +9.5 wait buckets in half-bucket increments

    def __init__(self, ride_count, rides, current, target, gap, direction, short):
        width = 2 * self.radius + 1
        shift = (target - current).clip(-self.radius, self.radius) + self.radius
        center = np.rint(2 * gap).astype(int).clip(-19, 19) + 19
        key = rides * self.bins + center
        self.tables = []
        for group, size, _ in self.groups(current, direction, short):
            shape = ride_count, self.bins, size, width
            index = (key * size + group) * width + shift
            counts = np.bincount(index, minlength=np.prod(shape)).reshape(shape)
            # Include a fraction of the adjacent gap bins to smooth rounding.
            freq = counts.astype(np.float32)
            freq[:, 1:] += .3 * counts[:, :-1]
            freq[:, :-1] += .3 * counts[:, 1:]
            self.tables.append(freq.reshape(-1, width))
        self.short = short

    @staticmethod
    def groups(current, direction, short):
        # Pool rare waits above 95 minutes. When few examples exist, use
        # the broader counts as 40–100 additional observations.
        yield 0, 1, 0
        sign = current.clip(0, 19)
        if short:
            yield direction, 8, 40
            yield sign * 8 + direction, 160, 65
        else:
            yield sign, 20, 100

    def distribution(self, rides, current, gap, direction):
        """Relative sign-change probabilities and a mask for supported lookups."""
        lower = np.floor(2 * gap).astype(int).clip(-19, 18)
        fraction = (2 * gap - lower).clip(0, 1)[:, None]
        key = rides * self.bins + lower + 19
        mass = 0
        for counts, (group, size, prior) in zip(self.tables, self.groups(current, direction, self.short)):
            row = key * size + group
            freq = counts[row] * (1 - fraction) + counts[row + size] * fraction
            mass = (freq + prior * mass) / (freq.sum(1, keepdims=True) + prior).clip(1)
        return mass, (mass.sum(1) > .95) & (abs(gap) <= 9.5)

    def lookup(self, rides, current, gap, direction, fallback, exact):
        mass, supported = self.distribution(rides, current, gap, direction)
        # Median minimizes absolute minute error. Mode favors exact signs.
        pick = mass.argmax(1) if exact else (mass.cumsum(1) < .5).sum(1)
        value = (current + pick - self.radius).clip(1, OVERFLOW - 1)
        return np.where(supported, value, fallback)


class RefinedRules(WaitRules):
    def __init__(self, names, calendar, records, leads):
        leads = tuple(leads)
        if any(not 0 < t * 60 < SLOTS * TICK_SECONDS or t * 60 % TICK_SECONDS for t in leads):
            raise ValueError("Expected positive five-minute leads within the operating day")
        records = records.astype(np.int64, copy=False)
        super().__init__(names, calendar, records)
        self._masks(names)
        # Estimate an ordinary clock curve for each reference day from the
        # other dates. No validation or test dates are supplied here.
        curves = [self._clock_profile(day, exclude=i)[0] for i, day in enumerate(calendar)]
        pressure = np.stack([self._departures(x, curve)[0][:, 0] for x, curve in zip(records, curves)])
        self.weekday = self._calendar_offsets(pressure, [d.day.weekday() for d in calendar])
        self.hours = self._calendar_offsets(pressure, [d.closing for d in calendar])
        history = [self._levels(c, t, normal) for c, t, normal in zip(calendar, records, curves)]
        direction = np.stack([row.momentum for row in history])
        self.changes = {}
        for minutes in leads:
            h = minutes * 60 // TICK_SECONDS
            expected = np.stack([self._expected(row, h) for row in history])
            earlier, later = records[:, :-h], records[:, h:]
            valid = numeric(earlier) & numeric(later)
            rides = np.broadcast_to(np.arange(len(names)), earlier.shape)[valid]
            current = earlier[valid]
            gap = expected[:, :-h][valid] / WAIT_STEP - current
            self.changes[minutes] = Changes(len(names), rides, current, later[valid], gap,
                                            direction[:, :-h][valid], h <= 6)

    def _masks(self, names):
        def includes(*parts):
            return np.array([any(p in n for p in parts) for n in names])

        # These groups reflect how long above-normal postings persist.
        self.slow = includes("Tiana", "Pirates", "Star Tours", "Nemo", "small world", "Haunted", "Carrousel")
        self.fast = includes("Peter Pan", "Alice", "Roger Rabbit", "Winnie", "GADGET", "Snow White",
                             "Toad", "Pinocchio")
        self.family = includes("Peter Pan", "Snow White", "Pinocchio", "Toad", "Dumbo", "Alice", "Orbitor",
                               "Nemo", "Autopia", "Tea Party", "Casey", "Winnie", "Carrousel")
        self.thrill = includes("Big Thunder", "Space Mountain", "Indiana", "Rise of", "Matterhorn",
                               "Runaway Railway", "Haunted")
        self.rabbit = includes("Roger Rabbit")
        self.rebound = includes("Big Thunder", "Space Mountain", "Indiana", "Rise of")

    @staticmethod
    def _calendar_offsets(pressure, keys):
        """Typical residual after the first calendar pass, smoothed over one hour."""
        result = {}
        for key in set(keys):
            group = pressure[np.asarray(keys) == key]
            if len(group) >= 9:
                result[key] = np.convolve(group.mean(0), np.ones(13) / 13, mode="same")
        return result

    def _levels(self, day, tokens, normal):
        adjustment = (.9 * self.weekday.get(day.day.weekday(), 0)
                      + .7 * self.hours.get(day.closing, 0))
        normal = normal + self.sensitivity * np.asarray(adjustment).reshape(-1, 1)
        recent, sustained, local = self._departures(tokens, normal)
        known = numeric(tokens)

        def average(width, extra):
            return rolling(local, width) / (rolling(known, width) + extra)

        # Isolate the level before a recent jump (25–95 minutes ago).
        earlier = (rolling(local, 20) - rolling(local, 5)) / (rolling(known, 20) - rolling(known, 5) + 6)
        return DayLevels(normal, recent, sustained, average(8, 4), average(24, 10), average(72, 12), earlier,
                         movement(tokens), recovery_age(tokens))

    def _expected(self, row, h):
        """Typical destination wait in minutes, before counting sign changes."""
        origin = np.arange(len(row.recent))[:, None]
        dest = (origin[:, 0] + h).clip(max=SLOTS - 1)
        crowd = (.68 * (row.recent - row.sustained) * np.exp(-h / 36)
                 + row.sustained * np.exp(-h / 310))
        ride = (.5 * row.medium * np.exp(-h / 42) + .35 * row.long * np.exp(-h / 130)
                + .22 * row.short * np.exp(-h / 25))
        ride *= np.where(self.fast, .42, np.where(self.slow, 1.35, 1))
        ride[:, self.water] = (.48 * row.short[:, self.water] * np.exp(-h / 35)
                               + 1.05 * row.medium[:, self.water] * np.exp(-h / 160))
        for group in (self.family, self.thrill):
            if group.any():
                shared = (.65 * row.short[:, group] + .35 * row.medium[:, group]).mean(1, keepdims=True)
                ride[:, group] += .6 * np.exp(-h / 40) * shared
        if h <= 3:
            # A spike is unlikely to persist if the ride was quiet for
            # most of the previous hour. Keep more inertia on slow rides.
            ride += (.6 * row.earlier - .6 * row.short) * np.where(self.slow, .35, 1)
        level = row.normal[dest] + self.sensitivity[dest] * crowd + ride
        # Most underestimation occurred as queues formed in the morning.
        return level.clip(0)**2 + (.28 + .7 * (origin < 55)) * (level > 4)

    def _reopening(self, tokens, prediction, expected, age, h):
        """Use a separate clock for the first 45 minutes after a DOWN spell."""
        live = numeric(tokens) & numeric(prediction)
        gap = expected - tokens * WAIT_STEP
        if h == 1:
            # The first sign can still be stale. A very low sign two or
            # three updates later tends to jump as the queue refills.
            prediction[live & (age == 1)] = tokens[live & (age == 1)]
            refill = live & self.rebound & (age >= 2) & (age <= 5)
            jump = np.where(gap >= 25, 2, np.where((age >= 3) & (gap > 12), 1, 0))
            prediction[refill] = np.minimum(tokens[refill] + jump[refill], OVERFLOW - 1)
        elif 6 <= h <= 12:
            # The four strongest rebounds peak about 30 minutes after
            # restarting. A first reading near the old high is unreliable.
            recovering = live & (age < 10) & (self.thrill | self.rabbit)
            peak = np.interp(age + h, [7, 10, 15, 22], [5, 5, 3, 1])
            correction = np.where(self.rebound, peak, peak * .5)
            adjusted = expected + correction
            mix = np.where((age <= 2) | (gap > 8), .85, .55)
            wait = (1 - mix) * prediction * WAIT_STEP + mix * adjusted
            prediction[recovering] = np.rint(wait[recovering] / WAIT_STEP).clip(1, OVERFLOW - 1)

    def forecast(self, today, tokens, leads, *, exact=False):
        """Keep the original availability decisions and replace numeric waits only."""
        return self.compare_forecasts(today, tokens, leads, exact=exact)[1]

    def compare_forecasts(self, today, tokens, leads, *, exact=False):
        """Return both revisions for a replay with identical coverage."""
        tokens = tokens.astype(np.int64, copy=False)
        result = super().forecast(today, tokens, leads, exact=exact)
        original = {minutes: prediction.copy() for minutes, prediction in result.items()}
        row = self._levels(today, tokens, self.profile(today)[0])
        for minutes, prediction in result.items():
            if minutes not in self.changes:
                raise ValueError(f"No reference counts for {minutes} minutes")
            h = minutes * 60 // TICK_SECONDS
            expected = self._expected(row, h)
            live = numeric(tokens) & numeric(prediction)
            rides = np.nonzero(live)[1]
            gap = expected[live] / WAIT_STEP - tokens[live]
            prediction[live] = self.changes[minutes].lookup(
                rides, tokens[live], gap, row.momentum[live], prediction[live], exact)
            if not exact:
                self._reopening(tokens, prediction, expected, row.recovery, h)
        return original, result
