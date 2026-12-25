"""Local Disneyland wait rules. All time indices are five-minute slots from 07:00."""
from dataclasses import dataclass
from datetime import date, datetime

import numpy as np

from ml.data import CLOSED, DOWN, OVERFLOW, REFURBISHMENT, TICK_SECONDS, UNKNOWN, WAIT_STEP
from ml.events import V4, event_slots

SLOTS = 21 * 3600 // TICK_SECONDS  # 07:00 to 04:00 next morning


@dataclass(frozen=True)
class Calendar:
    day: date
    opening: int
    closing: int  # exclusive, from operating schedule
    parade: tuple
    fireworks: tuple
    headline: tuple

    @classmethod
    def from_schedule(cls, day, timezone):
        """Read published hours and frozen opening events, never future waits."""
        ticks = day["expected_timestamps"]
        opening = datetime.fromtimestamp(ticks[0], timezone)
        start = int(opening.replace(hour=7, minute=0, second=0).timestamp())

        def slot(t):
            return (t - start) // TICK_SECONDS

        events = event_slots(day, V4)
        shows = [tuple(slot(t) for t in events[i]) if events else () for i in (0, 2, 3)]
        return cls(opening.date(), slot(ticks[0]), slot(ticks[-1]) + 1, *shows), start


def smooth(x):
    """Smooth historical sums and counts across adjacent clock slots."""
    padded = np.pad(x, ((0, 0), (2, 2), (0, 0)), mode="edge")
    return (padded[:, :-4] + 2 * padded[:, 1:-3] + 3 * x
            + 2 * padded[:, 3:-1] + padded[:, 4:]) / 9


def rolling(x, width):
    total = x.cumsum(axis=0)
    total[width:] -= total[:-width]
    return total


def age_of_reading(tokens):
    changed = np.vstack([np.ones_like(tokens[:1], bool), tokens[1:] != tokens[:-1]])
    i = np.arange(len(tokens))[:, None]
    return i - np.maximum.accumulate(i * changed, axis=0)


def numeric(x):
    return (x >= 0) & (x < OVERFLOW)


class WaitRules:
    def __init__(self, names, calendar, records):
        """records[day, clock slot, ride] is the reference archive only."""
        if not calendar or records.shape != (len(calendar), SLOTS, len(names)):
            raise ValueError("Expected archive days aligned to the Disneyland clock and ride list")
        self.calendar = calendar
        self.names = names
        observed = numeric(records)
        # Square roots dampen extreme waits without flattening the busy rides.
        self.count = smooth(observed.astype(np.float32))
        self.total = smooth(np.sqrt(np.where(observed, records * WAIT_STEP, 0).astype(np.float32)))
        self.closed = (records == CLOSED).astype(np.float32)
        self.known = (observed | (records == DOWN) | (records == CLOSED)).astype(np.float32)
        pairs = observed[:, 1:] & observed[:, :-1]
        changes = (records[:, 1:] != records[:, :-1]) & pairs
        self.rate = changes.sum((0, 1)) / pairs.sum((0, 1)).clip(1)
        # Frequency of changes at each posted wait, with 100 ticks of
        # ride-wide history as a fallback for rarely seen buckets.
        def counts(mask):
            _, _, r = np.nonzero(mask)
            key = records[:, :-1][mask].astype(int) * len(names) + r
            return np.bincount(key, minlength=OVERFLOW * len(names)).reshape(OVERFLOW, -1)

        self.turnover = (counts(changes) + 100 * self.rate) / (counts(pairs) + 100)
        self.sensitivity = self.crowd_response()
        # Local preferences for posted buckets (e.g. 45 or 60 over 55).
        histogram = np.stack([np.bincount(x[numeric(x)], minlength=OVERFLOW)
                              for x in records.transpose(2, 0, 1)]).astype(float)
        smoothed = smooth(histogram[None].transpose(0, 2, 1))[0].T
        self.preference = ((histogram + 30) / (smoothed + 30)).clip(.2, 2)
        self.preference[:, 1] = np.clip(histogram[:, 1] / (histogram[:, 2] + 30), .5, 1.2)
        self.preference[:, 2] = np.maximum(self.preference[:, 2], .8)
        self.holiday = np.array(["small world" in n for n in names])
        self.water = np.array(["Tiana" in n for n in names])
        # Number of past outages reaching each age, including ongoing outages.
        ages = np.stack([age_of_reading(row) for row in records])
        self.down = np.stack([((records == DOWN) & (ages == i)).sum((0, 1)) for i in range(36)])

    def crowd_response(self):
        """Half the busy-minus-quiet difference by clock time and ride."""
        normal = self.total.sum(0) / self.count.sum(0).clip(1)
        error = self.total - normal * self.count
        # Aggregate 1 hour around each historical clock slot.
        def hour(x):
            return rolling(np.pad(x, ((0, 0), (6, 6), (0, 0))).transpose(1, 0, 2), 13)[12:].transpose(1, 0, 2)

        total = hour(error)
        count = hour(self.count)
        pressure = total.sum(2) / count.sum(2).clip(1)
        usable = count.sum(2) > 80
        ordered = np.sort(np.where(usable, pressure, np.inf), axis=0)
        size = usable.sum(0)
        idx = np.arange(len(size))

        def average(mask):
            keep = (usable & mask)[:, :, None]
            return (total * keep).sum(0) / (count * keep).sum(0).clip(1)

        quiet = average(pressure <= ordered[size // 4, idx])
        busy = average(pressure >= ordered[3 * size // 4, idx])
        return ((busy - quiet) / 2).clip(.05, 2)

    def profile(self, today):
        """Ordinary day, then evening program and operating-hours adjustments."""
        if any(p.day == today.day for p in self.calendar):
            raise ValueError("Forecast date is in the reference archive")
        return self._clock_profile(today)

    def _clock_profile(self, today, *, exclude=None):
        """Omit one reference day's readings when tabulating past wait changes."""
        distance = np.array([abs((p.day - today.day).days) for p in self.calendar])
        weekday = np.array([p.day.weekday() for p in self.calendar])
        day = today.day.weekday()
        weight = (np.exp(-distance / 24) + .012)
        weight *= 1 + .6 * ((weekday >= 5) == (day >= 5)) + 1.3 * (weekday == day)
        opens = np.array([p.opening == today.opening for p in self.calendar])
        closes = np.array([p.closing == today.closing for p in self.calendar])
        same_show = np.array([(p.parade, p.fireworks, p.headline) ==
                              (today.parade, today.fireworks, today.headline) for p in self.calendar])
        t = np.arange(self.total.shape[1])
        weights = weight[:, None] * np.where(t < 36, 1 + 4 * opens[:, None], 1)
        weights *= np.where(t >= 150, (1 + 3 * same_show[:, None]) * (1 + 2 * closes[:, None]), 1)
        weights = weights.astype(np.float32)
        if exclude is not None:
            weights[exclude] = 0

        def pool(x):
            return np.einsum('dt,dtr->tr', weights, x)

        # Fall back to the ride-wide level for sparse hours.
        count = pool(self.count)
        total = self.total.sum((0, 1))
        samples = self.count.sum((0, 1))
        if exclude is not None:
            total -= self.total[exclude].sum(0)
            samples -= self.count[exclude].sum(0)
        level = total / samples.clip(1)
        normal = (pool(self.total) + .1 * level) / (count + .1)
        # Disneyland's holiday overlay markedly changes "small world" demand.
        def holiday(d):
            return (11, 12) <= (d.month, d.day) or (d.month, d.day) <= (1, 7)

        match = np.array([holiday(p.day) == holiday(today.day) for p in self.calendar])
        selected = weights * match[:, None]
        num = np.einsum('dt,dtr->tr', selected, self.total[:, :, self.holiday])
        den = np.einsum('dt,dtr->tr', selected, self.count[:, :, self.holiday])
        normal[:, self.holiday] = (num + normal[:, self.holiday]) / (den + 1)
        closed = pool(self.closed) / pool(self.known).clip(.1)
        return normal, closed

    def posted_wait(self, tokens, wait, rate, h, exact):
        """Combine a possible unchanged sign with plausible replacement buckets."""
        # Evaluate only the nearby buckets plus the current posting.
        center = np.rint(wait / WAIT_STEP).clip(1, OVERFLOW - 1).astype(int)
        rides = np.arange(len(self.names))
        gap = abs(tokens * WAIT_STEP - wait)
        if h == 1:
            return np.where(numeric(tokens), tokens, center)
        if not exact:
            sticky = 3.5 / np.expm1(h * rate)
            sticky *= np.clip(1.5 - gap / 16, .25, 1.5)
            sticky = np.where(numeric(tokens), sticky, 0)
            delta = wait - tokens * WAIT_STEP
            pick = tokens * WAIT_STEP + np.sign(delta) * np.maximum(abs(delta) - sticky, 0)
            pick += np.where((tokens > 1) & (h <= 6), .45, 0)
            # Break close rounding decisions in favor of common signs.
            low = np.floor(pick / WAIT_STEP).clip(1, OVERFLOW - 2).astype(int)
            bias = (self.preference[rides, low + 1] - self.preference[rides, low]) * 1.8
            return low + (pick + bias >= WAIT_STEP * (low + .5))

        # For exact matches, favor the current sign and strong local modes.
        width = (3 + self.rate * 20) * (1 - .2 * np.exp(-h / 12))
        hold = np.where(numeric(tokens), np.exp(-h * rate * .8) *
                        np.clip(1.5 - gap / (2 * width), .08, 1), 0)
        width = 3 + self.rate * 19
        wait = wait + .3
        best = np.zeros_like(wait)
        choice = center.copy()
        for shift in range(-3, 4):
            bucket = (center + shift).clip(1, OVERFLOW - 1)
            diff = (bucket * WAIT_STEP - wait) / width
            density = np.exp(-.5 * diff**2) * self.preference[rides, bucket]
            # Five minutes is the usual minimum standby sign.
            density *= np.where(bucket == 1, 1.6, 1)
            prob = (1 - hold) * density * WAIT_STEP / (2.5 * width) + hold * (bucket == tokens)
            choice = np.where(prob > best, bucket, choice)
            best = np.maximum(best, prob)
        return np.where(hold > best, tokens, choice)

    def _departures(self, tokens, normal):
        """Separate ride-specific deviations from the park-wide crowd signal."""
        n = len(tokens)
        known = numeric(tokens)
        live = np.sqrt(np.where(known, tokens * WAIT_STEP, 0))
        error = np.where(known, live - normal[:n], 0).clip(-2.5, 2.5)
        slope = self.sensitivity
        total = (error * slope[:n]).sum(1, keepdims=True)
        count = (known * slope[:n]**2).sum(1, keepdims=True)
        recent = rolling(total, 4) / (rolling(count, 4) + 2)
        sustained = rolling(total, 24) / (rolling(count, 24) + 6)
        park = .65 * recent + .35 * sustained
        local = error - park * slope[:n] * known
        return recent, sustained, local

    def forecast(self, today, tokens, leads, *, exact=False):
        """Return [origin, ride] tokens per lead, using inclusive causal prefixes."""
        if tokens.ndim != 2 or tokens.shape[1] != len(self.names) or not 0 < len(tokens) <= SLOTS:
            raise ValueError("Expected a nonempty day prefix aligned to the reference rides")
        tokens = tokens.astype(np.int64, copy=False)
        normal, closed = self.profile(today)
        n = len(tokens)
        known = numeric(tokens)
        live = np.sqrt(np.where(known, tokens * WAIT_STEP, 0))
        age = age_of_reading(tokens)
        seen = np.maximum.accumulate(tokens != UNKNOWN, axis=0)
        columns = np.arange(len(self.names))
        slope = self.sensitivity
        recent, sustained, local = self._departures(tokens, normal)
        park = .65 * recent + .35 * sustained
        offset = rolling(local, 24) / (rolling(known, 24) + 10)
        long_offset = rolling(local, 72) / (rolling(known, 72) + 12)
        rate = self.turnover[tokens.clip(0, OVERFLOW - 1), columns]
        rate *= 1.48 - .3 * np.minimum(age / 8, 1)
        rate = np.maximum(rate, self.rate * .8)
        rate = rate.clip(.02, .6)
        # A fresh jump tends to continue briefly. A jump that has been
        # on the board for several readings is more likely to reverse.
        move = np.vstack([np.zeros_like(live[:1]), np.where(known[1:] & known[:-1],
                          (tokens[1:] - tokens[:-1]) * WAIT_STEP, 0)])
        momentum = .15 * move + .1 * rolling(move, 2) + .04 * rolling(move, 3)
        base = normal[:n] + park * slope[:n] + .58 * offset + np.where(self.water, .85, .36) * long_offset
        surprise = live**2 - base.clip(0)**2
        down_age = np.minimum(age, 18)
        result = {}
        for minutes in leads:
            h, remainder = divmod(minutes * 60, TICK_SECONDS)
            if h <= 0 or remainder:
                raise ValueError("Leads must be positive multiples of five minutes")
            dest = (np.arange(n) + h).clip(max=SLOTS - 1)
            crowd = (.60 * (recent - sustained) * np.exp(-h / 24)
                     + sustained * np.exp(-h / 240))
            ride = (.58 * offset * np.exp(-h / 38)
                    + np.where(self.water, .85, .36) * long_offset * np.exp(-h / 150))
            usual = normal[dest] + slope[dest] * crowd + ride
            # Quicker turnover for high-volume attractions. A stale posting
            # tends to persist longer than one that has just changed.
            persistence = np.exp(-h * (.30 + rate * .45))
            wait = usual.clip(0)**2 + persistence * surprise
            wait += momentum * np.exp(-(h - 3) / 3) * np.minimum(rate / .32, 1)
            wait = np.where(known, wait, usual.clip(0)**2)
            pred = self.posted_wait(tokens, wait, rate, h, exact)
            still_down = self.down[np.minimum(down_age + h, 35), columns]
            remain = (h < 18) & (still_down > .5 * self.down[down_age, columns])
            pred[(tokens == DOWN) & remain] = DOWN
            pred[(closed[dest] > .85) & (~known | (h > 3))] = CLOSED
            pred[tokens == REFURBISHMENT] = REFURBISHMENT
            pred[~seen] = UNKNOWN
            pred[max(0, today.closing - h):] = UNKNOWN
            result[minutes] = pred
        return result
