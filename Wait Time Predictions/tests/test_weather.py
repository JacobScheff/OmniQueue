import unittest

from ml.data import TICK_SECONDS, UNKNOWN
from ml.train import Days, collate_days
from ml.weather import DayWeather, HOUR, MISSING_WEATHER, WEATHER_SCHEMA


class WeatherJoinTests(unittest.TestCase):
    def test_training_batch_pairs_each_day_with_its_weather(self):
        rides = [{"id": "ride"}]
        starts = (12 * HOUR, 36 * HOUR)
        days, weather = [], []
        for start, temperature in zip(starts, (20., 30.), strict=True):
            ticks = [start + tick * TICK_SECONDS for tick in range(4)]
            days.append({"rides": rides, "timestamps": ticks, "tokens": [[1]] * len(ticks),
                         "interpolated_ticks": {str(ticks[1]): (ticks[0], ticks[2])}})
            weather.append(DayWeather({"schema": WEATHER_SCHEMA,
                                       "observations": [(start, start, (temperature, None, None))]}))
        dataset = Days(days, rides, weather_days=weather, forecast_weather=True)
        inputs, features, targets, contexts = collate_days(list(dataset))
        self.assertEqual(features[:, 0, 6].tolist(), [0., .5])
        self.assertEqual(inputs[:, 1, 0].tolist(), [UNKNOWN, UNKNOWN])
        self.assertEqual(targets[:, 0, 0].tolist(), [UNKNOWN, UNKNOWN])
        for index, (snapshot, ticks) in enumerate(contexts):
            self.assertIs(snapshot, weather[index])
            self.assertEqual(ticks[0], starts[index])

    def test_observations_wait_for_publication_and_expire(self):
        valid = 12 * HOUR
        weather = DayWeather({
            "schema": WEATHER_SCHEMA,
            "observations": [
                (valid, valid + 1800, (30., 0., None)),
                (valid + HOUR, valid + HOUR + 1800, (None, 2., 15.)),
            ],
        })
        rows = weather.observed([valid, valid + 1800, valid + HOUR + 1800, valid + 2 * HOUR + 300])
        self.assertEqual(rows, [
            MISSING_WEATHER,
            (.5, 0., 0., 1., 1., 0.),
            (.5, .2, 1., 1., 1., 1.),
            (0., .2, 1., 0., 1., 1.),
        ])

    def test_future_uses_one_run_available_at_origin(self):
        target = 24 * HOUR
        available = 22 * HOUR
        weather = DayWeather({
            "schema": WEATHER_SCHEMA,
            "runs": [
                {"initialized_at": 8 * HOUR, "available_at": 15 * HOUR,
                 "times": [target, target + HOUR], "values": [[20., 10., 15.], [30., 0., None]]},
                {"initialized_at": 15 * HOUR, "available_at": available,
                 "times": [target, target + HOUR], "values": [[30., 0., None], [40., 20., 30.]]},
            ],
        })
        self.assertEqual(weather.future(14 * HOUR, [target]), [MISSING_WEATHER])
        self.assertEqual(weather.future(available - 1, [target, target + 300]), [
            (0., 1., 1., 1., 1., 1.),
            (0., 0., 0., 1., 1., 0.),
        ])
        self.assertEqual(weather.future(available, [target, target + 300]), [
            (.5, 0., 0., 1., 1., 0.),
            (.5, 2., 2., 1., 1., 1.),
        ])
