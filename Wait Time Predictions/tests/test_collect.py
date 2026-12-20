import struct
import unittest
from datetime import datetime
from unittest.mock import patch

from api import collect


class SessionTests(unittest.TestCase):
    def test_collector_uses_corrected_hours_and_excludes_the_closing_instant(self):
        for slug, kind, opening, closing, last_sample, end in [
            ("seaworld-san-diego", "OPERATING", "2026-01-09T10:00-08:00", "2026-01-08T18:00-08:00",
             "2026-01-10T01:55Z", "2026-01-10T02:00Z"),
            ("busch-gardens-tampa-bay", "TICKETED_EVENT", "2026-09-30T19:00-04:00", "2026-09-30T01:00-04:00",
             "2026-10-01T04:55Z", "2026-10-01T05:00Z"),
            ("knotts-berry-farm", "OPERATING", "2025-11-01T19:00-07:00", "2025-11-01T02:00-07:00",
             "2025-11-02T06:55Z", "2025-11-02T07:00Z"),
        ]:
            park = collect.get_park(slug)
            session = {"type": kind, "openingTime": opening, "closingTime": closing}
            month = datetime.fromisoformat(opening).strftime("%Y/%m")

            def schedule(client, endpoint, field, park):
                return [session] if endpoint == f"schedule/{month}" else []

            with self.subTest(park=slug), patch.object(collect, "fetch_park_data", side_effect=schedule):
                for instant, expected in [(last_sample, datetime.fromisoformat(opening)), (end, None)]:
                    now = datetime.fromisoformat(instant)
                    self.assertEqual(collect.active_session_start(None, now, now.astimezone(park.tz).date(), park),
                                     expected)


def attraction(ride_id, status, wait=None):
    return {
        "id": ride_id,
        "name": f"Ride {ride_id}",
        "entityType": "ATTRACTION",
        "status": status,
        "queue": {"STANDBY": {"waitTime": wait}},
    }


class SnapshotFormatTests(unittest.TestCase):
    def test_records_follow_catalog_order_and_preserve_wait_and_status(self):
        _, catalog, rides = collect.pack_snapshot([
            attraction("f", "REFURBISHMENT"),
            attraction("e", "CLOSED"),
            attraction("d", "DOWN", 15),
            attraction("c", "OPERATING"),
            attraction("b", "OPERATING", 300),
            attraction("a", "OPERATING", 0),
            {"entityType": "SHOW"},
        ])

        self.assertEqual(catalog["encoding_version"], 1)
        self.assertEqual([ride["id"] for ride in catalog["attractions"]], list("abcdef"))
        self.assertEqual(len(rides), 18)
        self.assertEqual(list(struct.iter_unpack("<HB", rides)), [
            (0, 1), (300, 1), (65535, 1), (65535, 2), (65535, 3), (65535, 4),
        ])

    def test_catalog_version_depends_on_ride_metadata_and_not_wait_times(self):
        a = attraction("a", "OPERATING", 10)
        b = attraction("b", "CLOSED")
        version, _, _ = collect.pack_snapshot([a, b])

        self.assertEqual(collect.pack_snapshot([b, attraction("a", "DOWN")])[0], version)
        self.assertNotEqual(collect.pack_snapshot([a])[0], version)
        self.assertNotEqual(collect.pack_snapshot([a, {**b, "name": "Renamed"}])[0], version)

    def test_reserved_wait_value_and_duplicate_ids_are_rejected(self):
        with self.assertRaises(ValueError):
            collect.pack_snapshot([attraction("a", "OPERATING", 65535)])
        with self.assertRaises(ValueError):
            collect.pack_snapshot([attraction("a", "OPERATING"), attraction("a", "CLOSED")])
