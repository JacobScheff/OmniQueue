#!/usr/bin/env python3
"""Export the Disneyland catalog into the iOS app bundle.

Run from the OmniQueue repo root:

    python3 "Companion app/export_park_data.py"
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from Park import config  # noqa: E402
from Park.companion.server.ride_map import (  # noqa: E402
    DISNEYLAND_PARK_ENTITY_ID,
    KNOWN_ENTITY_IDS,
    NAME_ALIASES,
    hub_display_name,
)
from Park.pathways import load_pathways  # noqa: E402

OUT = Path(__file__).resolve().parent / "OmniQueueCompanion" / "Resources" / "ParkData.json"
WEIGHT_SLIDER_MAX = 250.0


def main() -> None:
    prefs = [float(min(max(r["popularity"], 0.0), WEIGHT_SLIDER_MAX)) for r in config.RIDES]

    hubs = []
    for hub_id in sorted(config.HUB_COORDS):
        key = "entrance" if hub_id == config.NODE_ENTRANCE else f"hub:{hub_id}"
        hubs.append(
            {
                "key": key,
                "name": hub_display_name(hub_id),
                "node_id": hub_id,
            }
        )

    rides = []
    for i, ride in enumerate(config.RIDES):
        rides.append(
            {
                "id": i,
                "name": ride["name"],
                "hub_name": hub_display_name(config.RIDE_HUB[i]),
                "location_key": f"ride:{i}",
                "duration_sec": ride["duration_sec"],
                "node_id": config.ride_node_id(i),
                "entity_id": KNOWN_ENTITY_IDS.get(i),
            }
        )

    payload = {
        "num_rides": len(rides),
        "day_start_hour": config.DAY_START_HOUR,
        "day_end_hour": config.DAY_END_HOUR,
        "park_entity_id": DISNEYLAND_PARK_ENTITY_ID,
        "default_preference_weights": prefs,
        "hubs": hubs,
        "rides": rides,
        "name_aliases": NAME_ALIASES,
    }
    if (network := load_pathways()) is not None:
        # The simulator also stores projected display positions. Use the geographic POIs.
        points = {row["node_id"]: row for row in network.hubs.values()}
        points.update({config.ride_node_id(row["ride_id"]): row for row in network.rides})
        payload["node_coordinates"] = {
            node: {"latitude": row["lat"], "longitude": row["lon"]}
            for node, row in points.items() if row["lat"] is not None and row["lon"] is not None
        }
    OUT.write_text(json.dumps(payload), encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
