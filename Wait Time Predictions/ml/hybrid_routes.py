"""Offline Disneyland OD export. Mirror ParkWalkRoutes and PlannerMapRoute in the iOS app."""
import heapq
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from ml.parks import PARKS

ROOT = Path(__file__).resolve().parents[2]
PARK = PARKS["disneyland"]
ASSET = ROOT / "Companion app/OmniQueueCompanion/Resources/Walkways" / (PARK.id + ".json")
OLD_MATRIX = ROOT / "Park/data/walk_matrix.npz"


def catalog():
    # Only offline export needs the sibling project. Never match by display name.
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from Park.companion.server.ride_map import KNOWN_ENTITY_IDS, DISNEYLAND_PARK_ENTITY_ID
    if DISNEYLAND_PARK_ENTITY_ID != PARK.id or set(KNOWN_ENTITY_IDS) != set(range(34)):
        raise ValueError("Unexpected simulator catalog")
    return [KNOWN_ENTITY_IDS[i] for i in range(34)]


def permits(tags):
    return tags.get("foot", tags.get("access", "yes")) in {
        "yes", "designated", "official", "permissive", "customers", "destination"}


def meters(a, b):
    # Local equirectangular approximation of MKMapPoint distances.
    scale = math.cos(math.radians((a[0] + b[0]) / 2))
    return 111195 * math.hypot(a[0] - b[0], (a[1] - b[1]) * scale)


def shortest(start, edges):
    result = {}
    pending = [(0., start)]
    while pending:
        cost, node = heapq.heappop(pending)
        if node in result:
            continue
        result[node] = cost
        for neighbor, distance in edges.get(node, ()):
            if neighbor not in result:
                heapq.heappush(pending, (cost + distance, neighbor))
    return result


def app_matrix(graph, points):
    nodes = {e["id"]: (e["lat"], e["lon"]) for e in graph["elements"]
             if e["type"] == "node" and permits(e.get("tags", {}))}
    edges, reverse = defaultdict(list), defaultdict(list)
    for way in graph["elements"]:
        tags = way.get("tags", {})
        if (way["type"] != "way" or not permits(tags) or tags.get("area") == "yes"
                or tags.get("footway") == "queue"):
            continue
        direction = tags.get("oneway:foot", {"forward": "yes", "backward": "-1"}.get(tags.get("conveying")))
        for a, b in zip(way["nodes"], way["nodes"][1:]):
            if a == b or a not in nodes or b not in nodes:
                continue
            cost = meters(nodes[a], nodes[b])
            if direction != "-1":
                edges[a].append((b, cost))
                reverse[b].append((a, cost))
            if direction not in ("yes", "1", "true"):
                edges[b].append((a, cost))
                reverse[a].append((b, cost))
    entrance = graph["entrance"]
    core = shortest(entrance, edges).keys() & shortest(entrance, reverse).keys()
    walkable = edges.keys() | reverse.keys()

    def snap(point):
        nearest = min(((meters(nodes[n], point), n) for n in walkable), default=(math.inf, None))
        connected = min(((meters(nodes[n], point), n) for n in core), default=(math.inf, None))
        if 0 < nearest[0] and connected[0] < 100 and connected[0] <= nearest[0] + 35:
            return connected
        return nearest if nearest[0] < 150 else (math.inf, None)

    snapped = {i: snap(p) for i, p in points.items()}
    matrix = np.full((34, 34), -1.)
    fallback = []
    for i, (a, start) in snapped.items():
        paths = shortest(start, edges) if start is not None else {}
        for j, (b, end) in snapped.items():
            if points[i] == points[j]:
                matrix[i, j] = 0
            elif end in paths:
                matrix[i, j] = (paths[end] + 1.3 * (a + b)) / 1.4
            else:
                matrix[i, j] = 1.3 * meters(points[i], points[j]) / 1.4
                fallback.append((i, j))
    return matrix, fallback


def export(settings, eligible):
    if settings.PARK_ID != PARK.id:
        raise ValueError("Only Disneyland is supported")
    locations = json.loads(settings.LOCATIONS.read_text(encoding="utf-8"))
    points = {i: (locations[r]["latitude"], locations[r]["longitude"])
              for i, r in enumerate(catalog()) if r in eligible}
    if len(points) != 31:
        raise ValueError("Review changed Disneyland attraction mapping")
    app, fallback = app_matrix(json.loads(ASSET.read_text(encoding="utf-8")), points)
    with np.load(OLD_MATRIX) as cache:
        old = cache["walk_time_sec"][12:, 12:].astype(float)
    if old.shape != app.shape or fallback:
        raise ValueError(f"Review missing app routes before comparing matrices: {fallback}")
    return {"legacy": old, "app": app}
