#!/usr/bin/env python3
"""Bundle OpenStreetMap walking ways and their original nodes for Forecasts."""

import argparse
import json
import sys
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

APP = Path(__file__).resolve().parent
sys.path.insert(0, str(APP.parent / "Wait Time Predictions"))
from ml.parks import PARKS  # noqa: E402

OUT = APP / "OmniQueueCompanion" / "Resources" / "Walkways"
OVERPASS = "https://overpass.openstreetmap.fr/api/interpreter"
# South, west, north, east. Keep complete ways that intersect the extract.
BOUNDS = {
    "disneyland": (33.8086, -117.9251, 33.8176, -117.9138),
    "california-adventure": (33.8018, -117.9252, 33.8105, -117.9147),
    "magic-kingdom": (28.4130, -81.5880, 28.4235, -81.5745),
    "animal-kingdom": (28.3525, -81.5993, 28.3655, -81.5825),
    "hollywood-studios": (28.3505, -81.5670, 28.3630, -81.5535),
    "epcot": (28.3640, -81.5570, 28.3820, -81.5405),
    "universal-studios-hollywood": (34.1315, -118.3625, 34.1437, -118.3430),
    "universal-studios-florida": (28.4738, -81.4755, 28.4830, -81.4610),
    "islands-of-adventure": (28.4665, -81.4752, 28.4763, -81.4620),
    "epic-universe": (28.4337, -81.4580, 28.4510, -81.4385),
    "knotts-berry-farm": (33.8395, -118.0060, 33.8510, -117.9940),
    "seaworld-san-diego": (32.7570, -117.2390, 32.7710, -117.2170),
    "seaworld-orlando": (28.3990, -81.4730, 28.4200, -81.4490),
    "six-flags-magic-mountain": (34.4170, -118.6070, 34.4320, -118.5870),
    "six-flags-discovery-kingdom": (38.1290, -122.2440, 38.1480, -122.2240),
    "busch-gardens-tampa-bay": (28.0260, -82.4310, 28.0480, -82.4110),
    "cedar-point": (41.4710, -82.6990, 41.4930, -82.6760),
    "dollywood": (35.7840, -83.5430, 35.8040, -83.5190),
    "hersheypark": (40.2810, -76.6740, 40.2970, -76.6480),
}
# OSM nodes on guest walkways at the main entrances.
ENTRANCES = {
    "disneyland": 13522778885,
    "california-adventure": 3441896054,
    "magic-kingdom": 9984457121,
    "animal-kingdom": 8632352854,
    "hollywood-studios": 11233473602,
    "epcot": 1347576097,
    "universal-studios-hollywood": 7624759866,
    "universal-studios-florida": 2933208608,
    "islands-of-adventure": 2685159072,
    "epic-universe": 12700754981,
    "knotts-berry-farm": 1267974520,
    "seaworld-san-diego": 2928897508,
    "seaworld-orlando": 5310945195,
    "six-flags-magic-mountain": 6496123859,
    "six-flags-discovery-kingdom": 9827619693,
    "busch-gardens-tampa-bay": 2912259184,
    "cedar-point": 8824492330,
    "dollywood": 5397742188,
    "hersheypark": 10293894896,
}
WALKING_HIGHWAYS = {"pedestrian", "footway", "path", "steps", "corridor", "living_street"}
WALKING_ACCESS = {"yes", "designated", "permissive", "official", "customers"}


def walking_way(tags):
    return "highway" in tags and (
        tags["highway"] in WALKING_HIGHWAYS or tags.get("foot") in WALKING_ACCESS
    )


def download(slug, endpoint):
    bbox = ",".join(map(str, BOUNDS[slug]))
    highway = "|".join(sorted(WALKING_HIGHWAYS))
    foot = "|".join(sorted(WALKING_ACCESS))
    query = (
        f'[out:json][timeout:60];(way["highway"~"^({highway})$"]({bbox});'
        f'way["highway"]["foot"~"^({foot})$"]({bbox}););(._;>;);out body;'
    )
    url = endpoint + "?" + urlencode({"data": query})
    request = Request(url, headers={"User-Agent": "OmniQueue-iOS-walkway-export/1.0"})
    with urlopen(request, timeout=90) as response:
        return json.load(response)


def export(slug, source):
    if source.get("remark"):
        raise ValueError(source["remark"])
    ways = sorted(
        (row for row in source["elements"] if row["type"] == "way" and walking_way(row["tags"])),
        key=lambda row: row["id"],
    )
    ids = {node for way in ways for node in way["nodes"]}
    nodes = sorted(
        (row for row in source["elements"] if row["type"] == "node" and row["id"] in ids),
        key=lambda row: row["id"],
    )
    if not ways or ids != {node["id"] for node in nodes}:
        raise ValueError(f"{slug} has no walking ways or is missing way vertices")
    entrance = ENTRANCES[slug]
    if entrance not in ids:
        raise ValueError(f"{slug} is missing the mapped entrance node {entrance}")

    metadata = {
        "source": "OpenStreetMap",
        "timestamp": source["osm3s"]["timestamp_osm_base"],
        "bounds": BOUNDS[slug],
        "entrance": entrance,
    }
    # One record per line keeps snapshots readable and shows individual OSM changes in diffs.
    OUT.mkdir(parents=True, exist_ok=True)
    destination = OUT / f"{PARKS[slug].id}.json"
    temporary = destination.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        stream.write(json.dumps(metadata, ensure_ascii=False)[:-1] + ',\n"elements": [\n')
        for index, element in enumerate(nodes + ways):
            if index:
                stream.write(",\n")
            stream.write(json.dumps(element, ensure_ascii=False, separators=(",", ":"), sort_keys=True))
        stream.write("\n]}\n")
    temporary.replace(destination)
    print(f"{slug}: {len(ways)} OSM ways, {len(nodes)} nodes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parks", nargs="*", metavar="PARK", help="Park slug(s); defaults to every park")
    parser.add_argument("--endpoint", default=OVERPASS)
    parser.add_argument("--source-dir", type=Path, help="Use existing Overpass JSON extracts named <park>.json")
    args = parser.parse_args()
    for slug in args.parks or PARKS:
        if slug not in PARKS:
            parser.error(f"Unknown park: {slug}")
        if args.source_dir:
            source = json.loads((args.source_dir / f"{slug}.json").read_text(encoding="utf-8"))
        else:
            source = download(slug, args.endpoint)
        export(slug, source)


if __name__ == "__main__":
    main()
