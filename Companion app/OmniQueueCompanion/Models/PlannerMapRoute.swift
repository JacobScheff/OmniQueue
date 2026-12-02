import MapKit

struct ParkWalkRoutes: Decodable {
    private let vertices: [[Double]]
    private let stops: [Int: Int]
    private let legs: [String: [Int]]

    static func load(parkID: String) -> Self? {
        guard let url = Bundle.main.url(forResource: "WalkRoutes-\(parkID)", withExtension: "json"),
              let data = try? Data(contentsOf: url) else { return nil }
        return try? JSONDecoder().decode(Self.self, from: data)
    }

    func coordinate(for node: Int) -> CLLocationCoordinate2D? {
        stops[node].flatMap(coordinate(at:))
    }

    func path(from start: Int, to end: Int) -> [CLLocationCoordinate2D] {
        let key = "\(min(start, end)):\(max(start, end))"
        guard let indices = legs[key] else { return [] }
        let points = indices.compactMap(coordinate(at:))
        return start <= end ? points : points.reversed()
    }

    private func coordinate(at index: Int) -> CLLocationCoordinate2D? {
        guard vertices.indices.contains(index), vertices[index].count == 2 else { return nil }
        return CLLocationCoordinate2D(latitude: vertices[index][0], longitude: vertices[index][1])
    }
}

struct PlannerMapRoute {
    struct Pin: Identifiable {
        let id: Int
        let coordinate: CLLocationCoordinate2D
        var stops: [RouteStop]

        var numbers: String { stops.map { String($0.slot + 1) }.joined(separator: ", ") }
    }

    struct Leg: Identifiable {
        let id: Int
        let coordinates: [CLLocationCoordinate2D]
    }

    let origin: CLLocationCoordinate2D
    let pins: [Pin]
    let legs: [Leg]
    let routeNodes: [Int]

    init?(geometry: ParkWalkRoutes, catalog: ParkCatalog, start: LocationRef?, route: [RouteStop]) {
        guard let start, let origin = geometry.coordinate(for: start.nodeId) else { return nil }
        self.origin = origin
        var pins: [Pin] = []
        var legs: [Leg] = []
        var nodes = [start.nodeId]
        var from = start.nodeId
        for stop in route {
            // Exit uses the park entrance. Idle has no geographic destination.
            let node = stop.actionId == catalog.numRides
                ? catalog.location(for: "entrance")?.nodeId
                : catalog.ride(id: stop.actionId)?.nodeId
            guard let node, let coordinate = geometry.coordinate(for: node) else { continue }
            if let index = pins.firstIndex(where: { $0.id == node }) {
                pins[index].stops.append(stop)
            } else {
                pins.append(Pin(id: node, coordinate: coordinate, stops: [stop]))
            }
            let path = geometry.path(from: from, to: node)
            if path.count > 1 {
                legs.append(Leg(id: stop.slot, coordinates: path))
            }
            nodes.append(node)
            from = node
        }
        self.pins = pins
        self.legs = legs
        routeNodes = nodes
    }

    var bounds: MKMapRect {
        let points = [origin] + pins.map(\.coordinate) + legs.flatMap(\.coordinates)
        let rect = points.reduce(MKMapRect.null) { bounds, coordinate in
            let point = MKMapPoint(coordinate)
            return bounds.union(MKMapRect(origin: point, size: MKMapSize(width: 0, height: 0)))
        }
        let padding = max(max(rect.width, rect.height) * 0.22, MKMapPointsPerMeterAtLatitude(origin.latitude) * 90)
        return rect.insetBy(dx: -padding, dy: -padding)
    }
}

struct RouteDistanceTrace {
    struct Segment {
        let start: CLLocationCoordinate2D
        let end: CLLocationCoordinate2D
        let startDistance: CLLocationDistance
        let endDistance: CLLocationDistance
    }

    let segments: [Segment]
    let length: CLLocationDistance

    init(paths: [[CLLocationCoordinate2D]]) {
        var segments: [Segment] = []
        var distance: CLLocationDistance = 0
        for path in paths {
            for (start, end) in zip(path, path.dropFirst()) {
                let step = MKMapPoint(start).distance(to: MKMapPoint(end))
                guard step > 0 else { continue }
                let next = distance + step
                segments.append(Segment(start: start, end: end, startDistance: distance, endDistance: next))
                distance = next
            }
        }
        self.segments = segments
        length = distance
    }
}
