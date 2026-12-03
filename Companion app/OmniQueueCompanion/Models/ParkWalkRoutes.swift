import MapKit

/// Routes along consecutive OSM nodes, using IDs to join ways at mapped intersections.
struct ParkWalkRoutes: Decodable, Sendable {
    private struct Element: Decodable {
        let id: Int64
        let type: String
        let lat: Double?
        let lon: Double?
        let nodes: [Int64]?
        let tags: [String: String]?
    }

    private struct Edge: Sendable {
        let to: Int
        let meters: Double

        func precedes(_ other: Edge) -> Bool { (meters, to) < (other.meters, other.to) }
    }

    struct Snap: Sendable {
        let node: Int
        let meters: Double
    }

    struct Tree: Sendable {
        let meters: [Double]
        fileprivate let start: Int
        fileprivate let previous: [Int]
    }

    private let coordinates: [CLLocationCoordinate2D]
    private let mapPoints: [MKMapPoint]
    private let adjacency: [[Edge]]
    private let walkableNodes: [Int]
    private let entranceNetwork: Set<Int>
    let entrance: CLLocationCoordinate2D?

    private enum CodingKeys: String, CodingKey { case entrance, elements }

    static func load(parkID: String, bundle: Bundle = .main) -> Self? {
        guard let url = bundle.url(forResource: parkID, withExtension: "json", subdirectory: "Walkways"),
              let data = try? Data(contentsOf: url) else { return nil }
        return try? JSONDecoder().decode(Self.self, from: data)
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let elements = try container.decode([Element].self, forKey: .elements)
        var indices: [Int64: Int] = [:]
        var coordinates: [CLLocationCoordinate2D] = []
        var restrictedNodes: Set<Int> = []
        // Node indices follow OSM IDs for stable snapping and equal-distance path choices.
        for node in elements.filter({ $0.type == "node" }).sorted(by: { $0.id < $1.id }) {
            guard let latitude = node.lat, let longitude = node.lon,
                  indices[node.id] == nil else {
                throw DecodingError.dataCorruptedError(forKey: .elements, in: container,
                                                       debugDescription: "Invalid or duplicate OpenStreetMap node")
            }
            let coordinate = CLLocationCoordinate2D(latitude: latitude, longitude: longitude)
            guard CLLocationCoordinate2DIsValid(coordinate) else {
                throw DecodingError.dataCorruptedError(forKey: .elements, in: container,
                                                       debugDescription: "Invalid OpenStreetMap coordinate")
            }
            if !Self.permitsWalking(node.tags ?? [:]) { restrictedNodes.insert(coordinates.count) }
            indices[node.id] = coordinates.count
            coordinates.append(coordinate)
        }
        let mapPoints = coordinates.map(MKMapPoint.init)
        var adjacency = [[Edge]](repeating: [], count: coordinates.count)
        var walkableNodes: Set<Int> = []
        for way in elements where way.type == "way" {
            let tags = way.tags ?? [:]
            guard Self.permitsWalking(tags), tags["area"] != "yes", tags["footway"] != "queue" else { continue }
            guard let nodes = way.nodes, nodes.count >= 2 else {
                throw DecodingError.dataCorruptedError(forKey: .elements, in: container,
                                                       debugDescription: "OpenStreetMap way is missing its nodes")
            }
            let direction = tags["oneway:foot"]
            let forwarding = direction == nil && tags["conveying"] == "forward"
            let reversing = direction == nil && tags["conveying"] == "backward"
            let forwardOnly = ["yes", "1", "true"].contains(direction ?? "") || forwarding
            let reverseOnly = direction == "-1" || reversing
            for (first, second) in zip(nodes, nodes.dropFirst()) {
                guard let from = indices[first], let to = indices[second] else {
                    throw DecodingError.dataCorruptedError(forKey: .elements, in: container,
                                                           debugDescription: "OpenStreetMap way references a missing node")
                }
                guard from != to, !restrictedNodes.contains(from), !restrictedNodes.contains(to) else { continue }
                let meters = mapPoints[from].distance(to: mapPoints[to])
                if !reverseOnly {
                    adjacency[from].append(Edge(to: to, meters: meters))
                }
                if !forwardOnly {
                    adjacency[to].append(Edge(to: from, meters: meters))
                }
                walkableNodes.insert(from)
                walkableNodes.insert(to)
            }
        }
        self.coordinates = coordinates
        self.mapPoints = mapPoints
        self.adjacency = adjacency
        self.walkableNodes = walkableNodes.sorted()
        let entranceID = try container.decodeIfPresent(Int64.self, forKey: .entrance)
        if let start = entranceID.flatMap({ indices[$0] }), walkableNodes.contains(start) {
            entrance = coordinates[start]
            var incoming = [[Int]](repeating: [], count: coordinates.count)
            for (from, edges) in adjacency.enumerated() {
                for edge in edges { incoming[edge.to].append(from) }
            }
            let forward = Self.connectedNodes(from: start, neighbors: adjacency.map { $0.map(\.to) })
            entranceNetwork = forward.intersection(Self.connectedNodes(from: start, neighbors: incoming))
        } else {
            entrance = nil
            entranceNetwork = []
        }
    }

    private static func permitsWalking(_ tags: [String: String]) -> Bool {
        guard let access = tags["foot"] ?? tags["access"] else { return true }
        return ["yes", "designated", "official", "permissive", "customers", "destination"].contains(access)
    }

    func snap(_ coordinate: CLLocationCoordinate2D) -> Snap? {
        let point = MKMapPoint(coordinate)
        var nearest: Snap?
        var connected: Snap?
        for node in walkableNodes {
            let meters = point.distance(to: mapPoints[node])
            if meters < (nearest?.meters ?? 150) {
                nearest = Snap(node: node, meters: meters)
            }
            if meters < (connected?.meters ?? 100), entranceNetwork.contains(node) {
                connected = Snap(node: node, meters: meters)
            }
        }
        // A nearby node on the main network is preferable to an isolated
        // queue or spur when the feed puts an attraction inside its building.
        if let nearest, nearest.meters > 0, let connected, connected.meters <= nearest.meters + 35 {
            return connected
        }
        return nearest
    }

    private static func connectedNodes(from start: Int, neighbors: [[Int]]) -> Set<Int> {
        var reached: Set<Int> = [start]
        var pending = [start]
        while let node = pending.popLast() {
            for next in neighbors[node] where reached.insert(next).inserted {
                pending.append(next)
            }
        }
        return reached
    }

    func shortestPaths(from start: Int, to destinations: Set<Int>) -> Tree {
        var pending = destinations
        var meters = [Double](repeating: .infinity, count: coordinates.count)
        var previous = [Int](repeating: -1, count: coordinates.count)
        var queue = Queue()
        meters[start] = 0
        queue.push(Edge(to: start, meters: 0))
        while let current = queue.pop() {
            guard current.meters == meters[current.to] else { continue }
            pending.remove(current.to)
            if pending.isEmpty { break }
            for edge in adjacency[current.to] {
                let distance = current.meters + edge.meters
                if distance < meters[edge.to] {
                    meters[edge.to] = distance
                    previous[edge.to] = current.to
                    queue.push(Edge(to: edge.to, meters: distance))
                }
            }
        }
        return Tree(meters: meters, start: start, previous: previous)
    }

    func path(in tree: Tree, to end: Int) -> [CLLocationCoordinate2D] {
        guard tree.meters[end].isFinite else { return [] }
        var path = [coordinates[end]]
        var node = end
        while node != tree.start {
            node = tree.previous[node]
            path.append(coordinates[node])
        }
        return path.reversed()
    }

    private struct Queue {
        private var entries: [Edge] = []

        mutating func push(_ entry: Edge) {
            entries.append(entry)
            var index = entries.count - 1
            while index > 0 {
                let parent = (index - 1) / 2
                guard entries[index].precedes(entries[parent]) else { break }
                entries.swapAt(index, parent)
                index = parent
            }
        }

        mutating func pop() -> Edge? {
            guard let first = entries.first else { return nil }
            let last = entries.removeLast()
            if entries.isEmpty { return first }
            entries[0] = last
            var index = 0
            while index * 2 + 1 < entries.count {
                let left = index * 2 + 1
                let right = left + 1
                let child = right < entries.count && entries[right].precedes(entries[left]) ? right : left
                guard entries[child].precedes(entries[index]) else { break }
                entries.swapAt(index, child)
                index = child
            }
            return first
        }
    }
}
