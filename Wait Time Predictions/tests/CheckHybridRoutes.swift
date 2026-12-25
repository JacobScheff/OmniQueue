import Foundation
import MapKit

// Compile this file alongside the app's ParkWalkRoutes.swift on macOS.
@main
struct CheckHybridRoutes {
    struct Point: Decodable {
        let latitude: Double
        let longitude: Double
    }

    static func main() throws {
        let decoder = JSONDecoder()
        let graph = try decoder.decode(ParkWalkRoutes.self, from: Data(contentsOf:
            URL(fileURLWithPath: CommandLine.arguments[1])))
        let locations = try decoder.decode([String: Point].self, from: Data(contentsOf:
            URL(fileURLWithPath: CommandLine.arguments[2])))
        let ids = Array(CommandLine.arguments.dropFirst(3))
        let snaps = try ids.map { id -> ParkWalkRoutes.Snap in
            guard let point = locations[id],
                  let snap = graph.snap(CLLocationCoordinate2D(latitude: point.latitude, longitude: point.longitude))
            else { throw CocoaError(.fileReadCorruptFile) }
            return snap
        }
        let nodes = Set(snaps.map(\.node))
        let distances = try snaps.map { start -> [Double] in
            let tree = graph.shortestPaths(from: start.node, to: nodes)
            return try snaps.map { end -> Double in
                let distance = tree.meters[end.node]
                guard distance.isFinite else { throw CocoaError(.fileReadCorruptFile) }
                return distance + (start.meters + end.meters) * 1.3
            }
        }
        try FileHandle.standardOutput.write(contentsOf: JSONEncoder().encode(distances))
    }
}
