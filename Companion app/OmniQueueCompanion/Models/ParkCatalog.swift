import CoreLocation
import Foundation

struct ParkCatalog: Decodable, Sendable {
    let numRides: Int
    let dayStartHour: Int
    let dayEndHour: Int
    let parkEntityId: String
    let defaultPreferenceWeights: [Double]
    let hubs: [Hub]
    let rides: [Ride]
    let nameAliases: [String: Int]
    private let nodeCoordinates: [Int: Coordinate]?

    private struct Coordinate: Decodable, Sendable {
        let latitude: Double
        let longitude: Double
    }

    struct Hub: Decodable, Sendable {
        let key: String
        let name: String
        let nodeId: Int
    }

    struct Ride: Decodable, Identifiable, Hashable, Sendable {
        let id: Int
        let name: String
        let hubName: String
        let locationKey: String
        let durationSec: Double
        let nodeId: Int
        let entityId: String?
    }

    static func loadFromBundle() throws -> ParkCatalog {
        guard let url = Bundle.main.url(forResource: "ParkData", withExtension: "json") else {
            throw CatalogError.missingFile
        }
        let data = try Data(contentsOf: url)
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return try decoder.decode(ParkCatalog.self, from: data)
    }

    func ride(id: Int) -> Ride? {
        rides.first { $0.id == id }
    }

    func coordinate(for nodeID: Int) -> CLLocationCoordinate2D? {
        guard let point = nodeCoordinates?[nodeID] else { return nil }
        return CLLocationCoordinate2D(latitude: point.latitude, longitude: point.longitude)
    }

    func location(for key: String) -> LocationRef? {
        if let hub = hubs.first(where: { $0.key == key }) {
            return LocationRef(key: hub.key, name: hub.name, nodeId: hub.nodeId)
        }
        if let ride = rides.first(where: { $0.locationKey == key }) {
            return LocationRef(key: ride.locationKey, name: ride.name, nodeId: ride.nodeId)
        }
        return hubs.first.map {
            LocationRef(key: $0.key, name: $0.name, nodeId: $0.nodeId)
        }
    }

    enum CatalogError: Error { case missingFile }
}

struct LocationRef: Sendable {
    let key: String
    let name: String
    let nodeId: Int
}

enum PriorityLevel: Int, CaseIterable, Identifiable, Codable {
    case skip = 0
    case low = 1
    case medium = 2
    case high = 3

    var id: Int { rawValue }

    var title: String {
        switch self {
        case .skip: return String(localized: "Skip")
        case .low: return String(localized: "Low")
        case .medium: return String(localized: "Medium")
        case .high: return String(localized: "High")
        }
    }

    /// Default 0–100 score when a ride has no fine-tuned number yet.
    var score: Int {
        switch self {
        case .skip: return 0
        case .low: return 25
        case .medium: return 55
        case .high: return 85
        }
    }

    /// Weight on the 0–250 scale used by saved Disneyland defaults.
    var modelWeight: Double {
        Double(score) / 100.0 * 250.0
    }

    static func from(weight: Double) -> PriorityLevel {
        if weight <= 0 { return .skip }
        if weight < 90 { return .low }
        if weight < 175 { return .medium }
        return .high
    }

    static func modelWeight(fromScore score: Double) -> Double {
        min(max(score, 0), 100) / 100.0 * 250.0
    }
}
