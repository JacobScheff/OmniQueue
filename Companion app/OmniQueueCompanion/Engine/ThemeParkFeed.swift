import Foundation

struct ThemeParkFeed: Sendable {
    struct Attraction: Decodable, Sendable {
        struct Queue: Decodable, Sendable {
            struct Standby: Decodable, Sendable {
                let waitTime: Int?
            }

            let standby: Standby?

            private enum CodingKeys: String, CodingKey {
                case standby = "STANDBY"
            }
        }

        let id: String
        let name: String
        let entityType: String
        let status: String?
        let queue: Queue?

        var rideStatus: String { status?.uppercased() ?? "UNKNOWN" }
        var waitMinutes: Int? { rideStatus == "OPERATING" ? queue?.standby?.waitTime : nil }
    }

    private struct Live: Decodable {
        let liveData: [Attraction]
    }

    private struct Children: Decodable {
        struct Entity: Decodable {
            let id: String
            let location: ForecastRide.Coordinate?
        }

        let children: [Entity]
    }

    private let baseURL = "https://api.themeparks.wiki/v1"

    func live(park: String) async throws -> [Attraction] {
        let payload: Live = try await get(park: park, endpoint: "live")
        return payload.liveData.filter { $0.entityType == "ATTRACTION" }
    }

    func coordinates(park: String) async throws -> [String: ForecastRide.Coordinate] {
        let payload: Children = try await get(park: park, endpoint: "children")
        return Dictionary(payload.children.compactMap { item in
            item.location.map { (item.id, $0) }
        }, uniquingKeysWith: { first, _ in first })
    }

    private func get<Value: Decodable>(park: String, endpoint: String) async throws -> Value {
        guard let base = URL(string: baseURL) else { throw URLError(.badURL) }
        let url = base.appendingPathComponent("entity").appendingPathComponent(park).appendingPathComponent(endpoint)
        var request = URLRequest(url: url, timeoutInterval: 12)
        request.setValue("OmniQueueCompanion/1.0 (iOS)", forHTTPHeaderField: "User-Agent")
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        let (data, response) = try await URLSession.shared.data(for: request)
        guard let http = response as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
            throw URLError(.badServerResponse)
        }
        return try JSONDecoder().decode(Value.self, from: data)
    }
}
