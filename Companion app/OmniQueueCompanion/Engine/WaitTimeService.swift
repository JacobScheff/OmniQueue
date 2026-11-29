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

    var baseURL = "https://api.themeparks.wiki/v1"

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

actor WaitTimeService {
    private let catalog: ParkCatalog
    private var cached: WaitBoard?
    private var cachedAt: Date = .distantPast
    private let ttl: TimeInterval = 45

    init(catalog: ParkCatalog) {
        self.catalog = catalog
    }

    func board(force: Bool = false) async -> WaitBoard {
        if !force, let cached, Date().timeIntervalSince(cachedAt) < ttl, cached.error == nil {
            return cached
        }
        do {
            let fresh = try await fetch()
            cached = fresh
            cachedAt = Date()
            return fresh
        } catch {
            if let cached {
                var stale = cached
                stale.error = "stale cache; refresh failed: \(error.localizedDescription)"
                return stale
            }
            let empty = emptyBoard(error: error.localizedDescription)
            cached = empty
            cachedAt = Date()
            return empty
        }
    }

    private func emptyBoard(error: String?) -> WaitBoard {
        WaitBoard(
            rides: catalog.rides.map {
                RideWait(rideId: $0.id, name: $0.name, waitMin: nil, status: "UNKNOWN", open: false, entityId: $0.entityId)
            },
            fetchedAt: Date(),
            error: error
        )
    }

    private func fetch() async throws -> WaitBoard {
        let liveRows = try await ThemeParkFeed(baseURL: catalog.waitApiBase).live(park: catalog.parkEntityId)

        let byEntity = Dictionary(uniqueKeysWithValues: catalog.rides.compactMap { ride in
            ride.entityId.map { ($0, ride.id) }
        })
        let nameIndex = buildNameIndex()

        var byId: [Int: RideWait] = [:]
        for row in liveRows {
            guard let rideId = resolve(entityId: row.id, name: row.name, byEntity: byEntity, nameIndex: nameIndex) else {
                continue
            }
            byId[rideId] = RideWait(
                rideId: rideId,
                name: catalog.rides[rideId].name,
                waitMin: row.waitMinutes.map(Double.init),
                status: row.rideStatus,
                open: row.rideStatus == "OPERATING",
                entityId: row.id
            )
        }
        guard byId.values.contains(where: { $0.status != "UNKNOWN" }) else { throw URLError(.cannotParseResponse) }

        let rides = catalog.rides.map { ride -> RideWait in
            if let live = byId[ride.id] { return live }
            return RideWait(rideId: ride.id, name: ride.name, waitMin: nil, status: "UNKNOWN", open: false, entityId: ride.entityId)
        }
        return WaitBoard(rides: rides, fetchedAt: Date(), error: nil)
    }

    private func buildNameIndex() -> [String: Int] {
        var index: [String: Int] = [:]
        for ride in catalog.rides {
            index[normalize(ride.name)] = ride.id
        }
        for (alias, idx) in catalog.nameAliases {
            index[normalize(alias)] = idx
        }
        return index
    }

    private func resolve(entityId: String?, name: String, byEntity: [String: Int], nameIndex: [String: Int]) -> Int? {
        if let entityId, let id = byEntity[entityId] { return id }
        let key = normalize(name)
        if let id = nameIndex[key] { return id }
        for (cand, idx) in nameIndex where cand.contains(key) || key.contains(cand) {
            return idx
        }
        return nil
    }

    private func normalize(_ name: String) -> String {
        var text = name.folding(options: .diacriticInsensitive, locale: .current).lowercased()
        text = text.replacingOccurrences(of: "&", with: " and ")
        text = text.replacingOccurrences(of: "™", with: "")
        text = text.replacingOccurrences(of: "®", with: "")
        let allowed = CharacterSet.alphanumerics.union(.whitespaces)
        text = text.unicodeScalars.map { allowed.contains($0) ? Character($0) : " " }.map(String.init).joined()
        while text.contains("  ") { text = text.replacingOccurrences(of: "  ", with: " ") }
        return text.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
