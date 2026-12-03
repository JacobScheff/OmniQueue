import Foundation

struct ForecastPark: Decodable, Identifiable, Equatable, Sendable {
    let slug: String
    let entityID: String
    let name: String
    let timezone: String
    let latitude: Double
    let longitude: Double

    private enum CodingKeys: String, CodingKey {
        case slug, name, timezone, latitude, longitude
        case entityID = "id"
    }

    var id: String { slug }
    var timeZone: TimeZone { TimeZone(identifier: timezone) ?? .gmt }

    func clock(_ timestamp: Int) -> String {
        Date(timeIntervalSince1970: TimeInterval(timestamp))
            .formatted(Date.FormatStyle(date: .omitted, time: .shortened, timeZone: timeZone))
    }
}

struct ForecastRide: Decodable, Equatable, Identifiable, Sendable {
    struct Coordinate: Decodable, Equatable, Sendable {
        let latitude: Double
        let longitude: Double
    }

    let id: String
    let name: String
    let coordinate: Coordinate?
}

enum ForecastWait: Decodable, Equatable, Sendable {
    case minutes(Int)
    case overflow

    init(from decoder: Decoder) throws {
        let value = try decoder.singleValueContainer()
        if let minutes = try? value.decode(Int.self) {
            self = .minutes(minutes)
        } else if try value.decode(String.self) == "300+" {
            self = .overflow
        } else {
            throw DecodingError.dataCorruptedError(in: value, debugDescription: "Unrecognized wait time")
        }
    }

    var numericMinutes: Int? {
        if case .minutes(let minutes) = self { return minutes }
        return nil
    }

    var chartMinutes: Int { numericMinutes ?? 300 }
}

struct ForecastReading: Decodable, Equatable, Identifiable, Sendable {
    let id: String
    let name: String
    let status: String
    let wait: ForecastWait?
    let p10: ForecastWait?
    let p90: ForecastWait?
    let operatingProbability: Double?

    var label: String {
        switch wait {
        case .some(.minutes(let minutes)): return "\(minutes) min"
        case .some(.overflow): return "300+ min"
        case .none:
            switch status {
            case "DOWN": return "Down"
            case "CLOSED": return "Closed"
            case "REFURBISHMENT": return "Refurbishment"
            default: return "No wait reported"
            }
        }
    }

    var isComparable: Bool {
        wait != nil || ["DOWN", "CLOSED", "REFURBISHMENT"].contains(status)
    }

}

struct ForecastFrame: Decodable, Equatable, Sendable {
    let timestamp: Int
    let source: String?
    let rides: [ForecastReading]

    func reading(_ id: String) -> ForecastReading? {
        rides.first { $0.id == id }
    }
}

struct ForecastDay: Decodable, Sendable {
    let date: String
    let state: String
    let timeline: [Int]
    let scheduled: [Int]
    let snapshots: [ForecastFrame]
    let latestObservation: Int?
    let defaultStart: Int?
    let modelAvailable: Bool
    let rides: [ForecastRide]

    var operatingHours: [Range<Int>] {
        guard var opening = scheduled.first else { return [] }
        // The forecast service supplies five-minute slot starts, including after midnight.
        let interval = 5 * 60
        var closing = opening + interval
        var hours: [Range<Int>] = []
        for tick in scheduled.dropFirst() {
            if tick > closing {
                hours.append(opening..<closing)
                opening = tick
            }
            closing = tick + interval
        }
        hours.append(opening..<closing)
        return hours
    }
}

struct ForecastLiveWaits: Sendable {
    let rides: [ForecastRide]
    let readings: [String: ForecastReading]
    let fetchedAt: Date
}

struct WaitForecast: Decodable, Equatable, Sendable {
    let date: String
    let kind: String
    let start: Int
    let modelName: String
    let snapshots: [ForecastFrame]
}

actor ForecastClient {
    enum ClientError: LocalizedError {
        case unconfigured
        case requestFailed(String, Int)

        var errorDescription: String? {
            switch self {
            case .unconfigured: return "Forecasts are unavailable in this build."
            case .requestFailed(let message, _): return message
            }
        }
    }

    private struct Parks: Decodable {
        let parks: [ForecastPark]
    }

    private struct ServerError: Decodable {
        let error: String
    }

    private let baseURL: URL?
    private let session: URLSession
    private let decoder: JSONDecoder

    init() {
        let value = Bundle.main.object(forInfoDictionaryKey: "OmniQueueForecastURL") as? String
        let url = value.flatMap(URL.init(string:))
        baseURL = url?.scheme == "https" && url?.host != nil ? url : nil
        let configuration = URLSessionConfiguration.ephemeral
        configuration.urlCache = nil
        configuration.requestCachePolicy = .reloadIgnoringLocalCacheData
        configuration.timeoutIntervalForRequest = 100
        configuration.timeoutIntervalForResource = 120
        session = URLSession(configuration: configuration)
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        self.decoder = decoder
    }

    func parks() async throws -> [ForecastPark] {
        let result: Parks = try await get(["v1", "parks"])
        return result.parks
    }

    func day(park: String, etag: String?) async throws -> (ForecastDay, String?)? {
        let (data, response) = try await request(["v1", "parks", park, "day"], etag: etag)
        guard response.statusCode != 304 else { return nil }
        return (try decoder.decode(ForecastDay.self, from: data), response.value(forHTTPHeaderField: "ETag"))
    }

    func liveWaits(park: ForecastPark) async throws -> ForecastLiveWaits {
        let feed = ThemeParkFeed()
        async let locations = try? feed.coordinates(park: park.entityID)
        let attractions = try await feed.live(park: park.entityID)
        guard !attractions.isEmpty else {
            throw ClientError.requestFailed("The live feed has no attraction data for this park.", 0)
        }
        let fetchedAt = Date()
        let coordinates = await locations ?? [:]
        let rides = attractions.map { item in
            let point = coordinates[item.id].flatMap { point -> ForecastRide.Coordinate? in
                abs(point.latitude - park.latitude) < 0.06 && abs(point.longitude - park.longitude) < 0.06 ? point : nil
            }
            return ForecastRide(id: item.id, name: item.name, coordinate: point)
        }
        let readings = attractions.map { item in
            let wait = item.waitMinutes.map { $0 > 300 ? ForecastWait.overflow : .minutes($0) }
            return (item.id, ForecastReading(id: item.id, name: item.name, status: item.rideStatus,
                                             wait: wait, p10: nil, p90: nil, operatingProbability: nil))
        }
        return ForecastLiveWaits(rides: rides, readings: Dictionary(readings, uniquingKeysWith: { first, _ in first }),
                                 fetchedAt: fetchedAt)
    }

    func forecast(park: String, date: String) async throws -> WaitForecast {
        let path = ["v1", "parks", park, "forecast"]
        let query = [("date", date as String?)]
        for delay in [1, 2, 3] {
            do {
                return try await get(path, query: query)
            } catch ClientError.requestFailed(_, 503) {
                try await Task.sleep(for: .seconds(delay))
            }
        }
        return try await get(path, query: query)
    }

    private func get<Value: Decodable>(_ path: [String], query: [(String, String?)] = []) async throws -> Value {
        let (data, _) = try await request(path, query: query)
        return try decoder.decode(Value.self, from: data)
    }

    private func request(_ path: [String], query: [(String, String?)] = [],
                         etag: String? = nil) async throws -> (Data, HTTPURLResponse) {
        guard let baseURL else { throw ClientError.unconfigured }
        let endpoint = path.reduce(baseURL) { $0.appendingPathComponent($1) }
        guard var components = URLComponents(url: endpoint, resolvingAgainstBaseURL: false) else {
            throw ClientError.unconfigured
        }
        let queryItems = query.compactMap { name, value in
            value.map { URLQueryItem(name: name, value: $0) }
        }
        if !queryItems.isEmpty { components.queryItems = queryItems }
        guard let url = components.url else { throw ClientError.unconfigured }
        var request = URLRequest(url: url)
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        request.setValue(etag, forHTTPHeaderField: "If-None-Match")
        let (data, response) = try await session.data(for: request)
        guard let http = response as? HTTPURLResponse else {
            throw ClientError.requestFailed("Forecasts are temporarily unavailable.", 0)
        }
        guard (200..<300).contains(http.statusCode) || (http.statusCode == 304 && etag != nil) else {
            let message = (try? decoder.decode(ServerError.self, from: data))?.error
            throw ClientError.requestFailed(message ?? "Forecasts are temporarily unavailable.", http.statusCode)
        }
        return (data, http)
    }
}
