import Foundation
import Observation

enum WaitSource {
    case live, recorded, interpolated, forecast

    var label: String {
        switch self {
        case .live: String(localized: "Live")
        case .recorded: String(localized: "Recorded")
        case .interpolated: String(localized: "Interpolated")
        case .forecast: String(localized: "Forecast")
        }
    }

    var isForecast: Bool { self == .forecast }
}

struct WaitSnapshot {
    let source: WaitSource
    let readings: [String: ForecastReading]

    init(source: WaitSource, readings: [String: ForecastReading]) {
        self.source = source
        self.readings = readings
    }

    init(frame: ForecastFrame, source: WaitSource) {
        self.init(source: source, readings: Dictionary(frame.rides.map { ($0.id, $0) }, uniquingKeysWith: { first, _ in first }))
    }

    var averageMinutes: Int? {
        let waits = readings.values.compactMap { $0.wait?.chartMinutes }
        guard !waits.isEmpty else { return nil }
        return Int((Double(waits.reduce(0, +)) / Double(waits.count)).rounded())
    }
}

struct ForecastMapData {
    var live: ForecastLiveWaits?
    private(set) var day: ForecastDay?
    var etag: String?
    private(set) var forecast: WaitForecast?
    private(set) var forecastRevision = UUID()
    var loadedAt: Date?
    var liveFailed = false
    var dayFailed = false
    var forecastFailed = false

    private var observations: [Int: WaitSnapshot] = [:]
    private var predictions: [Int: WaitSnapshot] = [:]
    private(set) var rides: [ForecastRide] = []

    mutating func updateLive(_ waits: ForecastLiveWaits) {
        live = waits
        updateRides()
    }

    mutating func updateDay(_ value: ForecastDay, etag: String?) {
        if day?.date != value.date || day?.defaultStart != value.defaultStart { updateForecast(nil) }
        day = value
        self.etag = etag
        observations = Dictionary(value.snapshots.map { frame in
            (frame.timestamp, WaitSnapshot(frame: frame, source: frame.source == "interpolated" ? .interpolated : .recorded))
        }, uniquingKeysWith: { first, _ in first })
        updateRides()
    }

    mutating func updateForecast(_ value: WaitForecast?) {
        guard forecast != value else { return }
        forecast = value
        forecastRevision = UUID()
        predictions = Dictionary((value?.snapshots ?? []).map { ($0.timestamp, WaitSnapshot(frame: $0, source: .forecast)) },
                                 uniquingKeysWith: { first, _ in first })
    }

    func snapshot(at timestamp: Int?, now: Int, preferForecast: Bool = false) -> WaitSnapshot? {
        guard let timestamp else {
            if let live { return WaitSnapshot(source: .live, readings: live.readings) }
            return day?.latestObservation.flatMap { observations[$0] }
        }
        if preferForecast, let prediction = predictions[timestamp] { return prediction }
        return timestamp <= now ? observations[timestamp] : predictions[timestamp]
    }

    func rideReading(_ rideID: String, at timestamp: Int?, now: Int,
                     preferForecast: Bool = false) -> (reading: ForecastReading, source: WaitSource)? {
        if let snapshot = snapshot(at: timestamp, now: now, preferForecast: preferForecast),
           let reading = snapshot.readings[rideID], reading.isComparable {
            return (reading, snapshot.source)
        }
        if timestamp == now, let reading = live?.readings[rideID], reading.isComparable {
            return (reading, .live)
        }
        if let reading = predictions[timestamp ?? now]?.readings[rideID], reading.isComparable {
            return (reading, .forecast)
        }
        return nil
    }

    private mutating func updateRides() {
        var merged = Dictionary((day?.rides ?? []).map { ($0.id, $0) }, uniquingKeysWith: { first, _ in first })
        for ride in live?.rides ?? [] where merged[ride.id]?.coordinate == nil { merged[ride.id] = ride }
        rides = merged.values.sorted {
            let order = $0.name.localizedStandardCompare($1.name)
            return order == .orderedSame ? $0.id < $1.id : order == .orderedAscending
        }
    }
}

@MainActor
@Observable
final class ForecastMapStore {
    private let client = ForecastClient()
    private(set) var parks: [ForecastPark] = []
    private(set) var data: [String: ForecastMapData] = [:]
    private(set) var loadingParks = false
    private(set) var parksError: String?
    private(set) var requests: [String: UUID] = [:]

    func loadParks() async {
        guard parks.isEmpty, !loadingParks else { return }
        loadingParks = true
        parksError = nil
        defer { loadingParks = false }
        do {
            let options = try await client.parks()
            guard !Task.isCancelled else { return }
            parks = options
            if parks.isEmpty { parksError = String(localized: "No parks were returned. Try again shortly.") }
        } catch is DecodingError {
            if !Task.isCancelled { parksError = String(localized: "Park data couldn’t load. Try again shortly.") }
        } catch {
            if !Task.isCancelled { parksError = error.localizedDescription }
        }
    }

    func load(_ parkIDs: [String], force: Bool = false) async {
        var pending = parkIDs.compactMap { id in parks.first { $0.id == id } }.makeIterator()
        await withTaskGroup(of: Void.self) { group in
            for _ in 0..<3 {
                guard let park = pending.next() else { break }
                group.addTask { await self.load(park, force: force) }
            }
            while await group.next() != nil {
                guard !Task.isCancelled, let park = pending.next() else { continue }
                group.addTask { await self.load(park, force: force) }
            }
        }
    }

    private func load(_ park: ForecastPark, force: Bool) async {
        var value = data[park.id] ?? ForecastMapData()
        if !force, let loadedAt = value.loadedAt, Date().timeIntervalSince(loadedAt) < 60 { return }

        let requestID = UUID()
        requests[park.id] = requestID
        defer { if requests[park.id] == requestID { requests.removeValue(forKey: park.id) } }

        let etag = value.etag
        async let live = try? client.liveWaits(park: park)
        async let day = Self.fetchDay(client, for: park.id, etag: etag)

        let liveResult = await live
        guard requests[park.id] == requestID, !Task.isCancelled else { return }
        value.liveFailed = liveResult == nil
        if let liveResult { value.updateLive(liveResult) }
        data[park.id] = value

        switch await day {
        case .success(let update):
            value.dayFailed = false
            if let (newDay, etag) = update { value.updateDay(newDay, etag: etag) }
        case .failure:
            value.dayFailed = true
        }
        guard requests[park.id] == requestID, !Task.isCancelled else { return }
        data[park.id] = value

        if let day = value.day, day.modelAvailable, day.defaultStart != nil, !value.dayFailed {
            do {
                let forecast = try await client.forecast(park: park.id, date: day.date)
                guard requests[park.id] == requestID, !Task.isCancelled else { return }
                let current = forecast.date == day.date && forecast.kind == "live"
                value.updateForecast(current ? forecast : nil)
                value.forecastFailed = !current
            } catch {
                guard requests[park.id] == requestID, !Task.isCancelled else { return }
                value.forecastFailed = true
            }
        } else if !value.dayFailed {
            value.updateForecast(nil)
            value.forecastFailed = false
        }

        guard requests[park.id] == requestID, !Task.isCancelled else { return }
        value.loadedAt = Date()
        data[park.id] = value
    }

    private nonisolated static func fetchDay(_ client: ForecastClient, for id: String, etag: String?) async
        -> Result<(ForecastDay, String?)?, Error> {
        do { return .success(try await client.day(park: id, etag: etag)) }
        catch { return .failure(error) }
    }
}
