import MapKit

struct ParkWalkRoutes: Decodable, Sendable {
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

struct ForecastRouteSettings: Equatable, Codable, Sendable {
    struct Preference: Equatable, Codable, Sendable {
        var level: PriorityLevel?
        var required: Bool?
    }

    var startID: String?
    var leave: Int?
    var preferences: [String: Preference] = [:]
}

struct ForecastRouteRequest: Sendable {
    struct Attraction: Identifiable, Sendable {
        let id: String
        let name: String
        let coordinate: CLLocationCoordinate2D?
        let catalogRide: ParkCatalog.Ride?
        let preference: Double
        let required: Bool
        let completed: Bool
    }

    let park: ForecastPark
    let day: ForecastDay
    let forecast: WaitForecast
    let rides: [ForecastRide]
    let catalog: ParkCatalog?
    let guest: GuestState?
    let settings: ForecastRouteSettings
    let requestedStart: Int

    var start: Int {
        max(requestedStart, day.scheduled.first ?? requestedStart, visitTime(guest?.arrivalHour) ?? requestedStart,
            forecast.snapshots.map(\.timestamp).min() ?? requestedStart)
    }

    var forecastEnd: Int {
        min(day.scheduled.last.map { $0 + ForecastRouteSearch.step } ?? Int.max,
            forecast.snapshots.map(\.timestamp).max() ?? start)
    }

    var leave: Int {
        min(settings.leave ?? visitTime(guest?.leaveHour) ?? forecastEnd, forecastEnd)
    }

    var attractions: [Attraction] {
        var names: [String: ParkCatalog.Ride] = [:]
        var known: [String: ParkCatalog.Ride] = [:]
        if let catalog {
            for ride in catalog.rides {
                names[FuzzyMatch.fold(ride.name)] = ride
                if let id = ride.entityId { known[id] = ride }
            }
            for (name, index) in catalog.nameAliases {
                names[FuzzyMatch.fold(name)] = catalog.ride(id: index)
            }
        }
        let forecastRides = Dictionary(forecast.snapshots.flatMap { frame in
            frame.rides.map { ($0.id, $0.name) }
        }, uniquingKeysWith: { first, _ in first })
        let feed = Dictionary(rides.map { ($0.id, $0) }, uniquingKeysWith: { first, _ in first })
        var matched = Set<Int>()
        var attractions: [Attraction] = []

        func make(id: String, name: String, point: ForecastRide.Coordinate?, ride: ParkCatalog.Ride?) -> Attraction {
            let override = settings.preferences[id]
            let index = ride?.id
            let level = override?.level
            let existingWeight = index.flatMap { index in
                guest?.preferenceWeights.indices.contains(index) == true ? guest?.preferenceWeights[index] : nil
            }
            let preference = level.map { Double($0.score) } ?? existingWeight.map { $0 / 2.5 }
                ?? Double(PriorityLevel.medium.score)
            let coordinate = point.flatMap { value -> CLLocationCoordinate2D? in
                let coordinate = CLLocationCoordinate2D(latitude: value.latitude, longitude: value.longitude)
                return CLLocationCoordinate2DIsValid(coordinate) ? coordinate : nil
            }
            return Attraction(id: id, name: name, coordinate: coordinate, catalogRide: ride, preference: preference,
                              required: override?.required ?? (index.map { guest?.isMustDo($0) == true } ?? false),
                              completed: index.map { (guest?.timesRidden($0) ?? 0) > 0 } ?? false)
        }

        // Exact entity matches take precedence over name aliases and old IDs.
        let ids = forecastRides.keys.sorted { (known[$0] != nil ? 0 : 1, $0) < (known[$1] != nil ? 0 : 1, $1) }
        for id in ids {
            guard let name = forecastRides[id] else { continue }
            let mapped = known[id] ?? names[FuzzyMatch.fold(name)]
            if let mapped, !matched.insert(mapped.id).inserted { continue }
            attractions.append(make(id: id, name: name, point: feed[id]?.coordinate, ride: mapped))
        }
        for ride in catalog?.rides ?? [] where !matched.contains(ride.id) {
            let id = ride.entityId ?? "catalog:\(ride.id)"
            let attraction = make(id: id, name: ride.name, point: feed[id]?.coordinate, ride: ride)
            if attraction.required { attractions.append(attraction) }
        }
        return attractions.sorted {
            let order = $0.name.localizedStandardCompare($1.name)
            return order == .orderedSame ? $0.id < $1.id : order == .orderedAscending
        }
    }

    private func visitTime(_ hour: Double?) -> Int? {
        guard let hour else { return nil }
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = park.timeZone
        let date = day.date.split(separator: "-").compactMap { Int($0) }
        guard date.count == 3 else { return nil }
        let minutes = Int((hour * 60).rounded())
        let components = DateComponents(year: date[0], month: date[1], day: date[2] + minutes / 1440,
                                        hour: minutes % 1440 / 60, minute: minutes % 60)
        return calendar.date(from: components).map { Int($0.timeIntervalSince1970) }
    }
}

struct ForecastRoutePlan: Sendable {
    struct Place: Sendable {
        let coordinate: CLLocationCoordinate2D?
        let node: Int?
    }

    let attractions: [ForecastRouteRequest.Attraction]
    let places: [Place]
    let geometry: ParkWalkRoutes?
    let input: ForecastRouteSearch.Input
    let missingLocations: Int

    var origin: Int { attractions.count }
    var exit: Int { origin + 1 }

    init(request: ForecastRouteRequest) {
        let geometry = ParkWalkRoutes.load(parkID: request.park.entityID)
        self.geometry = geometry
        let attractions = request.attractions
        self.attractions = attractions
        let anchor = CLLocationCoordinate2D(latitude: request.park.latitude, longitude: request.park.longitude)

        func place(node: Int?, fallback: CLLocationCoordinate2D?) -> Place {
            Place(coordinate: node.flatMap { geometry?.coordinate(for: $0) } ?? fallback, node: node)
        }
        let ridePlaces = attractions.map { place(node: $0.catalogRide?.nodeId, fallback: $0.coordinate) }
        let entrance = request.catalog?.location(for: "entrance")
        let saved = request.guest.flatMap { request.catalog?.location(for: $0.location) }
        let start = request.settings.startID.flatMap { id in attractions.firstIndex { $0.id == id } }
        let chosen = start.flatMap { ridePlaces[$0].coordinate == nil ? nil : $0 }
        let entry = place(node: entrance?.nodeId, fallback: anchor)
        let origin = chosen.map { ridePlaces[$0] } ?? place(node: saved?.nodeId ?? entrance?.nodeId, fallback: anchor)
        let places = ridePlaces + [origin, entry]
        self.places = places

        let distances = places.indices.map { from in
            places.indices.map { to -> Double in
                if from == to { return 0 }
                let path = Self.path(from: places[from], to: places[to], geometry: geometry)
                guard !path.points.isEmpty else { return .infinity }
                let meters = Self.distance(path.points)
                return path.estimated ? meters * 1.3 : meters
            }
        }
        let schedule = Set(request.day.scheduled)
        let frames = Dictionary(request.forecast.snapshots.map { frame in
            (frame.timestamp, Dictionary(frame.rides.map { ($0.id, $0) }, uniquingKeysWith: { first, _ in first }))
        }, uniquingKeysWith: { first, _ in first })
        let step = ForecastRouteSearch.step
        let startTime = (request.start + step - 1) / step * step
        let leave = request.leave
        let ticks = 0...max(0, (leave - startTime) / step)
        let waits: [[ForecastRouteSearch.Wait?]] = attractions.map { ride in
            ticks.map { tick -> ForecastRouteSearch.Wait? in
                let join = startTime + tick * step
                guard schedule.contains(join), let row = frames[join]?[ride.id], row.status == "OPERATING",
                      let wait = row.p90?.numericMinutes, (0...300).contains(wait) else { return nil }
                let probability = row.operatingProbability ?? 1
                guard probability.isFinite, probability > 0, probability <= 1.000_001 else { return nil }
                return ForecastRouteSearch.Wait(seconds: wait * 60, operatingProbability: min(probability, 1))
            }
        }
        missingLocations = attractions.indices.count { index in
            let ride = attractions[index]
            return !ride.completed && ride.preference > 0 && ridePlaces[index].coordinate == nil
                && waits[index].contains { $0 != nil }
        }
        let searchRides = attractions.map { ride in
            ForecastRouteSearch.Ride(duration: ride.catalogRide.map { Int(ceil($0.durationSec)) } ?? 300,
                                     preference: ride.preference, required: ride.required, completed: ride.completed)
        }
        input = ForecastRouteSearch.Input(start: startTime, leave: leave, rides: searchRides, meters: distances, waits: waits)
    }

    func path(from: Int, to: Int) -> (points: [CLLocationCoordinate2D], estimated: Bool) {
        Self.path(from: places[from], to: places[to], geometry: geometry)
    }

    private static func path(from: Place, to: Place, geometry: ParkWalkRoutes?) -> (points: [CLLocationCoordinate2D], estimated: Bool) {
        guard let a = from.coordinate, let b = to.coordinate else { return ([], false) }
        if a.latitude == b.latitude && a.longitude == b.longitude { return ([a], false) }
        if let geometry, let start = from.node, let end = to.node {
            return (geometry.path(from: start, to: end), false)
        }
        return ([a, b], true)
    }

    private static func distance(_ points: [CLLocationCoordinate2D]) -> Double {
        zip(points, points.dropFirst()).reduce(0) { total, pair in
            total + MKMapPoint(pair.0).distance(to: MKMapPoint(pair.1))
        }
    }
}

struct PlannerMapRoute {
    struct Stop: Identifiable {
        let slot: Int
        let label: String
        let rideID: String?
        let place: Int
        let time: Int
        let wait: ForecastRouteSearch.Wait?
        let required: Bool

        var id: Int { slot }
        var reading: ForecastReading? {
            guard let rideID, let wait else { return nil }
            return ForecastReading(id: rideID, name: label, status: "OPERATING", wait: .minutes(wait.seconds / 60),
                                   p10: nil, p90: nil, operatingProbability: wait.operatingProbability)
        }
    }

    struct Pin: Identifiable {
        let id: Int
        let coordinate: CLLocationCoordinate2D
        let stop: Stop
    }

    struct Leg: Identifiable {
        let id: Int
        let coordinates: [CLLocationCoordinate2D]
        let estimated: Bool
    }

    let origin: CLLocationCoordinate2D
    let pins: [Pin]
    let legs: [Leg]
    let stops: [Stop]

    init?(plan: ForecastRoutePlan, option: ForecastRouteSearch.Option) {
        guard let origin = plan.places[plan.origin].coordinate else { return nil }
        self.origin = origin
        var stops = option.stops.enumerated().map { slot, stop in
            let ride = plan.attractions[stop.ride]
            return Stop(slot: slot, label: ride.name, rideID: ride.id, place: stop.ride, time: stop.join,
                        wait: stop.wait, required: ride.required)
        }
        stops.append(Stop(slot: stops.count, label: plan.geometry == nil ? "Return to park map point" : "Exit park",
                          rideID: nil, place: plan.exit, time: option.exitTime, wait: nil, required: false))
        self.stops = stops
        pins = stops.compactMap { stop in
            plan.places[stop.place].coordinate.map { Pin(id: stop.place, coordinate: $0, stop: stop) }
        }
        legs = zip([plan.origin] + stops.map(\.place), stops).compactMap { from, stop in
            let path = plan.path(from: from, to: stop.place)
            guard path.points.count > 1 else { return nil }
            return Leg(id: stop.slot, coordinates: path.points, estimated: path.estimated)
        }
    }

    var routeNodes: [Int] { stops.map(\.place) }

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
