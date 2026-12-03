import MapKit

struct ForecastRouteSettings: Equatable, Codable, Sendable {
    struct Preference: Equatable, Codable, Sendable {
        var level: PriorityLevel?
        var required: Bool?
        var score: Int? = nil

        var priority: Double? { (score ?? level?.score).map { Double(min(max($0, 0), 100)) } }
    }

    static let entranceID = "park:entrance"

    var startID: String?
    var startTime: Int?
    var leave: Int?
    var preferences: [String: Preference] = [:]
}

struct ForecastRouteRequest: Sendable {
    struct Attraction: Identifiable, Sendable {
        let id: String
        let settingsID: String
        let name: String
        let coordinate: CLLocationCoordinate2D?
        let catalogRide: ParkCatalog.Ride?
        let preference: Double
        let required: Bool
        let completed: Bool
        let forecasted: Bool

        func matches(_ identifier: String?) -> Bool { id == identifier || settingsID == identifier }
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
        max(requestedStart, day.scheduled.first ?? requestedStart,
            forecast.snapshots.map(\.timestamp).min() ?? requestedStart)
    }

    var suggestedStart: Int { max(start, visitTime(guest?.arrivalHour) ?? requestedStart) }

    var forecastEnd: Int {
        min(day.scheduled.last.map { $0 + ForecastRouteSearch.step } ?? Int.max,
            forecast.snapshots.map(\.timestamp).max() ?? start)
    }

    var leave: Int {
        min(settings.leave ?? visitTime(guest?.leaveHour) ?? forecastEnd, forecastEnd)
    }

    var attractions: [Attraction] {
        Self.attractions(rides: rides, forecast: forecast, catalog: catalog, guest: guest, settings: settings)
    }

    static func attractions(rides: [ForecastRide], forecast: WaitForecast?, catalog: ParkCatalog?, guest: GuestState?,
                            settings: ForecastRouteSettings = .init(), includeUnforecasted: Bool = false) -> [Attraction] {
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
        var forecastRides: [String: String] = [:]
        for frame in forecast?.snapshots ?? [] {
            for ride in frame.rides where forecastRides[ride.id] == nil { forecastRides[ride.id] = ride.name }
        }
        let feed = Dictionary(rides.map { ($0.id, $0) }, uniquingKeysWith: { first, _ in first })
        var matched = Set<Int>()
        var attractions: [Attraction] = []

        func make(id: String, name: String, ride: ParkCatalog.Ride?) -> Attraction {
            let savedID = ride?.entityId ?? ride.map { "catalog:\($0.id)" } ?? id
            let override = settings.preferences[savedID] ?? settings.preferences[id]
            let index = ride?.id
            let existingWeight = index.flatMap { index in
                guest?.preferenceWeights.indices.contains(index) == true ? guest?.preferenceWeights[index] : nil
            }
            let preference = override?.priority ?? existingWeight.map { $0 / 2.5 }
                ?? Double(PriorityLevel.medium.score)
            let forecastCoordinate = feed[id]?.coordinate.flatMap { value -> CLLocationCoordinate2D? in
                let coordinate = CLLocationCoordinate2D(latitude: value.latitude, longitude: value.longitude)
                return CLLocationCoordinate2DIsValid(coordinate) ? coordinate : nil
            }
            let coordinate = forecastCoordinate ?? ride.flatMap { catalog?.coordinate(for: $0.nodeId) }
            return Attraction(id: id, settingsID: savedID, name: name, coordinate: coordinate,
                              catalogRide: ride, preference: preference,
                              required: override?.required ?? (index.map { guest?.isMustDo($0) == true } ?? false),
                              completed: index.map { (guest?.timesRidden($0) ?? 0) > 0 } ?? false,
                              forecasted: forecastRides[id] != nil)
        }

        // Exact entity matches take precedence over name aliases and old IDs.
        let ids = forecastRides.keys.sorted { (known[$0] != nil ? 0 : 1, $0) < (known[$1] != nil ? 0 : 1, $1) }
        for id in ids {
            guard let name = forecastRides[id] else { continue }
            let mapped = known[id] ?? names[FuzzyMatch.fold(name)]
            if let mapped, !matched.insert(mapped.id).inserted { continue }
            attractions.append(make(id: id, name: name, ride: mapped))
        }
        // Keep feed-only rides editable as soon as their park data arrives.
        let unforecasted = feed.values.filter { forecastRides[$0.id] == nil }.sorted {
            (known[$0.id] == nil ? 1 : 0, $0.id) < (known[$1.id] == nil ? 1 : 0, $1.id)
        }
        for item in unforecasted {
            let mapped = known[item.id] ?? names[FuzzyMatch.fold(item.name)]
            if let mapped, matched.contains(mapped.id) { continue }
            let attraction = make(id: item.id, name: item.name, ride: mapped)
            if let mapped { matched.insert(mapped.id) }
            if includeUnforecasted || attraction.required { attractions.append(attraction) }
        }
        for ride in catalog?.rides ?? [] where !matched.contains(ride.id) {
            let id = ride.entityId ?? "catalog:\(ride.id)"
            let attraction = make(id: id, name: ride.name, ride: ride)
            if includeUnforecasted || attraction.required { attractions.append(attraction) }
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
        let snap: ParkWalkRoutes.Snap?
    }

    let attractions: [ForecastRouteRequest.Attraction]
    let places: [Place]
    let hasMappedEntrance: Bool
    let input: ForecastRouteSearch.Input
    let missingLocations: Int
    private let geometry: ParkWalkRoutes?
    private let trees: [Int: ParkWalkRoutes.Tree]

    var origin: Int { attractions.count }
    var exit: Int { origin + 1 }

    init(request: ForecastRouteRequest, bundle: Bundle = .main) {
        let geometry = ParkWalkRoutes.load(parkID: request.park.entityID, bundle: bundle)
        self.geometry = geometry
        hasMappedEntrance = geometry?.entrance != nil
        let attractions = request.attractions
        self.attractions = attractions
        let anchor = CLLocationCoordinate2D(latitude: request.park.latitude, longitude: request.park.longitude)

        func place(_ coordinate: CLLocationCoordinate2D?) -> Place {
            Place(coordinate: coordinate, snap: coordinate.flatMap { geometry?.snap($0) })
        }
        let ridePlaces = attractions.map { place($0.coordinate) }
        let saved = request.guest.flatMap { request.catalog?.location(for: $0.location) }
        let entry = place(geometry?.entrance ?? anchor)
        let startID = request.settings.startID
        var chosen = attractions.first { $0.matches(startID) }?.coordinate
        if chosen == nil, let startID, startID != ForecastRouteSettings.entranceID {
            let available = ForecastRouteRequest.attractions(rides: request.rides, forecast: request.forecast,
                                                             catalog: request.catalog, guest: request.guest,
                                                             includeUnforecasted: true)
            chosen = available.first { $0.matches(startID) }?.coordinate
        }
        let savedRide = saved.flatMap { saved in attractions.first { $0.catalogRide?.nodeId == saved.nodeId }?.coordinate }
        let savedPoint = saved.flatMap { location in
            location.key == "entrance" ? geometry?.entrance : savedRide ?? request.catalog?.coordinate(for: location.nodeId)
        }
        let origin = startID == ForecastRouteSettings.entranceID ? entry
            : chosen.map { place($0) } ?? savedPoint.map { place($0) } ?? entry
        let places = ridePlaces + [origin, entry]
        self.places = places
        let nodes = Set(places.compactMap { $0.snap?.node })
        let trees = geometry.map { graph in
            Dictionary(uniqueKeysWithValues: nodes.map { ($0, graph.shortestPaths(from: $0, to: nodes)) })
        } ?? [:]
        self.trees = trees

        let distances = places.indices.map { from in
            places.indices.map { to -> Double in
                if from == to { return 0 }
                let a = places[from], b = places[to]
                guard let start = a.coordinate, let end = b.coordinate else { return .infinity }
                let direct = MKMapPoint(start).distance(to: MKMapPoint(end))
                if direct == 0 { return 0 }
                if let start = a.snap, let end = b.snap, let tree = trees[start.node],
                   tree.meters[end.node].isFinite {
                    return tree.meters[end.node] + (start.meters + end.meters) * 1.3
                }
                return direct * 1.3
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
        guard input.meters[from][to].isFinite, input.meters[from][to] > 0 else { return ([], false) }
        guard let geometry, let start = places[from].snap, let end = places[to].snap,
              let tree = trees[start.node], tree.meters[end.node].isFinite else { return ([], true) }
        return (geometry.path(in: tree, to: end.node), start.meters > 0 || end.meters > 0)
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
    }

    let origin: CLLocationCoordinate2D
    let pins: [Pin]
    let legs: [Leg]
    let stops: [Stop]
    let usesWalkingEstimates: Bool

    init?(plan: ForecastRoutePlan, option: ForecastRouteSearch.Option) {
        guard let origin = plan.places[plan.origin].coordinate else { return nil }
        self.origin = origin
        var stops = option.stops.enumerated().map { slot, stop in
            let ride = plan.attractions[stop.ride]
            return Stop(slot: slot, label: ride.name, rideID: ride.id, place: stop.ride, time: stop.join,
                        wait: stop.wait, required: ride.required)
        }
        stops.append(Stop(slot: stops.count, label: plan.hasMappedEntrance ? "Exit park" : "Return to park map point",
                          rideID: nil, place: plan.exit, time: option.exitTime, wait: nil, required: false))
        self.stops = stops
        pins = stops.compactMap { stop in
            plan.places[stop.place].coordinate.map { Pin(id: stop.place, coordinate: $0, stop: stop) }
        }
        let paths = zip([plan.origin] + stops.map(\.place), stops).map { from, stop in
            plan.path(from: from, to: stop.place)
        }
        usesWalkingEstimates = paths.contains { $0.estimated }
        legs = zip(stops, paths).compactMap { stop, path in
            guard path.points.count > 1 else { return nil }
            return Leg(id: stop.slot, coordinates: path.points)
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
