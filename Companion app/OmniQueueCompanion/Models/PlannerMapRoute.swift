import MapKit

struct ForecastRouteSettings: Equatable, Codable, Sendable {
    enum DepartureMode: String, Codable, Sendable {
        case leaveBy
        case stayAsLongAsPossible
    }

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
    var departureMode: DepartureMode?
    var preferences: [String: Preference] = [:]

    var departure: DepartureMode { departureMode ?? .leaveBy }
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

    var closingTime: Int? { day.scheduled.last.map { $0 + ForecastRouteSearch.step } }

    var latestQueueEntry: Int? {
        let schedule = Set(day.scheduled)
        return forecast.snapshots.lazy.map(\.timestamp).filter { schedule.contains($0) }.max()
    }

    func leaveBy(for settings: ForecastRouteSettings) -> Int? {
        guard settings.departure == .leaveBy, let closingTime else { return nil }
        return min(settings.leave ?? visitTime(guest?.leaveHour) ?? closingTime, closingTime)
    }

    var attractions: [Attraction] {
        // Ride indices break ties in the solver. Keep them independent of display names and locale.
        Self.attractions(rides: rides, forecast: forecast, catalog: catalog, guest: guest, settings: settings)
            .sorted { $0.id < $1.id }
    }

    static func attractions(rides: [ForecastRide], forecast: WaitForecast?, catalog: ParkCatalog?, guest: GuestState?,
                            settings: ForecastRouteSettings = .init(), includeUnforecasted: Bool = false) -> [Attraction] {
        var names: [String: ParkCatalog.Ride] = [:]
        var known: [String: ParkCatalog.Ride] = [:]
        let matchLocale = Locale(identifier: "en_US_POSIX")
        if let catalog {
            for ride in catalog.rides.sorted(by: { $0.id > $1.id }) {
                names[FuzzyMatch.fold(ride.name, locale: matchLocale)] = ride
                if let id = ride.entityId { known[id] = ride }
            }
            for (name, index) in catalog.nameAliases.sorted(by: { $0.key < $1.key }) {
                names[FuzzyMatch.fold(name, locale: matchLocale)] = catalog.ride(id: index)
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
            let mapped = known[id] ?? names[FuzzyMatch.fold(name, locale: matchLocale)]
            if let mapped, !matched.insert(mapped.id).inserted { continue }
            attractions.append(make(id: id, name: name, ride: mapped))
        }
        // Keep feed-only rides editable as soon as their park data arrives.
        let unforecasted = feed.values.filter { forecastRides[$0.id] == nil }.sorted {
            (known[$0.id] == nil ? 1 : 0, $0.id) < (known[$1.id] == nil ? 1 : 0, $1.id)
        }
        for item in unforecasted {
            let mapped = known[item.id] ?? names[FuzzyMatch.fold(item.name, locale: matchLocale)]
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
    private let geometry: ParkWalkRoutes?
    private let trees: [Int: ParkWalkRoutes.Tree]

    var origin: Int { attractions.count }
    var exit: Int { origin + 1 }

    init(request: ForecastRouteRequest, bundle: Bundle = .main, deadline: ContinuousClock.Instant? = nil) throws {
        try ForecastRouteSearch.checkDeadline(deadline)
        let geometry = ParkWalkRoutes.load(parkID: request.park.entityID, bundle: bundle)
        self.geometry = geometry
        hasMappedEntrance = geometry?.entrance != nil
        let attractions = request.attractions
        self.attractions = attractions
        let anchor = CLLocationCoordinate2D(latitude: request.park.latitude, longitude: request.park.longitude)

        func place(_ coordinate: CLLocationCoordinate2D?) -> Place {
            Place(coordinate: coordinate, snap: coordinate.flatMap { geometry?.snap($0) })
        }
        let ridePlaces = try attractions.map { ride in
            try ForecastRouteSearch.checkDeadline(deadline)
            return place(ride.coordinate)
        }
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
        let trees: [Int: ParkWalkRoutes.Tree] = try geometry.map { graph in
            try Dictionary(uniqueKeysWithValues: nodes.sorted().map { node in
                try ForecastRouteSearch.checkDeadline(deadline)
                return (node, graph.shortestPaths(from: node, to: nodes))
            })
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
        let leaveBy = request.leaveBy(for: request.settings)
        let forecastCutoff = request.latestQueueEntry.map { $0 + step } ?? startTime
        let queueCutoff = min(forecastCutoff, leaveBy ?? forecastCutoff)
        let ticks = 0...max(0, (queueCutoff - startTime - 1) / step)
        let waits: [[ForecastRouteSearch.Wait?]] = try attractions.map { ride in
            try ForecastRouteSearch.checkDeadline(deadline)
            return ticks.map { tick -> ForecastRouteSearch.Wait? in
                let join = startTime + tick * step
                guard join < queueCutoff, schedule.contains(join), let row = frames[join]?[ride.id], row.status == "OPERATING",
                      let wait = row.p90?.numericMinutes, (0...300).contains(wait) else { return nil }
                let probability = row.operatingProbability ?? 1
                guard probability.isFinite, probability > 0, probability <= 1.000_001 else { return nil }
                return ForecastRouteSearch.Wait(seconds: wait * 60, operatingProbability: min(probability, 1))
            }
        }
        let searchRides = attractions.map { ride in
            ForecastRouteSearch.Ride(duration: ride.catalogRide.map { Int(ceil($0.durationSec)) } ?? 300,
                                     preference: ride.preference, required: ride.required, completed: ride.completed)
        }
        input = ForecastRouteSearch.Input(start: startTime, queueCutoff: queueCutoff, leaveBy: leaveBy,
                                          rides: searchRides, meters: distances, waits: waits)
    }

    func path(from: Int, to: Int) -> [CLLocationCoordinate2D] {
        guard input.meters[from][to].isFinite, input.meters[from][to] > 0 else { return [] }
        guard let geometry, let start = places[from].snap, let end = places[to].snap,
              let tree = trees[start.node], tree.meters[end.node].isFinite else { return [] }
        return geometry.path(in: tree, to: end.node)
    }
}

struct PlannerMapRoute {
    struct Stop: Identifiable {
        let slot: Int
        let label: String
        let rideID: String?
        let place: Int
        let time: Int

        var id: Int { slot }
    }

    struct Pin: Identifiable {
        let id: Int
        let coordinate: CLLocationCoordinate2D
        let stop: Stop
    }

    static let widthMeters: CLLocationDistance = 2

    struct Leg: Identifiable {
        let id: Int
        let footprint: MKPolygon

        init?(id: Int, path: [CLLocationCoordinate2D]) {
            guard let first = path.first else { return nil }
            let origin = MKMapPoint(first)
            let width = PlannerMapRoute.widthMeters * MKMapPointsPerMeterAtLatitude(first.latitude)
            // Stroke in local map coordinates to preserve precision at walkway scale.
            let centerline = CGMutablePath()
            centerline.move(to: .zero)
            for coordinate in path.dropFirst() {
                let point = MKMapPoint(coordinate)
                centerline.addLine(to: CGPoint(x: point.x - origin.x, y: point.y - origin.y))
            }
            let stroke = centerline.copy(strokingWithWidth: width, lineCap: .round, lineJoin: .round, miterLimit: 1)
            let outline = stroke.flattened(threshold: width / 100).normalized()
            var rings: [[MKMapPoint]] = []
            outline.applyWithBlock { entry in
                let element = entry.pointee
                if element.type == .moveToPoint { rings.append([]) }
                if element.type == .moveToPoint || element.type == .addLineToPoint {
                    let point = element.points[0]
                    rings[rings.count - 1].append(MKMapPoint(x: origin.x + point.x, y: origin.y + point.y))
                }
            }
            // A continuous walk has one exterior. A loop can also enclose holes.
            var polygons = rings.filter { $0.count >= 3 }.map { MKPolygon(points: $0, count: $0.count) }
            guard let outer = polygons.indices.max(by: {
                polygons[$0].boundingMapRect.width < polygons[$1].boundingMapRect.width
            }) else { return nil }
            let exterior = polygons.remove(at: outer)
            footprint = polygons.isEmpty ? exterior : MKPolygon(points: exterior.points(), count: exterior.pointCount,
                                                                 interiorPolygons: polygons)
            self.id = id
        }
    }

    let trace: RouteDistanceTrace
    let origin: CLLocationCoordinate2D
    let startTime: Int
    let pins: [Pin]
    let legs: [Leg]
    let stops: [Stop]

    init?(plan: ForecastRoutePlan, option: ForecastRouteSearch.Option) {
        guard let origin = plan.places[plan.origin].coordinate else { return nil }
        self.origin = origin
        startTime = plan.input.start
        var stops = option.stops.enumerated().map { slot, stop in
            let ride = plan.attractions[stop.ride]
            return Stop(slot: slot, label: ride.name, rideID: ride.id, place: stop.ride, time: stop.join)
        }
        stops.append(Stop(slot: stops.count, label: plan.hasMappedEntrance ? "Exit park" : "Return to park map point",
                          rideID: nil, place: plan.exit, time: option.exitTime))
        self.stops = stops
        pins = stops.compactMap { stop in
            plan.places[stop.place].coordinate.map { Pin(id: stop.place, coordinate: $0, stop: stop) }
        }
        var paths: [[CLLocationCoordinate2D]] = []
        legs = zip([plan.origin] + stops.map(\.place), stops).compactMap { from, stop in
            let path = plan.path(from: from, to: stop.place)
            guard path.count > 1 else { return nil }
            paths.append(path)
            return Leg(id: stop.slot, path: path)
        }
        trace = RouteDistanceTrace(paths: paths)
    }

    var routeNodes: [Int] { stops.map(\.place) }

    var bounds: MKMapRect {
        let points = [origin] + pins.map(\.coordinate)
        let walkBounds = legs.reduce(MKMapRect.null) { $0.union($1.footprint.boundingMapRect) }
        let rect = points.reduce(walkBounds) { bounds, coordinate in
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
        let startEdge: CLLocationCoordinate2D
        let startDistance: CLLocationDistance
        let endDistance: CLLocationDistance
    }

    let segments: [Segment]
    let length: CLLocationDistance

    func segments(from lower: Double, to upper: Double) -> ArraySlice<Segment> {
        var low = segments.startIndex
        var high = segments.endIndex
        while low < high {
            let mid = low + (high - low) / 2
            if segments[mid].endDistance <= lower { low = mid + 1 }
            else { high = mid }
        }
        return segments[low...].prefix { $0.startDistance < upper }
    }

    init(paths: [[CLLocationCoordinate2D]]) {
        var segments: [Segment] = []
        var distance: CLLocationDistance = 0
        for path in paths {
            for (start, end) in zip(path, path.dropFirst()) {
                let a = MKMapPoint(start), b = MKMapPoint(end)
                let step = a.distance(to: b)
                guard step > 0 else { continue }
                let next = distance + step
                let dx = b.x - a.x, dy = b.y - a.y
                let halfWidth = PlannerMapRoute.widthMeters * MKMapPointsPerMeterAtLatitude(start.latitude) / 2
                let scale = halfWidth / hypot(dx, dy)
                let edge = MKMapPoint(x: a.x - dy * scale, y: a.y + dx * scale)
                segments.append(Segment(start: start, end: end, startEdge: edge.coordinate,
                                        startDistance: distance, endDistance: next))
                distance = next
            }
        }
        self.segments = segments
        length = distance
    }
}
