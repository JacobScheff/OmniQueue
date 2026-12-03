import Foundation
import MapKit

@main
struct ForecastRouteSearchTests {
    private typealias Search = ForecastRouteSearch

    static func main() throws {
        try preservesEveryTiedOrder()
        try searchesRideIndicesBeyondOneWord()
        try matchesExhaustiveSearch()
        try loadsForecastProbabilityFromService()
        displaysSplitAndOvernightOperatingHours()
        try followsOriginalWalkwayVertices()
        try preparesForecastsForAnUnbundledPark()
        print("Forecast route search and input tests passed.")
    }

    private static func preservesEveryTiedOrder() throws {
        let count = 6
        let horizon = 14
        let rides = Array(repeating: Search.Ride(duration: 120, preference: 55, required: false,
                                                 completed: false), count: count)
        let waits = Array(repeating: Array<Search.Wait?>(repeating: .init(seconds: 0, operatingProbability: 1),
                                                         count: horizon + 1), count: count)
        let distances = Array(repeating: Array(repeating: 0.0, count: count + 2), count: count + 2)
        var options = try Search.solve(.init(start: 0, leave: horizon * 300, rides: rides, meters: distances,
                                            waits: waits))
        var orders = Set<[Int]>()
        while let option = options.next() {
            precondition(option.stops.count == count && orders.insert(option.stops.map(\.ride)).inserted)
        }
        precondition(orders.count == 720)
    }

    private static func searchesRideIndicesBeyondOneWord() throws {
        let count = 67
        let rides = (0..<count).map { ride in
            Search.Ride(duration: 120, preference: 55, required: ride == 66, completed: ride < 66)
        }
        let distances = Array(repeating: Array(repeating: 0.0, count: count + 2), count: count + 2)
        let waits = Array(repeating: [nil, nil, Search.Wait(seconds: 0, operatingProbability: 0.82), nil, nil],
                          count: count)
        var options = try Search.solve(.init(start: 0, leave: 1200, rides: rides, meters: distances, waits: waits))
        let best = options.next()
        precondition(best?.stops.map(\.ride) == [66])
        precondition(best?.stops.first?.join == 600)
        precondition(best?.exitTime == 1200 && options.next() == nil)
    }

    private struct Random {
        var state: UInt64 = 81

        mutating func next(_ bound: Int) -> Int {
            state = state &* 2862933555777941757 &+ 3037000493
            return Int((state >> 32) % UInt64(bound))
        }
    }

    private static func matchesExhaustiveSearch() throws {
        var random = Random()
        for sample in 0..<200 {
            let count = 3 + random.next(4)
            let horizon = 5 + random.next(10)
            let leave = horizon * 300 + random.next(300)
            let rides = (0..<count).map { _ in
                Search.Ride(duration: 30 + random.next(630), preference: Double(random.next(5)) * 20,
                            required: random.next(4) == 0, completed: random.next(8) == 0)
            }
            let points = (0..<(count + 2)).map { _ in Double(random.next(750)) }
            let distances = points.indices.map { from in
                points.indices.map { to in from == to ? 0 : abs(points[from] - points[to]) }
            }
            let waits: [[Search.Wait?]] = rides.map { _ in
                (0...horizon).map { _ in
                    guard random.next(4) != 0 else { return nil }
                    return Search.Wait(seconds: random.next(6) * 120,
                                       operatingProbability: [0.6, 0.92, 1][random.next(3)])
                }
            }
            let input = Search.Input(start: 0, leave: leave, rides: rides, meters: distances, waits: waits)
            let expected = exhaustive(input)
            var result = try Search.solve(input)
            var orders = Set<[Int]>()
            while let option = result.next() {
                precondition(orders.insert(option.stops.map(\.ride)).inserted, "Duplicate order in case \(sample)")
            }
            precondition(orders == expected.orders, "Unexpected optimal orders in case \(sample)")
            if let score = expected.score {
                precondition(result.score.map { abs($0 - score) < 0.00000001 } == true,
                             "Unexpected optimal score in case \(sample)")
            } else {
                precondition(result.score == nil)
            }
        }
    }

    /// Deliberately visits every possible queue-entry tick for every permutation.
    private static func exhaustive(_ input: Search.Input) -> (orders: Set<[Int]>, score: Double?) {
        let count = input.rides.count
        let mass = input.rides.reduce(0.0) { $0 + $1.preference * $1.preference }
        let required = Set(input.rides.indices.filter { input.rides[$0].required && !input.rides[$0].completed })
        let available = input.rides.indices.filter {
            !input.rides[$0].completed && (input.rides[$0].preference > 0 || required.contains($0))
        }
        var scores: [[Int]: Double] = [:]

        func visit(_ order: [Int], from: Int, ready: Int, score: Double) {
            let back = input.meters[from][count + 1]
            guard ready + Int(ceil(back / 1.4)) <= input.leave else { return }
            if required.isSubset(of: order) {
                scores[order] = max(scores[order] ?? -.infinity, score - 2 * back / 1000)
            }
            for ride in available where !order.contains(ride) {
                let walk = input.meters[from][ride]
                let arrival = ready + Int(ceil(walk / 1.4))
                let first = (arrival + 299) / 300
                guard first < input.waits[ride].count else { continue }
                for tick in first..<input.waits[ride].count {
                    guard tick * 300 < input.leave, let wait = input.waits[ride][tick] else { continue }
                    let finish = tick * 300 + wait.seconds + input.rides[ride].duration + 300
                    let nextReady = (finish + 299) / 300 * 300
                    let value = mass == 0 ? 0 : 100 * pow(input.rides[ride].preference, 2) / mass
                    let points = value * exp(-0.15 * Double(finish) / 54_000) + 5 * log(wait.operatingProbability)
                    visit(order + [ride], from: ride, ready: nextReady, score: score + points - 2 * walk / 1000)
                }
            }
        }

        visit([], from: count, ready: 0, score: 0)
        guard let best = scores.values.max() else { return ([], nil) }
        return (Set(scores.filter { abs($0.value - best) < 0.00000001 }.keys), best)
    }

    private static func loadsForecastProbabilityFromService() throws {
        let json = """
        [
          {"id":"current","name":"Current","status":"OPERATING","wait":5,"p90":15,"operating_probability":0.82},
          {"id":"older","name":"Older","status":"OPERATING","wait":5,"p90":15}
        ]
        """
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let readings = try decoder.decode([ForecastReading].self, from: Data(json.utf8))
        precondition(readings[0].operatingProbability == 0.82 && readings[1].operatingProbability == nil)
    }

    private static func displaysSplitAndOvernightOperatingHours() {
        func day(scheduled: [Int]) -> ForecastDay {
            ForecastDay(date: "1970-01-01", state: "recorded", timeline: [], scheduled: scheduled,
                        snapshots: [], latestObservation: nil, defaultStart: nil, modelAvailable: false, rides: [])
        }
        precondition(day(scheduled: []).operatingHours.isEmpty)
        precondition(day(scheduled: [36_000, 36_300, 86_100, 86_400]).operatingHours == [36_000..<36_600, 86_100..<86_700])
    }

    private static func followsOriginalWalkwayVertices() throws {
        let json = """
        {"entrance": 1, "elements": [
          {"type":"node","id":1,"lat":28.0,"lon":-81.0},
          {"type":"node","id":2,"lat":28.0001,"lon":-81.0002},
          {"type":"node","id":3,"lat":28.0002,"lon":-81.0},
          {"type":"node","id":4,"lat":28.0003,"lon":-81.0002},
          {"type":"node","id":5,"lat":28.0004,"lon":-81.0},
          {"type":"node","id":6,"lat":28.0001,"lon":-81.0002},
          {"type":"node","id":7,"lat":28.005,"lon":-81.0},
          {"type":"way","id":100,"nodes":[1,2,3],"tags":{"highway":"footway","conveying":"yes"}},
          {"type":"way","id":101,"nodes":[5,4,3],"tags":{"highway":"steps","conveying":"backward"}},
          {"type":"way","id":102,"nodes":[1,3],"tags":{"highway":"footway","access":"private"}},
          {"type":"way","id":103,"nodes":[1,3,2,1],"tags":{"highway":"pedestrian","area":"yes"}},
          {"type":"way","id":104,"nodes":[6,7],"tags":{"highway":"footway"}}
        ]}
        """
        let graph = try JSONDecoder().decode(ParkWalkRoutes.self, from: Data(json.utf8))
        let entrance = graph.entrance!
        let endPoint = CLLocationCoordinate2D(latitude: 28.0004, longitude: -81)
        let isolated = CLLocationCoordinate2D(latitude: 28.005, longitude: -81)
        let start = graph.snap(entrance)!.node
        let end = graph.snap(endPoint)!.node
        let disconnected = graph.snap(isolated)!.node
        let outward = graph.shortestPaths(from: start, to: [end, disconnected])
        let path = graph.path(in: outward, to: end)
        precondition(path.map(\.latitude) == [28, 28.0001, 28.0002, 28.0003, 28.0004])
        precondition(path.map(\.longitude) == [-81, -81.0002, -81, -81.0002, -81])
        precondition(graph.path(in: outward, to: disconnected).isEmpty)
        let center = graph.snap(path[2])!.node
        let back = graph.shortestPaths(from: center, to: [start])
        precondition(graph.path(in: back, to: start).map(\.latitude) == [28.0002, 28.0001, 28])
        let inward = graph.shortestPaths(from: end, to: [start])
        precondition(graph.path(in: inward, to: start).isEmpty)
    }

    private static func preparesForecastsForAnUnbundledPark() throws {
        let park = ForecastPark(slug: "fixture", entityID: "fixture", name: "Fixture Park", timezone: "GMT",
                                latitude: 28, longitude: -81)
        let times = Array(stride(from: 300, through: 3_600, by: 300))
        let rides = [
            ForecastRide(id: "first", name: "First", coordinate: .init(latitude: 28.0002, longitude: -81)),
            ForecastRide(id: "second", name: "Second", coordinate: nil),
        ]
        let day = ForecastDay(date: "1970-01-01", state: "recorded", timeline: times, scheduled: times,
                              snapshots: [], latestObservation: nil, defaultStart: 300, modelAvailable: true, rides: rides)
        let frames = times.filter { $0 != 1_200 }.map { tick in
            ForecastFrame(timestamp: tick, source: nil, rides: rides.map { ride in
                ForecastReading(id: ride.id, name: ride.name, status: tick < 900 ? "DOWN" : "OPERATING",
                                wait: .minutes(5), p10: nil, p90: tick == 900 ? .overflow : .minutes(10),
                                operatingProbability: 0.84)
            })
        }
        let forecast = WaitForecast(date: day.date, kind: "live", start: 300, modelName: "Fixture", snapshots: frames)
        let request = ForecastRouteRequest(park: park, day: day, forecast: forecast, rides: rides, catalog: nil,
                                           guest: nil, settings: .init(), requestedStart: 400)
        let plan = ForecastRoutePlan(request: request)
        precondition(plan.input.start == 600 && plan.input.leave == 3_600)
        precondition(plan.input.waits[0].prefix(3).allSatisfy { $0 == nil })
        precondition(plan.input.waits[0][3]?.seconds == 600 && plan.input.waits[0][3]?.operatingProbability == 0.84)
        precondition(plan.missingLocations == 1)
        var result = try Search.solve(plan.input)
        guard let option = result.next(), let route = PlannerMapRoute(plan: plan, option: option) else {
            fatalError("Missing route from an unbundled park")
        }
        precondition(route.stops.first?.rideID == "first" && route.stops.first?.time == 1_500)
        precondition(route.legs.isEmpty && route.usesWalkingEstimates)

        // A priority saved by the old editor still applies. The new editor can
        // save a numeric score and start at a ride that has no forecast.
        let legacy = Data(#"{"preferences":{"first":{"level":3,"required":true}}}"#.utf8)
        var saved = try JSONDecoder().decode(ForecastRouteSettings.self, from: legacy)
        precondition(saved.preferences["first"]?.priority == 85 && saved.preferences["first"]?.required == true)
        saved.preferences["first"]?.score = 73
        saved.startID = "origin"
        saved.startTime = 600
        let restored = try JSONDecoder().decode(ForecastRouteSettings.self, from: JSONEncoder().encode(saved))
        precondition(restored.startTime == 600)
        let origin = ForecastRide(id: "origin", name: "Live-only attraction",
                                  coordinate: .init(latitude: 28.001, longitude: -81))
        let allRides = rides + [origin]
        let editable = ForecastRouteRequest.attractions(rides: allRides, forecast: nil, catalog: nil, guest: nil,
                                                        includeUnforecasted: true)
        precondition(editable.contains { $0.id == origin.id && !$0.forecasted })
        let editedRequest = ForecastRouteRequest(park: park, day: day, forecast: forecast, rides: allRides,
                                                 catalog: nil, guest: nil, settings: restored, requestedStart: 400)
        let editedPlan = ForecastRoutePlan(request: editedRequest)
        precondition(editedPlan.places[editedPlan.origin].coordinate?.latitude == 28.001)
        precondition(editedPlan.attractions.first?.preference == 73 && editedPlan.attractions.first?.required == true)
        precondition(!editedPlan.attractions.contains { $0.id == origin.id })
    }
}
