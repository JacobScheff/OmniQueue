import Foundation

/// Bounded search on the five-minute decision grid used by Park/planner/dp.py.
enum ForecastRouteSearch {
    static let step = 300
    static let buffer = 300
    static let speed = 1.4

    struct Ride: Sendable {
        let duration: Int
        let preference: Double
        let required: Bool
        let completed: Bool
    }

    struct Wait: Sendable, Equatable {
        let seconds: Int
        let operatingProbability: Double
    }

    struct Input: Sendable {
        let start: Int
        let queueCutoff: Int
        let leaveBy: Int?
        let rides: [Ride]
        // Rides first, then the starting point and exit, in that order.
        let meters: [[Double]]
        // Indexed by ride, then queue-entry tick. Missing rows stay unavailable.
        let waits: [[Wait?]]
    }

    struct Stop: Sendable, Equatable {
        let ride: Int
        let join: Int
        let finish: Int
        let wait: Wait
    }

    struct Option: Sendable, Equatable {
        let stops: [Stop]
        let exitTime: Int
    }

    struct TimeLimitReached: Error {}

    private struct ExpansionLimitReached: Error {}

    // The search alone writes predecessor links. After publication the graph
    // is read-only, and a cursor can cross isolation domains with its graph.
    fileprivate final class Label: @unchecked Sendable {
        let last: Int
        let ready: Int
        let score: Int64
        var predecessors: [Edge] = []

        init(last: Int, ready: Int, score: Int64) {
            self.last = last
            self.ready = ready
            self.score = score
        }
    }

    fileprivate struct Edge: Sendable {
        let label: Label
        let stop: Stop
    }

    /// Walks the optimal predecessor graph by ride order. Schedules with the
    /// same order share a branch, so timing ties never duplicate map options.
    struct Options: Sendable {
        fileprivate struct Path: Sendable {
            let label: Label
            let reversedStops: [Stop]
            let exitTime: Int
        }

        fileprivate var pending: [[Path]]
        private(set) var score: Double?

        fileprivate init(pending: [[Path]], score: Double?) {
            self.pending = pending
            self.score = score
        }

        mutating func next() -> Option? {
            while let paths = pending.popLast(), let first = paths.first {
                if first.label.predecessors.isEmpty {
                    return Option(stops: first.reversedStops.reversed(), exitTime: first.exitTime)
                }
                // Grouping by predecessor ride keeps each suffix together.
                var groups: [Int: [Path]] = [:]
                var seen = Set<ObjectIdentifier>()
                for path in paths {
                    for edge in path.label.predecessors where seen.insert(ObjectIdentifier(edge.label)).inserted {
                        groups[edge.label.last, default: []].append(
                            Path(label: edge.label, reversedStops: path.reversedStops + [edge.stop],
                                 exitTime: path.exitTime)
                        )
                    }
                }
                for key in groups.keys.sorted(by: >) {
                    if let group = groups[key] { pending.append(group) }
                }
            }
            return nil
        }
    }

    /// The work limit counts candidate legs across both search phases. An expired
    /// wall-clock deadline aborts the entire request.
    static func solve(_ input: Input, deadline: ContinuousClock.Instant? = nil,
                      expansionLimit: Int = 350_000) throws -> Options {
        try Solver(input, deadline: deadline, expansionLimit: expansionLimit).run()
    }

    static func checkDeadline(_ deadline: ContinuousClock.Instant?) throws {
        try Task.checkCancellation()
        if let deadline, ContinuousClock.now >= deadline { throw TimeLimitReached() }
    }

    private struct Successor {
        let stop: Stop
        let ready: Int
        let score: Int64
    }

    private struct Seed {
        let label: Label
        let visited: RideSet
        let remaining: RideSet
        let estimate: Int64
    }

    private struct Entry {
        let ready: Int
        let score: Int64
        let stop: Stop
    }

    private struct Walk {
        let seconds: Int
        let ticks: Int
        let cost: Int64
    }

    private struct Bound {
        let ticks: Int
        let score: Int64
    }

    private struct RideSet: Hashable {
        private var firstWord: UInt64 = 0
        private var extra: Set<Int> = []

        var isEmpty: Bool { firstWord == 0 && extra.isEmpty }

        func contains(_ ride: Int) -> Bool {
            ride < 64 ? firstWord & (1 << ride) != 0 : extra.contains(ride)
        }

        mutating func insert(_ ride: Int) {
            if ride < 64 { firstWord |= 1 << ride }
            else { extra.insert(ride) }
        }

        func inserting(_ ride: Int) -> Self {
            var result = self
            result.insert(ride)
            return result
        }

        func removing(_ ride: Int) -> Self {
            var result = self
            if ride < 64 { result.firstWord &= ~(1 << ride) }
            else { result.extra.remove(ride) }
            return result
        }
    }

    private struct State: Hashable {
        let visited: RideSet
        let last: Int
    }

    private struct TickBounds {
        let byDensity: [Int]
        let byDuration: [Int]
        let byValue: [Int]
    }

    private final class Solver {
        // Quantize the additive terms below display precision. Integer
        // addition makes ties independent of the order of floating-point sums.
        static let scale = 1_000_000_000.0
        let input: Input
        let count: Int
        let horizon: Int
        let deadline: ContinuousClock.Instant?
        let expansionLimit: Int
        let walks: [[Walk?]]
        let required: [Int]
        let available: [Int]
        let minimumExitSeconds: Int
        let minimumExitCost: Int64
        var entries: [[[Entry]]] = []
        var bounds: [[Bound?]] = []
        var tickBounds: [TickBounds] = []
        var labels: [State: [Label]] = [:]
        var best = Int64.min
        var terminals: [Options.Path] = []
        var expansions = 0

        init(_ input: Input, deadline: ContinuousClock.Instant?, expansionLimit: Int) {
            self.input = input
            self.deadline = deadline
            self.expansionLimit = expansionLimit
            let count = input.rides.count
            self.count = count
            horizon = max(0, (input.queueCutoff - input.start - 1) / step)
            let walks: [[Walk?]] = input.meters.map { row in
                row.map { meters in
                    guard meters.isFinite, meters >= 0 else { return nil }
                    let seconds = Int(ceil(meters / speed))
                    return Walk(seconds: seconds, ticks: (seconds + step - 1) / step,
                                cost: Self.points(2 * meters / 1000))
                }
            }
            self.walks = walks
            required = input.rides.indices.filter { input.rides[$0].required && !input.rides[$0].completed }
            let available = input.rides.indices.filter {
                let ride = input.rides[$0]
                return !ride.completed && (ride.preference > 0 || ride.required)
            }
            self.available = available
            let exits = (available + [count]).compactMap { index in walks[index][count + 1] }
            // Time and cost can use different optimistic exit legs.
            minimumExitSeconds = exits.map(\.seconds).min() ?? 0
            minimumExitCost = exits.map(\.cost).min() ?? 0
        }

        static func points(_ value: Double) -> Int64 { Int64((value * scale).rounded()) }

        func run() throws -> Options {
            try checkDeadline(deadline)
            let mass = input.rides.reduce(0.0) { $0 + $1.preference * $1.preference }
            entries = Array(repeating: [], count: count)
            bounds = Array(repeating: Array(repeating: nil, count: horizon + 1), count: count)
            for ride in available {
                try checkDeadline(deadline)
                let preference = input.rides[ride].preference
                let value = mass > 0 ? 100 * preference * preference / mass : 0
                prepareEntries(ride: ride, value: value)
            }
            tickBounds = try (0...horizon).map { tick in
                try checkDeadline(deadline)
                let finite = available.filter { bounds[$0][tick] != nil }
                let byDensity = finite.sorted { a, b in
                    guard let left = bounds[a][tick], let right = bounds[b][tick] else { return a < b }
                    let lhs = left.score * Int64(right.ticks)
                    let rhs = right.score * Int64(left.ticks)
                    return lhs == rhs ? a < b : lhs > rhs
                }
                return TickBounds(
                    byDensity: byDensity,
                    byDuration: finite.sorted { (bounds[$0][tick]?.ticks ?? 0) < (bounds[$1][tick]?.ticks ?? 0) },
                    byValue: finite.sorted { (bounds[$0][tick]?.score ?? 0) > (bounds[$1][tick]?.score ?? 0) }
                )
            }
            let remaining = required.reduce(into: RideSet()) { $0.insert($1) }
            if required.allSatisfy({ bounds[$0][0] != nil }) {
                let root = Label(last: count, ready: 0, score: 0)
                do {
                    try seedIncumbent(root, remaining: remaining)
                    try visit(root, visited: RideSet(), remaining: remaining)
                } catch is ExpansionLimitReached {
                    // Identical inputs examine the same prefix and rank the same feasible routes.
                }
            }
            try checkDeadline(deadline)

            // Partition by final ride before reconstructing orders. Within
            // each group, every path in the cursor has the same suffix.
            let groups = Dictionary(grouping: terminals, by: { $0.label.last })
            try checkDeadline(deadline)
            return Options(pending: groups.keys.sorted(by: >).compactMap { groups[$0] },
                           score: best == .min ? nil : Double(best) / Self.scale)
        }

        func prepareEntries(ride: Int, value: Double) {
            guard let exit = walks[ride][count + 1] else { return }
            let incoming = (available + [count]).compactMap { index in
                index == ride ? nil : walks[index][ride]
            }
            guard let walk = incoming.min(by: { $0.ticks < $1.ticks }),
                  let cost = incoming.map(\.cost).min() else { return }
            var byEarliest = Array(repeating: [Entry](), count: horizon + 1)
            var minimumTicks = Int.max
            var maximumScore = Int64.min
            var fromJoin = Array(repeating: Bound?.none, count: horizon + 1)
            for tick in (0...horizon).reversed() {
                // Until the walking-distance offset is applied, this is the
                // frontier for all queue entries on or after this tick.
                if tick < horizon {
                    byEarliest[tick] = byEarliest[tick + 1]
                    fromJoin[tick] = fromJoin[tick + 1]
                }
                let join = input.start + tick * step
                guard join < input.queueCutoff, input.waits[ride].indices.contains(tick),
                      let wait = input.waits[ride][tick],
                      wait.seconds >= 0, wait.operatingProbability > 0, wait.operatingProbability <= 1 else { continue }
                let finish = join + wait.seconds + input.rides[ride].duration + buffer
                let ready = (finish - input.start + step - 1) / step
                if let leaveBy = input.leaveBy, input.start + ready * step + exit.seconds > leaveBy { continue }
                let reward = value * exp(-0.15 * Double(finish - input.start) / 54_000)
                let score = Self.points(reward + 5 * log(wait.operatingProbability))
                let entry = Entry(ready: ready, score: score,
                                  stop: Stop(ride: ride, join: join, finish: finish, wait: wait))
                minimumTicks = min(minimumTicks, ready - tick)
                maximumScore = max(maximumScore, score)
                fromJoin[tick] = Bound(ticks: minimumTicks + walk.ticks, score: maximumScore - cost)
                let frontier = byEarliest[tick]
                let index = frontier.firstIndex { $0.ready >= ready } ?? frontier.endIndex
                if index > 0 && frontier[index - 1].score >= score { continue }
                if index < frontier.endIndex && frontier[index].ready == ready && frontier[index].score > score { continue }
                let end = frontier[index...].firstIndex { $0.score > score } ?? frontier.endIndex
                byEarliest[tick].replaceSubrange(index..<end, with: [entry])
            }
            if minimumTicks != .max {
                entries[ride] = byEarliest
                for ready in 0..<max(0, horizon + 1 - walk.ticks) {
                    bounds[ride][ready] = fromJoin[ready + walk.ticks]
                }
            }
        }

        /// Two optimistic relaxations. Fractional knapsack accounts for both
        /// time and value. The cheapest leg times also bound how many whole
        /// optional rides can fit, even if every one earned the highest values.
        func upperBound(visited: RideSet, remaining: RideSet, ready: Int) -> Int64? {
            guard ready <= horizon else { return remaining.isEmpty ? -minimumExitCost : nil }
            let atTick = tickBounds[ready]
            var ticks: Int
            if let leaveBy = input.leaveBy {
                ticks = (leaveBy - input.start - minimumExitSeconds) / step - ready
            } else {
                // Only the final ride can finish after the last queue-entry tick.
                // Credit the largest remaining minimum leg time to cover that ride.
                let finalLeg = atTick.byDuration.last { !visited.contains($0) }
                ticks = horizon - ready + (finalLeg.flatMap { bounds[$0][ready]?.ticks } ?? 0)
            }
            var requiredScore = -minimumExitCost
            for ride in required where remaining.contains(ride) {
                guard let bound = bounds[ride][ready] else { return nil }
                ticks -= bound.ticks
                requiredScore += bound.score
            }
            guard ticks >= 0 else { return nil }
            var fractionalTime = ticks
            var fractionalScore: Int64 = 0
            for ride in atTick.byDensity where !visited.contains(ride) && !remaining.contains(ride) {
                guard let bound = bounds[ride][ready], bound.score > 0 else { break }
                if bound.ticks > fractionalTime {
                    let partial = bound.score * Int64(fractionalTime)
                    fractionalScore += (partial + Int64(bound.ticks) - 1) / Int64(bound.ticks)
                    break
                }
                fractionalTime -= bound.ticks
                fractionalScore += bound.score
            }

            var maxRides = 0
            for ride in atTick.byDuration where !visited.contains(ride) && !remaining.contains(ride) {
                guard let bound = bounds[ride][ready], bound.ticks <= ticks else { break }
                if bound.score > 0 {
                    maxRides += 1
                    ticks -= bound.ticks
                }
            }
            var wholeScore: Int64 = 0
            for ride in atTick.byValue where !visited.contains(ride) && !remaining.contains(ride) {
                guard maxRides > 0, let bound = bounds[ride][ready], bound.score > 0 else { break }
                wholeScore += bound.score
                maxRides -= 1
            }
            return requiredScore + min(fractionalScore, wholeScore)
        }

        private func countExpansion() throws {
            if expansions.isMultiple(of: 128) { try checkDeadline(deadline) }
            guard expansions < expansionLimit else { throw ExpansionLimitReached() }
            expansions += 1
        }

        func retain(_ label: Label) {
            guard let exit = walks[label.last][count + 1] else { return }
            let exitTime = input.start + label.ready * step + exit.seconds
            let total = label.score - exit.cost
            if let leaveBy = input.leaveBy, exitTime > leaveBy { return }
            guard total >= best else { return }
            if total > best {
                best = total
                terminals.removeAll(keepingCapacity: true)
            }
            terminals.append(Options.Path(label: label, reversedStops: [], exitTime: exitTime))
        }

        func successors(of label: Label, visited: RideSet) -> [Successor] {
            guard label.ready <= horizon else { return [] }
            var successors: [Successor] = []
            for ride in tickBounds[label.ready].byDensity where !visited.contains(ride) {
                guard let walk = walks[label.last][ride],
                      entries[ride].indices.contains(label.ready + walk.ticks) else { continue }
                for entry in entries[ride][label.ready + walk.ticks] {
                    successors.append(Successor(stop: entry.stop, ready: entry.ready,
                                                score: label.score + entry.score - walk.cost))
                }
            }
            return successors
        }

        /// Establish a good feasible route before spending the remaining expansions on exact search.
        func seedIncumbent(_ root: Label, remaining required: RideSet) throws {
            var seeds = [Seed(label: root, visited: RideSet(), remaining: required, estimate: 0)]
            for _ in 0...available.count {
                try checkDeadline(deadline)
                var next: [Seed] = []
                for seed in seeds {
                    try checkDeadline(deadline)
                    if seed.remaining.isEmpty { retain(seed.label) }
                    for leg in successors(of: seed.label, visited: seed.visited) {
                        try countExpansion()
                        let ride = leg.stop.ride
                        let visited = seed.visited.inserting(ride)
                        let remaining = seed.remaining.removing(ride)
                        guard let bound = upperBound(visited: visited, remaining: remaining, ready: leg.ready),
                              best == .min || leg.score + bound >= best else { continue }
                        let label = Label(last: ride, ready: leg.ready, score: leg.score)
                        label.predecessors.append(Edge(label: seed.label, stop: leg.stop))
                        next.append(Seed(label: label, visited: visited, remaining: remaining,
                                         estimate: leg.score + bound * 9 / 10))
                    }
                }
                if next.isEmpty { break }
                // Swift's stable sort preserves the deterministic successor order on ties.
                next.sort { $0.estimate > $1.estimate }
                var seen = Set<State>()
                seeds = []
                for candidate in next {
                    let state = State(visited: candidate.visited, last: candidate.label.last)
                    if seen.insert(state).inserted { seeds.append(candidate) }
                    if seeds.count == 32 { break }
                }
            }
        }

        func visit(_ label: Label, visited: RideSet, remaining: RideSet) throws {
            guard let ceiling = upperBound(visited: visited, remaining: remaining, ready: label.ready),
                  best == .min || label.score + ceiling >= best else { return }

            if remaining.isEmpty { retain(label) }

            for successor in successors(of: label, visited: visited) {
                try countExpansion()
                let ride = successor.stop.ride
                let edge = Edge(label: label, stop: successor.stop)
                let ready = successor.ready
                let state = State(visited: visited.inserting(ride), last: ride)
                let score = successor.score
                // Memoization is optional for correctness. Bound its memory
                // on long visits while retaining the optimal predecessor graph.
                if labels.count >= 150_000 { labels.removeAll(keepingCapacity: true) }
                // An earlier, strictly higher-scoring label can wait and
                // then follow any continuation. Equal-score prefixes may have
                // different ride orders and must stay in the optimal graph.
                let frontier = labels[state, default: []]
                let index = frontier.firstIndex { $0.ready >= ready } ?? frontier.endIndex
                if index > 0 && frontier[index - 1].score > score { continue }
                if index < frontier.endIndex && frontier[index].ready == ready {
                    let previous = frontier[index]
                    if previous.score >= score {
                        if previous.score == score { previous.predecessors.append(edge) }
                        continue
                    }
                }
                let next = Label(last: ride, ready: ready, score: score)
                next.predecessors.append(edge)
                let later = frontier[index...].firstIndex { $0.ready > ready && $0.score >= score } ?? frontier.endIndex
                labels[state, default: []].replaceSubrange(index..<later, with: [next])
                try visit(next, visited: state.visited, remaining: remaining.removing(ride))
            }
        }
    }
}
