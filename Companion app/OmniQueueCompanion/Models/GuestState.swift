import Foundation

struct GuestState: Equatable, Codable, Sendable {
    var preferenceWeights: [Double]
    /// Last explicit category; also supplies the score for older saved state.
    var preferenceLevels: [PriorityLevel]
    /// Fine 0–100 scores. `nil` means this ride has never been given a number.
    var preferenceFine: [Double?]
    var mustDos: [Int]
    var history: [Int]
    var location: String
    var leaveHour: Double
    var arrivalHour: Double

    static func `default`(catalog: ParkCatalog) -> GuestState {
        let weights = catalog.defaultPreferenceWeights
        return GuestState(
            preferenceWeights: weights,
            preferenceLevels: weights.map { PriorityLevel.from(weight: $0) },
            preferenceFine: Array(repeating: nil, count: weights.count),
            mustDos: Array(repeating: 0, count: catalog.numRides),
            history: Array(repeating: 0, count: catalog.numRides),
            location: "entrance",
            leaveHour: Double(catalog.dayEndHour),
            arrivalHour: Double(catalog.dayStartHour)
        )
    }

    /// Assigns category defaults to any ride that still has no 0–100 number.
    @discardableResult
    mutating func fillMissingScores() -> Bool {
        var changed = false
        let n = max(preferenceWeights.count, preferenceLevels.count)
        ensurePrefCapacity(max(n - 1, 0))
        for i in 0..<preferenceFine.count {
            if preferenceFine[i] == nil {
                let level = preferenceLevels[safe: i] ?? .medium
                preferenceFine[i] = Double(level.score)
                if preferenceWeights.indices.contains(i) {
                    preferenceWeights[i] = level.modelWeight
                }
                changed = true
            }
        }
        return changed
    }

    func isMustDo(_ ride: Int) -> Bool { (mustDos[safe: ride] ?? 0) > 0 }

    func timesRidden(_ ride: Int) -> Int { history[safe: ride] ?? 0 }

    private mutating func ensurePrefCapacity(_ ride: Int) {
        let need = ride + 1
        while preferenceWeights.count < need { preferenceWeights.append(1) }
        while preferenceLevels.count < need { preferenceLevels.append(.medium) }
        while preferenceFine.count < need { preferenceFine.append(nil) }
    }

    enum CodingKeys: String, CodingKey {
        case preferenceWeights, preferenceLevels, preferenceFine
        case mustDos, history, location, leaveHour, arrivalHour
    }

    init(
        preferenceWeights: [Double],
        preferenceLevels: [PriorityLevel],
        preferenceFine: [Double?],
        mustDos: [Int],
        history: [Int],
        location: String,
        leaveHour: Double,
        arrivalHour: Double
    ) {
        self.preferenceWeights = preferenceWeights
        self.preferenceLevels = preferenceLevels
        self.preferenceFine = preferenceFine
        self.mustDos = mustDos
        self.history = history
        self.location = location
        self.leaveHour = leaveHour
        self.arrivalHour = arrivalHour
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        preferenceWeights = try c.decode([Double].self, forKey: .preferenceWeights)
        mustDos = try c.decode([Int].self, forKey: .mustDos)
        history = try c.decode([Int].self, forKey: .history)
        location = try c.decode(String.self, forKey: .location)
        leaveHour = try c.decode(Double.self, forKey: .leaveHour)
        arrivalHour = try c.decode(Double.self, forKey: .arrivalHour)
        let n = preferenceWeights.count
        if let levels = try c.decodeIfPresent([PriorityLevel].self, forKey: .preferenceLevels), !levels.isEmpty {
            preferenceLevels = Self.pad(levels, count: n, fill: .medium)
        } else {
            preferenceLevels = preferenceWeights.map { PriorityLevel.from(weight: $0) }
        }
        if let fine = try c.decodeIfPresent([Double?].self, forKey: .preferenceFine) {
            preferenceFine = Self.pad(fine, count: n, fill: nil)
        } else {
            preferenceFine = Array(repeating: nil, count: n)
        }
    }

    func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(preferenceWeights, forKey: .preferenceWeights)
        try c.encode(preferenceLevels, forKey: .preferenceLevels)
        try c.encode(preferenceFine, forKey: .preferenceFine)
        try c.encode(mustDos, forKey: .mustDos)
        try c.encode(history, forKey: .history)
        try c.encode(location, forKey: .location)
        try c.encode(leaveHour, forKey: .leaveHour)
        try c.encode(arrivalHour, forKey: .arrivalHour)
    }

    private static func pad<T>(_ arr: [T], count: Int, fill: T) -> [T] {
        var out = Array(arr.prefix(count))
        while out.count < count { out.append(fill) }
        return out
    }
}

private extension Array {
    subscript(safe index: Int) -> Element? {
        indices.contains(index) ? self[index] : nil
    }
}
