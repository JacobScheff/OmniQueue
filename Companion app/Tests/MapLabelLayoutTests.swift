import CoreGraphics

@main
struct MapLabelLayoutTests {
    static func main() {
        let same = MapLabelLayout.Placement.attraction(latitude: 33.8, longitude: -117.9)
        let near = MapLabelLayout.Placement.attraction(latitude: Double(33.8).nextUp, longitude: -117.9)
        let frame = CGRect(x: 90, y: 50, width: 20, height: 20)
        let wider = CGRect(x: 80, y: 50, width: 40, height: 20)
        let badges = [
            MapLabelLayout.Item(id: "ride/a", frame: frame, placement: same),
            MapLabelLayout.Item(id: "ride/b", frame: frame, placement: same),
            MapLabelLayout.Item(id: "stop/1", frame: wider, placement: same),
            MapLabelLayout.Item(id: "ride/c", frame: frame, placement: near),
            MapLabelLayout.Item(id: "exit", frame: frame, placement: .fixed)
        ]
        let result = MapLabelLayout.frames(for: badges)
        precondition(result == MapLabelLayout.frames(for: badges.reversed()))
        let a = result["ride/a"]!, b = result["ride/b"]!, stop = result["stop/1"]!
        precondition(a.maxX < b.minX && b.maxX < stop.minX)
        precondition(a.union(stop).midX == frame.midX && a.midY == frame.midY && stop.midY == frame.midY)
        precondition(result["ride/c"] == frame && result["exit"] == frame)

        let parks = [frame, frame.offsetBy(dx: 2, dy: 4), wider.offsetBy(dx: 0, dy: 12)]
            .enumerated().map { MapLabelLayout.Item(id: String($0), frame: $1, placement: .park) }
        let pair = MapLabelLayout.frames(for: Array(parks.prefix(2)))
        let dx = pair["0"]!.midX - frame.midX, dy = pair["0"]!.midY - frame.midY
        precondition(dx < 0 && dy == 2 * dx)
        let combined = MapLabelLayout.frames(for: parks + badges)
        for (i, park) in parks.enumerated() {
            for other in parks.dropFirst(i + 1) {
                precondition(!combined[park.id]!.intersects(combined[other.id]!))
            }
        }
        precondition(combined["ride/c"] == frame)
        checksParkClusters()
        print("Map label layout tests passed.")
    }
    private static func checksParkClusters() {
        func park(_ id: String, x: CGFloat, y: CGFloat) -> MapLabelLayout.Item {
            .init(id: id, frame: CGRect(x: x, y: y, width: 140, height: 40), placement: .park)
        }
        let close = (0..<7).map { park("park/\($0)", x: CGFloat($0), y: CGFloat($0)) }
        let distant = park("elsewhere", x: 500, y: 0)
        let parks = close + [distant]
        let expected = [close.map(\.id)]
        precondition(MapLabelLayout.crowdedParks(parks, maximumOffset: 12) { _, _ in true } == expected)
        precondition(MapLabelLayout.crowdedParks(parks.reversed(), maximumOffset: 12) { _, _ in true } == expected)

        // A modest sideways collision can stack vertically and keep both names visible.
        let pair = [park("a", x: 0, y: 0), park("b", x: 8, y: 1)]
        precondition(MapLabelLayout.crowdedParks(pair, maximumOffset: 24) { _, _ in true }.isEmpty)
        precondition(MapLabelLayout.crowdedParks(pair, maximumOffset: 8) { _, _ in false }.isEmpty)
        let spread = (0..<7).map { park("park/\($0)", x: CGFloat($0 * 160), y: 0) }
        precondition(MapLabelLayout.crowdedParks(spread, maximumOffset: 5) { _, _ in true }.isEmpty)
    }
}
