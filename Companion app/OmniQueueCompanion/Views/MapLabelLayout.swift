import CoreGraphics

/// All geometry is in screen points. Frames are centered on the projected map coordinates.
enum MapLabelLayout {
    enum Placement: Hashable {
        case park
        case attraction(latitude: Double, longitude: Double)
        case fixed
    }

    struct Item {
        let id: String
        let frame: CGRect
        let placement: Placement
    }

    private static let gap: CGFloat = 3

    static func frames(for items: [Item]) -> [String: CGRect] {
        let items = items.sorted { $0.id < $1.id }
        var frames = items.map { $0.frame.insetBy(dx: -gap / 2, dy: -gap / 2) }
        let groups = Dictionary(grouping: items.indices, by: { items[$0].placement })
        separateParks(groups[.park] ?? [], frames: &frames)
        for (placement, indices) in groups {
            guard case .attraction = placement, indices.count > 1 else { continue }
            // Center a single row on the shared geographic coordinate.
            let rowWidth = indices.reduce(CGFloat.zero) { $0 + frames[$1].width }
            var x = frames[indices[0]].midX - rowWidth / 2
            for index in indices {
                frames[index].origin.x = x
                x += frames[index].width
            }
        }
        return Dictionary(uniqueKeysWithValues: items.indices.map { i in
            (items[i].id, frames[i].insetBy(dx: gap / 2, dy: gap / 2))
        })
    }

    /// Only parks in the same geographic area should share a zoom target.
    static func crowdedParks(_ parks: [Item], maximumOffset: CGFloat,
                             neighbors: (String, String) -> Bool) -> [[String]] {
        let parks = parks.sorted { $0.id < $1.id }
        var frames = parks.map { $0.frame.insetBy(dx: -gap / 2, dy: -gap / 2) }
        let groups = separateParks(Array(parks.indices), frames: &frames) { a, b in
            neighbors(parks[a].id, parks[b].id)
        }
        return groups.compactMap { group in
            guard group.members.count > 1, group.members.contains(where: { i in
                hypot(frames[i].midX - parks[i].frame.midX, frames[i].midY - parks[i].frame.midY) > maximumOffset
            }) else { return nil }
            return group.members.map { parks[$0].id }.sorted()
        }
    }

    private struct ParkGroup {
        var members: [Int]
        var center: CGPoint
        var bounds: CGRect
    }

    @discardableResult
    private static func separateParks(_ indices: [Int], frames: inout [CGRect],
                                      neighbors: (Int, Int) -> Bool = { _, _ in true }) -> [ParkGroup] {
        var groups = indices.map { i in
            ParkGroup(members: [i], center: CGPoint(x: frames[i].midX, y: frames[i].midY), bounds: frames[i])
        }
        while groups.count > 1 {
            // Resolve the closest neighbors first, then move their labels together.
            var nearest: (a: Int, b: Int, distance: CGFloat)?
            for a in groups.indices {
                for b in groups.indices where b > a {
                    let first = groups[a], second = groups[b]
                    guard first.bounds.intersects(second.bounds), neighbors(first.members[0], second.members[0]) else { continue }
                    let distance = hypot(second.center.x - first.center.x, second.center.y - first.center.y)
                    guard distance < (nearest?.distance ?? .infinity),
                          first.members.contains(where: { i in
                              second.members.contains { j in
                                  let overlap = frames[i].intersection(frames[j])
                                  return !overlap.isNull && overlap.width > 0 && overlap.height > 0
                              }
                          }) else { continue }
                    nearest = (a, b, distance)
                }
            }
            guard let nearest else { break }
            let a = groups[nearest.a], b = groups[nearest.b]
            let dx = nearest.distance == 0 ? 1 : b.center.x - a.center.x
            let dy = b.center.y - a.center.y
            let xOverlap = dx > 0 ? a.bounds.maxX - b.bounds.minX : b.bounds.maxX - a.bounds.minX
            let yOverlap = dy > 0 ? a.bounds.maxY - b.bounds.minY : b.bounds.maxY - a.bounds.minY
            let scale = min(dx == 0 ? .infinity : xOverlap / abs(dx), dy == 0 ? .infinity : yOverlap / abs(dy))
            var shift = CGPoint(x: scale * dx, y: scale * dy)
            // Stack wide names when following their bearing would push them much farther away.
            if hypot(shift.x, shift.y) > 1.4 * min(xOverlap, yOverlap) {
                shift = xOverlap < yOverlap
                    ? CGPoint(x: dx < 0 ? -xOverlap : xOverlap, y: 0)
                    : CGPoint(x: 0, y: dy < 0 ? -yOverlap : yOverlap)
            }
            let members = a.members + b.members
            let weight = CGFloat(b.members.count) / CGFloat(members.count)
            for i in a.members { frames[i] = frames[i].offsetBy(dx: -weight * shift.x, dy: -weight * shift.y) }
            for i in b.members { frames[i] = frames[i].offsetBy(dx: (1 - weight) * shift.x, dy: (1 - weight) * shift.y) }
            let center = CGPoint(x: a.center.x + weight * (b.center.x - a.center.x),
                                 y: a.center.y + weight * (b.center.y - a.center.y))
            groups[nearest.a] = ParkGroup(members: members, center: center,
                                          bounds: members.reduce(CGRect.null) { $0.union(frames[$1]) })
            groups.remove(at: nearest.b)
        }
        return groups
    }
}
