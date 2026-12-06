import Charts
import SwiftUI

private let forecastCloseButtonSize: CGFloat = 44

struct ForecastRideDetail: View {
    private struct Point: Identifiable {
        let tick: Int
        let reading: ForecastReading
        let segment: Int
        var id: Int { tick }
        var date: Date { Date(timeIntervalSince1970: TimeInterval(tick)) }
    }

    let ride: ForecastRide
    let park: ForecastPark
    let data: ForecastMapData?
    let selectedTime: Int?
    var preferForecast = false
    let now: Int
    let selectTime: (Int) -> Void
    var chartHeight: CGFloat = 235
    var popupWidth: CGFloat?
    var dismiss: (() -> Void)?
    var editPriority: (() -> Void)?
    var glassColorScheme: ColorScheme?
    @Environment(\.accessibilityReduceTransparency) private var reduceTransparency

    @ViewBuilder
    var body: some View {
        let recorded = points(data?.day?.snapshots ?? [], include: { $0.timestamp <= now && $0.source == "observed" })
        let expected = (data?.forecast?.snapshots ?? []).filter { frame in
            frame.timestamp > now || data?.rideReading(ride.id, at: frame.timestamp, now: now,
                                                       preferForecast: preferForecast && frame.timestamp == selectedTime)?.source == .forecast
        }
        let forecast = points(expected)
        let range = points(expected, readingFilter: { $0.p10 != nil && $0.p90 != nil })
        let shape = RoundedRectangle(cornerRadius: 18)
        let panel = VStack(alignment: .leading, spacing: 8) {
            header
            if !recorded.isEmpty || !forecast.isEmpty {
                chart(recorded: recorded, forecast: forecast, range: range)
                legend(recorded: !recorded.isEmpty, forecast: !forecast.isEmpty)
            } else {
                Text("A wait chart isn’t available for this attraction today.")
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
            }
            if let editPriority {
                Divider()
                Button(action: editPriority) {
                    Label("Edit ride priority", systemImage: "star")
                        .font(.subheadline.weight(.semibold))
                        .frame(maxWidth: .infinity, minHeight: 44, alignment: .leading)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .foregroundStyle(Color.accentColor)
                .accessibilityIdentifier("map-edit-ride-priority")
            }
        }
        .padding(dismiss == nil ? 16 : 12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .fixedSize(horizontal: false, vertical: true)

        if #available(iOS 26.0, *), let glassColorScheme, !reduceTransparency {
            panel.glassEffect(.regular, in: shape)
                .environment(\.colorScheme, glassColorScheme)
        } else {
            panel.background(Color(.secondarySystemGroupedBackground), in: shape)
        }
    }

    private var header: some View {
        HStack(spacing: 8) {
            if let popupWidth {
                ForecastPopupTitle(name: ride.name, popupWidth: popupWidth)
                    .id(ride.name)
            } else {
                Text(ride.name)
                    .font(.headline)
                    .accessibilityAddTraits(.isHeader)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 0)
            if let value = data?.rideReading(ride.id, at: selectedTime, now: now, preferForecast: preferForecast) {
                WaitBadge(reading: value.reading, source: value.source, compact: false)
                    .accessibilityLabel("\(value.reading.label), \(value.source.label)")
                    .accessibilityIdentifier("forecast-wait-value")
            } else {
                Text("No wait reported")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.trailing)
                    .accessibilityIdentifier("forecast-wait-value")
            }
            if let dismiss {
                Button(action: dismiss) {
                    Image(systemName: "xmark")
                        .font(.subheadline.weight(.semibold))
                        .foregroundStyle(.secondary)
                        .frame(width: 30, height: 30)
                        .background(.thinMaterial, in: Circle())
                        .frame(width: forecastCloseButtonSize, height: forecastCloseButtonSize)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel("Close forecast")
                .accessibilityAction(.escape, dismiss)
            }
        }
    }

    private func chart(recorded: [Point], forecast: [Point], range: [Point]) -> some View {
        let axisTicks = data?.day?.timeline ?? []
        let first = axisTicks.first ?? recorded.first?.tick ?? forecast.first?.tick ?? now
        let last = max(axisTicks.last ?? max(recorded.last?.tick ?? first, forecast.last?.tick ?? first), first + 300)
        let start = Date(timeIntervalSince1970: TimeInterval(first))
        let end = Date(timeIntervalSince1970: TimeInterval(last))
        let selection = Date(timeIntervalSince1970: TimeInterval(selectedTime ?? now))
        let peakWait = (recorded + forecast).compactMap { $0.reading.wait?.chartMinutes }.max() ?? 0
        let peakRange = range.compactMap { $0.reading.p90?.chartMinutes }.max() ?? 0
        let upperWait = Double((max(peakWait, peakRange, 0) / 10 + 1) * 10)
        let domain = first...last
        let plot = WaitChartPlot(
            domain: domain, upperWait: upperWait,
            recorded: recorded.compactMap { point in
                point.reading.wait.map { (point.tick, $0.chartMinutes, $0.chartMinutes) }
            },
            forecast: forecast.compactMap { point in
                point.reading.wait.map { (point.tick, $0.chartMinutes, $0.chartMinutes) }
            },
            range: range.compactMap { point in
                guard let low = point.reading.p10, let high = point.reading.p90 else { return nil }
                return (point.tick, low.chartMinutes, high.chartMinutes)
            }
        )
        return Chart {
            // Keep the real samples in Charts for accessibility and draw the
            // transition independently of Charts' automatic path animation.
            ForEach(range) { point in
                if let low = point.reading.p10, let high = point.reading.p90 {
                    AreaMark(x: .value(String(localized: "Time"), point.date), yStart: .value(String(localized: "10th percentile"), low.chartMinutes),
                             yEnd: .value(String(localized: "90th percentile"), high.chartMinutes), series: .value(String(localized: "Segment"), point.segment))
                        .foregroundStyle(Color.clear)
                }
            }
            ForEach(recorded) { point in
                if let wait = point.reading.wait {
                    LineMark(x: .value(String(localized: "Time"), point.date), y: .value(String(localized: "Recorded wait"), wait.chartMinutes),
                             series: .value(String(localized: "Series"), "recorded-\(point.segment)"))
                        .foregroundStyle(Color.clear)
                    PointMark(x: .value(String(localized: "Time"), point.date), y: .value(String(localized: "Recorded wait"), wait.chartMinutes))
                        .foregroundStyle(Color.clear)
                }
            }
            ForEach(forecast) { point in
                if let wait = point.reading.wait {
                    LineMark(x: .value(String(localized: "Time"), point.date), y: .value(String(localized: "Forecast"), wait.chartMinutes),
                             series: .value(String(localized: "Series"), "forecast-\(point.segment)"))
                        .foregroundStyle(Color.clear)
                }
            }
            if (start...end).contains(selection) {
                RuleMark(x: .value(String(localized: "Selected time"), selection))
                    .lineStyle(StrokeStyle(lineWidth: 1, dash: [3, 3]))
                    .foregroundStyle(Color.secondary.opacity(0.7))
            }
        }
        .chartXScale(domain: start...end, range: .plotDimension(padding: 0))
        .chartYScale(domain: 0...upperWait, range: .plotDimension(padding: 0))
        .chartXAxis {
            AxisMarks(values: .automatic(desiredCount: 4)) { axis in
                AxisTick()
                AxisValueLabel {
                    if let date = axis.as(Date.self) { Text(park.clock(Int(date.timeIntervalSince1970))) }
                }
            }
        }
        .chartYAxis {
            AxisMarks(position: .leading, values: .automatic(desiredCount: 5)) { axis in
                AxisGridLine()
                AxisValueLabel {
                    if let minutes = axis.as(Double.self) {
                        Text(minutes, format: .number)
                            .monospacedDigit()
                            .frame(minWidth: 24, alignment: .trailing)
                    }
                }
            }
        }
        .chartBackground { proxy in
            GeometryReader { geometry in
                if let plotFrame = proxy.plotFrame {
                    let frame = geometry[plotFrame]
                    WaitChartDrawing(target: plot)
                        .id(domain)
                        .frame(width: frame.width, height: frame.height)
                        .position(x: frame.midX, y: frame.midY)
                }
            }
            .allowsHitTesting(false)
            .accessibilityHidden(true)
        }
        .chartXSelection(value: Binding(
            get: { selection },
            set: { date in
                if let date { selectTime(Int((date.timeIntervalSince1970 / 300).rounded()) * 300) }
            }
        ))
        .frame(height: chartHeight)
        .accessibilityValue(park.clock(selectedTime ?? now))
        .accessibilityIdentifier("ride-wait-chart")
        .transaction { $0.animation = nil }
    }

    private func legend(recorded: Bool, forecast: Bool) -> some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 15) { seriesLabels(recorded: recorded, forecast: forecast) }
            VStack(alignment: .leading, spacing: 6) { seriesLabels(recorded: recorded, forecast: forecast) }
        }
        .font(.footnote)
    }

    @ViewBuilder
    private func seriesLabels(recorded: Bool, forecast: Bool) -> some View {
        if recorded { Label("Recorded waits", systemImage: "line.diagonal").foregroundStyle(Color.accentColor) }
        if forecast { Label("Forecast", systemImage: "waveform.path").foregroundStyle(Color.indigo) }
    }

    private func points(_ frames: [ForecastFrame], include: (ForecastFrame) -> Bool = { _ in true },
                        readingFilter: (ForecastReading) -> Bool = { _ in true }) -> [Point] {
        var last: Int?
        var segment = 0
        return frames.compactMap { frame in
            guard include(frame), let reading = frame.reading(ride.id), reading.wait != nil, readingFilter(reading) else { return nil }
            if let last, frame.timestamp - last != 300 { segment += 1 }
            last = frame.timestamp
            return Point(tick: frame.timestamp, reading: reading, segment: segment)
        }
    }

}

private struct ForecastPopupTitle: View {
    let name: String
    let popupWidth: CGFloat
    @Environment(\.self) private var environment

    var body: some View {
        Text(name)
            .font(.headline)
            .foregroundColor(Color(Color.primary.resolve(in: environment)))
            .multilineTextAlignment(.leading)
            .fixedSize(horizontal: false, vertical: true)
            .opacity(0)
            .frame(minHeight: forecastCloseButtonSize)
            .overlayPreferenceValue(Text.LayoutKey.self) { layouts in
                GeometryReader { geometry in
                    if let title = layouts.first {
                        ForecastTitleDrawing(layout: title.layout, origin: geometry[title.origin],
                                             size: geometry.size, popupWidth: popupWidth)
                    }
                }
                .allowsHitTesting(false)
            }
            .accessibilityElement(children: .ignore)
            .accessibilityLabel(name)
            .accessibilityAddTraits(.isHeader)
    }
}

private struct ForecastTitleDrawing: View {
    private struct GlyphID: Hashable {
        let characters: [Text.Layout.CharacterIndex]
        let occurrence: Int
    }

    private struct Glyph {
        let id: GlyphID
        let slice: Text.Layout.RunSlice
        let position: CGPoint
    }

    private struct Positions: Equatable {
        let size: CGSize
        let popupWidth: CGFloat
        let glyphs: [GlyphID: CGPoint]
    }

    private struct Movement {
        static let duration = 0.42
        let start: Date
        let source: [GlyphID: CGPoint]
        let bounds: CGRect
        let sourceScale: CGFloat

        func progress(at date: Date) -> CGFloat {
            min(1, max(0, date.timeIntervalSince(start) / Self.duration))
        }

        func scale(at progress: CGFloat) -> CGFloat {
            sourceScale + (1 - sourceScale) * eased(progress)
        }

        func position(of id: GlyphID, toward destination: CGPoint, progress: CGFloat) -> CGPoint {
            guard let point = source[id] else { return destination }
            let dx = destination.x - point.x
            let dy = destination.y - point.y
            let crossesLine = abs(dx) > 24 && abs(dy) > 1
            let early = eased(progress / 0.65)
            let late = eased((progress - 0.35) / 0.65)
            // Leave the current line before moving left, and move right before joining the line above.
            let horizontal = crossesLine ? (dy < 0 ? early : late) : eased(progress)
            let vertical = crossesLine ? (dy < 0 ? late : early) : eased(progress)
            return CGPoint(x: point.x + dx * horizontal, y: point.y + dy * vertical)
        }

        private func eased(_ progress: CGFloat) -> CGFloat {
            let value = min(1, max(0, progress))
            return value * value * (3 - 2 * value)
        }
    }

    let layout: Text.Layout
    let origin: CGPoint
    let size: CGSize
    let popupWidth: CGFloat
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.layoutDirection) private var direction
    @State private var settled: Positions?
    @State private var movement: Movement?

    var body: some View {
        let glyphs = laidOutGlyphs()
        let destination = Positions(size: size, popupWidth: popupWidth,
                                    glyphs: Dictionary(uniqueKeysWithValues: glyphs.map { ($0.id, $0.position) }))
        let current = reduceMotion ? destination : settled ?? destination
        let animation = reduceMotion ? nil : movement
        let projection = projection(from: current, to: destination)
        let previousBounds = animation?.bounds ?? CGRect(origin: .zero, size: current.size)
        let bounds = CGRect(origin: .zero, size: size)
            .union(previousBounds.applying(projection)).insetBy(dx: -2, dy: -2)

        TimelineView(.animation(paused: animation == nil)) { timeline in
            let progress = animation?.progress(at: timeline.date) ?? 1
            let scale = (animation?.scale(at: progress) ?? 1) * projection.a
            Canvas { context, _ in
                for glyph in glyphs {
                    var drawing = context
                    var position = glyph.position
                    if let previous = current.glyphs[glyph.id] {
                        let point = animation?.position(of: glyph.id, toward: previous, progress: progress) ?? previous
                        position = point.applying(projection)
                    }
                    drawing.translateBy(x: position.x - bounds.minX, y: position.y - bounds.minY)
                    drawing.scaleBy(x: scale, y: 1)
                    drawing.translateBy(x: origin.x - glyph.position.x, y: origin.y - glyph.position.y)
                    drawing.draw(glyph.slice, options: .disablesSubpixelQuantization)
                }
            }
        }
        .frame(width: bounds.width, height: bounds.height)
        .position(x: bounds.midX, y: bounds.midY)
        .onChange(of: destination, initial: true) { updateLayout(destination) }
        .task(id: movement?.start) {
            guard let start = movement?.start else { return }
            try? await Task.sleep(for: .seconds(Movement.duration))
            if !Task.isCancelled, movement?.start == start { movement = nil }
        }
    }

    private func laidOutGlyphs() -> [Glyph] {
        var occurrences: [[Text.Layout.CharacterIndex]: Int] = [:]
        return layout.flatMap { line in
            line.flatMap { run in
                run.indices.map { index in
                    let slice = Text.Layout.RunSlice(run: run, indices: index..<(index + 1))
                    let characters = slice.characterIndices
                    let occurrence = occurrences[characters, default: 0]
                    occurrences[characters] = occurrence + 1
                    let rect = slice.typographicBounds.rect
                    return Glyph(id: GlyphID(characters: characters, occurrence: occurrence), slice: slice,
                                 position: CGPoint(x: origin.x + rect.minX, y: origin.y + rect.minY))
                }
            }
        }
    }

    private func updateLayout(_ destination: Positions) {
        defer { settled = destination }
        guard !reduceMotion, let settled else {
            movement = nil
            return
        }
        let now = Date()
        let progress = movement?.progress(at: now) ?? 1
        let projection = projection(from: settled, to: destination)
        let sourceScale = (movement?.scale(at: progress) ?? 1) * projection.a
        // Retarget from the current glyph positions if the user reverses the resize.
        let source = Dictionary(uniqueKeysWithValues: settled.glyphs.map { id, position in
            let point = movement?.position(of: id, toward: position, progress: progress) ?? position
            return (id, point.applying(projection))
        })
        let moves = destination.glyphs.contains { id, point in
            source[id].map { hypot(point.x - $0.x, point.y - $0.y) > 0.5 } ?? false
        }
        let bounds = movement?.bounds.union(CGRect(origin: .zero, size: settled.size))
            ?? CGRect(origin: .zero, size: settled.size)
        movement = moves || abs(sourceScale - 1) > 0.005
            ? Movement(start: now, source: source, bounds: bounds.applying(projection), sourceScale: sourceScale)
            : nil
    }

    private func projection(from previous: Positions, to current: Positions) -> CGAffineTransform {
        // Express the old glyphs in the destination card's coordinates before its layer scales from the old width.
        let scale = previous.popupWidth > 0 && current.popupWidth > 0 ? current.popupWidth / previous.popupWidth : 1
        let x = direction == .rightToLeft ? current.size.width - previous.size.width * scale : 0
        return CGAffineTransform(a: scale, b: 0, c: 0, d: 1, tx: x, ty: (current.size.height - previous.size.height) / 2)
    }
}

private struct WaitChartPlot: Equatable {
    typealias Sample = (tick: Int, low: Int, high: Int)

    let recorded: Trace
    let forecast: Trace
    let range: Trace

    init(domain: ClosedRange<Int>, upperWait: Double, recorded: [Sample], forecast: [Sample], range: [Sample]) {
        self.init(
            recorded: Trace(recorded, domain: domain, upperWait: upperWait),
            forecast: Trace(forecast, domain: domain, upperWait: upperWait),
            range: Trace(range, domain: domain, upperWait: upperWait)
        )
    }

    private init(recorded: Trace, forecast: Trace, range: Trace) {
        self.recorded = recorded
        self.forecast = forecast
        self.range = range
    }

    func interpolated(to target: Self, progress: Double) -> Self {
        Self(recorded: recorded.interpolated(to: target.recorded, progress: progress),
             forecast: forecast.interpolated(to: target.forecast, progress: progress),
             range: range.interpolated(to: target.range, progress: progress))
    }

    struct Trace: Equatable {
        private struct Vertex: Equatable {
            let x: Double
            let low: Double
            let high: Double
            let opacity: Double

            func withOpacity(_ opacity: Double) -> Self {
                Self(x: x, low: low, high: high, opacity: opacity)
            }

            func interpolated(to target: Self, progress: Double) -> Self {
                Self(x: x, low: low + (target.low - low) * progress,
                     high: high + (target.high - high) * progress,
                     opacity: opacity + (target.opacity - opacity) * progress)
            }

            func position(in size: CGSize, lower: Bool = false) -> CGPoint {
                CGPoint(x: x * size.width, y: (1 - (lower ? low : high)) * size.height)
            }
        }

        private struct Run {
            var lastTick: Int
            var vertices: [Vertex]
            let opacity: Double
        }

        // All samples are five-minute buckets. An edge exists only between
        // consecutive buckets with data, independently of the dot at either end.
        private static let interval = 300
        private let vertices: [Int: Vertex]
        private let edges: [Int: Double]

        init(_ samples: [Sample], domain: ClosedRange<Int>, upperWait: Double) {
            let width = Double(domain.upperBound - domain.lowerBound)
            let vertices = Dictionary(samples.map { sample in
                (sample.tick, Vertex(x: Double(sample.tick - domain.lowerBound) / width,
                                     low: Double(sample.low) / upperWait, high: Double(sample.high) / upperWait, opacity: 1))
            }, uniquingKeysWith: { first, _ in first })
            self.vertices = vertices
            edges = Dictionary(uniqueKeysWithValues: vertices.keys.compactMap { tick in
                vertices[tick + Self.interval].map { _ in (tick, 1) }
            })
        }

        private init(vertices: [Int: Vertex], edges: [Int: Double]) {
            self.vertices = vertices
            self.edges = edges
        }

        func interpolated(to target: Self, progress: Double) -> Self {
            guard progress > 0 else { return self }
            guard progress < 1 else { return target }

            var vertices = self.vertices.mapValues { $0.withOpacity($0.opacity * (1 - progress)) }
            for (tick, end) in target.vertices {
                let start = self.vertices[tick] ?? end.withOpacity(0)
                vertices[tick] = start.interpolated(to: end, progress: progress)
            }
            var edges = self.edges.mapValues { $0 * (1 - progress) }
            for (tick, opacity) in target.edges {
                let start = self.edges[tick] ?? 0
                edges[tick] = start + (opacity - start) * progress
            }
            return Self(vertices: vertices, edges: edges)
        }

        private func runs() -> [Run] {
            var runs: [Run] = []
            for tick in edges.keys.sorted() {
                let next = tick + Self.interval
                guard let opacity = edges[tick], opacity > 0,
                      let start = vertices[tick], let end = vertices[next] else { continue }
                if let last = runs.indices.last, runs[last].lastTick == tick, runs[last].opacity == opacity {
                    runs[last].vertices.append(end)
                    runs[last].lastTick = next
                } else {
                    runs.append(Run(lastTick: next, vertices: [start, end], opacity: opacity))
                }
            }
            return runs
        }

        func drawBand(in context: GraphicsContext, size: CGSize) {
            for run in runs() {
                let upper = run.vertices.map { $0.position(in: size) }
                let lower = run.vertices.reversed().map { $0.position(in: size, lower: true) }
                var path = Path()
                path.addLines(upper + lower)
                path.closeSubpath()
                context.fill(path, with: .color(.indigo.opacity(0.16 * run.opacity)))
            }
        }

        func drawLine(in context: GraphicsContext, size: CGSize, color: Color, dash: [CGFloat] = []) {
            var previousEnd: CGPoint?
            var dashPhase: CGFloat = 0
            for run in runs() {
                let points = run.vertices.map { $0.position(in: size) }
                if points.first != previousEnd { dashPhase = 0 }
                var path = Path()
                path.addLines(points)
                context.stroke(path, with: .color(color.opacity(run.opacity)),
                               style: StrokeStyle(lineWidth: 2.3, lineJoin: .round, dash: dash, dashPhase: dashPhase))
                if !dash.isEmpty {
                    for (a, b) in zip(points, points.dropFirst()) {
                        dashPhase += hypot(b.x - a.x, b.y - a.y)
                    }
                }
                previousEnd = points.last
            }
        }

        func drawDots(in context: GraphicsContext, size: CGSize, color: Color) {
            let radius = sqrt(9 / CGFloat.pi)
            for vertex in vertices.values where vertex.opacity > 0 {
                let position = vertex.position(in: size)
                let dot = CGRect(x: position.x - radius, y: position.y - radius, width: 2 * radius, height: 2 * radius)
                context.fill(Path(ellipseIn: dot), with: .color(color.opacity(vertex.opacity)))
            }
        }
    }
}

private struct WaitChartDrawing: View {
    private struct Transition {
        static let duration = 0.34
        let start: Date
        let source: WaitChartPlot
        let target: WaitChartPlot

        func frame(at date: Date) -> WaitChartPlot {
            let progress = min(1, max(0, date.timeIntervalSince(start) / Self.duration))
            let eased = progress * progress * (3 - 2 * progress)
            return source.interpolated(to: target, progress: eased)
        }
    }

    let target: WaitChartPlot
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var settled: WaitChartPlot
    @State private var transition: Transition?

    init(target: WaitChartPlot) {
        self.target = target
        _settled = State(initialValue: target)
    }

    var body: some View {
        TimelineView(.animation(paused: transition == nil || reduceMotion)) { timeline in
            let frame = reduceMotion ? target : transition?.frame(at: timeline.date) ?? settled
            Canvas { context, size in
                frame.range.drawBand(in: context, size: size)
                frame.recorded.drawLine(in: context, size: size, color: .accentColor)
                frame.recorded.drawDots(in: context, size: size, color: .accentColor)
                frame.forecast.drawLine(in: context, size: size, color: .indigo, dash: [5, 3])
            }
        }
        .onChange(of: target) { _, next in
            let now = Date()
            let source = transition?.frame(at: now) ?? settled
            transition = reduceMotion ? nil : Transition(start: now, source: source, target: next)
            settled = next
        }
        .task(id: transition?.start) {
            guard let start = transition?.start else { return }
            try? await Task.sleep(for: .seconds(Transition.duration))
            if !Task.isCancelled, transition?.start == start { transition = nil }
        }
    }
}

enum WaitPalette {
    private static let stops: [(minutes: Int, red: Double, green: Double, blue: Double)] = [
        (0, 0.13, 0.63, 0.38),
        (20, 0.49, 0.64, 0.16),
        (40, 0.89, 0.53, 0.09),
        (75, 0.83, 0.27, 0.22),
        (119, 0.69, 0.13, 0.19),
        (120, 0.57, 0.28, 0.79),
    ]

    static func color(_ minutes: Int) -> Color {
        let lower = stops.last { $0.minutes <= minutes } ?? stops[0]
        let upper = stops.first { $0.minutes > minutes } ?? lower
        let fraction = Double(minutes - lower.minutes) / Double(max(1, upper.minutes - lower.minutes))
        let blend = min(max(fraction, 0), 1)
        return Color(red: lower.red + (upper.red - lower.red) * blend,
                     green: lower.green + (upper.green - lower.green) * blend,
                     blue: lower.blue + (upper.blue - lower.blue) * blend)
    }
}

struct WaitBadge: View {
    let reading: ForecastReading
    let source: WaitSource
    let compact: Bool

    var body: some View {
        let color = reading.wait.map { WaitPalette.color($0.chartMinutes) } ?? .secondary
        let text = compact ? reading.wait.map {
            $0.numericMinutes?.formatted() ?? String(localized: "300+")
        } ?? reading.label : reading.label
        Group {
            if compact && reading.wait == nil {
                Label(reading.label, systemImage: statusIcon)
                    .labelStyle(.iconOnly)
                    .font(.caption2.weight(.semibold))
                    .foregroundStyle(.secondary)
            } else {
                HStack(spacing: compact ? 3 : 5) {
                    Circle().fill(color).frame(width: compact ? 5 : 7, height: compact ? 5 : 7)
                        .accessibilityHidden(true)
                    Text(text)
                        .font((compact ? Font.caption2 : .caption).weight(.semibold).monospacedDigit())
                        .lineLimit(1)
                }
            }
        }
        .foregroundStyle(.primary)
        .padding(.horizontal, compact ? 6 : 8)
        .padding(.vertical, 4)
        .background(.regularMaterial, in: Capsule())
        .overlay {
            Capsule().strokeBorder(source.isForecast ? Color.indigo : color.opacity(0.85),
                                   style: StrokeStyle(lineWidth: 1.1, dash: source.isForecast ? [3, 2] : []))
        }
    }

    private var statusIcon: String {
        switch reading.status {
        case "CLOSED": "xmark"
        case "REFURBISHMENT": "wrench"
        case "DOWN": "pause.fill"
        default: "questionmark"
        }
    }
}
