import Charts
import SwiftUI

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
    let now: Int
    let selectTime: (Int) -> Void
    var chartHeight: CGFloat = 235
    var dismiss: (() -> Void)?
    var editPriority: (() -> Void)?

    var body: some View {
        let recorded = points(data?.day?.snapshots ?? [], include: { $0.timestamp <= now && $0.source == "observed" })
        let expected = (data?.forecast?.snapshots ?? []).filter {
            $0.timestamp > now || data?.rideReading(ride.id, at: $0.timestamp, now: now)?.source == .forecast
        }
        let forecast = points(expected)
        let range = points(expected, readingFilter: { $0.p10 != nil && $0.p90 != nil })
        VStack(alignment: .leading, spacing: 8) {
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
        .background(Color(.secondarySystemGroupedBackground), in: .rect(cornerRadius: 18))
    }

    private var header: some View {
        HStack(spacing: 8) {
            Text(ride.name)
                .font(.headline)
                .accessibilityAddTraits(.isHeader)
                .fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 0)
            if let value = data?.rideReading(ride.id, at: selectedTime, now: now) {
                WaitBadge(reading: value.reading, source: value.source, compact: false)
                    .accessibilityLabel("\(value.reading.label), \(value.source.rawValue)")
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
                        .frame(width: 44, height: 44)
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
        return Chart {
            ForEach(range) { point in
                if let low = point.reading.p10, let high = point.reading.p90 {
                    AreaMark(x: .value("Time", point.date), yStart: .value("10th percentile", low.chartMinutes),
                             yEnd: .value("90th percentile", high.chartMinutes), series: .value("Segment", point.segment))
                        .interpolationMethod(.monotone)
                        .foregroundStyle(Color.indigo.opacity(0.16))
                }
            }
            ForEach(recorded) { point in
                if let wait = point.reading.wait {
                    LineMark(x: .value("Time", point.date), y: .value("Recorded wait", wait.chartMinutes),
                             series: .value("Series", "Recorded \(point.segment)"))
                        .foregroundStyle(Color.accentColor)
                        .lineStyle(StrokeStyle(lineWidth: 2.3, lineJoin: .round))
                    PointMark(x: .value("Time", point.date), y: .value("Recorded wait", wait.chartMinutes))
                        .foregroundStyle(Color.accentColor)
                        .symbolSize(9)
                }
            }
            ForEach(forecast) { point in
                if let wait = point.reading.wait {
                    LineMark(x: .value("Time", point.date), y: .value("Forecast", wait.chartMinutes),
                             series: .value("Series", "Forecast \(point.segment)"))
                        .foregroundStyle(Color.indigo)
                        .lineStyle(StrokeStyle(lineWidth: 2.3, dash: [5, 3]))
                }
            }
            if (start...end).contains(selection) {
                RuleMark(x: .value("Selected time", selection))
                    .lineStyle(StrokeStyle(lineWidth: 1, dash: [3, 3]))
                    .foregroundStyle(Color.secondary.opacity(0.7))
            }
        }
        .chartXScale(domain: start...end)
        .chartXAxis {
            AxisMarks(values: .automatic(desiredCount: 4)) { axis in
                AxisTick()
                AxisValueLabel {
                    if let date = axis.as(Date.self) { Text(park.clock(Int(date.timeIntervalSince1970))) }
                }
            }
        }
        .chartYAxis {
            AxisMarks(position: .leading, values: .automatic(desiredCount: 5)) {
                AxisGridLine()
                AxisValueLabel()
            }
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
        let text = compact ? reading.wait.map { $0.numericMinutes.map(String.init) ?? "300+" } ?? reading.label : reading.label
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

struct WaitScale: View {
    var body: some View {
        HStack(spacing: 6) {
            ForEach([5, 30, 60, 120], id: \.self) { minutes in
                HStack(spacing: 3) {
                    Circle().fill(WaitPalette.color(minutes)).frame(width: 6, height: 6)
                    Text("\(minutes)\(minutes == 120 ? "+" : "")")
                }
            }
            Text("min")
        }
        .font(.caption2.monospacedDigit())
        .foregroundStyle(.secondary)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Wait color scale: short waits in green, long waits in red, 120 minutes or more in purple")
    }
}
