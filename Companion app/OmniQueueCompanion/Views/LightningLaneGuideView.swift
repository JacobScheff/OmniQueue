import SwiftUI

struct LightningLaneGuideView: View {
    let park: ForecastPark
    let guide: LightningLaneGuide
    @Environment(\.dismiss) private var dismiss
    @State private var query = ""

    private var search: String { query.trimmingCharacters(in: .whitespacesAndNewlines) }

    private var matchingAttractions: [LightningLaneGuide.Attraction] {
        guide.attractions.filter { search.isEmpty || $0.name.localizedCaseInsensitiveContains(search) }
    }

    var body: some View {
        NavigationStack {
            Group {
                if guide.attractions.count > 6 {
                    schedule.searchable(text: $query, placement: .navigationBarDrawer(displayMode: .always),
                                        prompt: "Find an attraction")
                } else {
                    schedule
                }
            }
            .navigationTitle("Lightning Lane Drops")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } } }
        }
        .presentationDragIndicator(.visible)
    }

    private var schedule: some View {
        let attractions = matchingAttractions
        return ScrollViewReader { reader in
            ScrollView {
                VStack(alignment: .leading, spacing: 24) {
                    VStack(alignment: .leading, spacing: 7) {
                        Text(park.name).font(.title2.weight(.semibold)).accessibilityAddTraits(.isHeader)
                        Text(park.timeZone.localizedName(for: .generic, locale: .current) ?? park.timezone)
                            .font(.subheadline.weight(.medium))
                            .foregroundStyle(.secondary)
                        if search.isEmpty {
                            Text("These are the times when additional same-day reservations have appeared.")
                                .font(.subheadline)
                        }
                    }
                    .padding(16)
                    .dropSectionBackground()

                    if attractions.isEmpty {
                        ContentUnavailableView.search(text: query)
                    } else {
                        ForEach(LightningLaneGuide.Pass.allCases) { pass in
                            let rides = attractions.filter { $0.pass == pass }
                            if !rides.isEmpty {
                                dropSection(pass.title) {
                                    ForEach(rides) { ride in
                                        if ride.id != rides.first?.id { Divider().padding(.leading, 16) }
                                        LightningLaneDropRow(ride: ride) { anchor in
                                            reader.scrollTo(ride.id, anchor: anchor)
                                        }
                                    }
                                }
                            }
                        }
                        dropSection("About the drop times") {
                            VStack(alignment: .leading, spacing: 12) {
                                Text("TouringPlans tracks recurring availability. Drops can vary with crowds, ride operations, and park hours. The published data gives the observed minutes without reservation counts or daily success rates.")
                                Divider()
                                Text("Sources checked \(LightningLaneGuide.checkedOn)")
                                    .font(.footnote)
                                    .foregroundStyle(.secondary)
                                ForEach(guide.sources + [LightningLaneGuide.methodology]) { source in
                                    Divider()
                                    DropSourceLink(source: source)
                                }
                            }
                            .padding(16)
                        }
                    }
                }
                .padding(16)
            }
        }
        .background(Color(.systemGroupedBackground))
        .accessibilityIdentifier("lightning-lane-guide")
    }

    private func dropSection<Content: View>(_ title: LocalizedStringResource, @ViewBuilder content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title)
                .font(.subheadline.weight(.semibold))
                .foregroundStyle(.secondary)
                .accessibilityAddTraits(.isHeader)
                .padding(.leading, 16)
            VStack(alignment: .leading, spacing: 0, content: content)
                .dropSectionBackground()
        }
    }
}

private extension View {
    func dropSectionBackground() -> some View {
        frame(maxWidth: .infinity, alignment: .leading)
            .background(Color(.secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 16))
    }
}

private struct LightningLaneDropRow: View {
    let ride: LightningLaneGuide.Attraction
    let reveal: (UnitPoint) -> Void
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.layoutDirection) private var layoutDirection
    @ScaledMetric(relativeTo: .subheadline) private var timeWidth = 85.0
    @State private var isExpanded = false
    @State private var timesHeight: CGFloat = 0
    @State private var revealAnchor: UnitPoint?

    private var motion: Animation? { reduceMotion ? nil : .easeInOut(duration: 0.32) }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if ride.windows.contains(where: { $0.interval != nil }) {
                VStack(alignment: .leading, spacing: 0) {
                    Button {
                        withAnimation(motion) {
                            if !isExpanded, let revealAnchor { reveal(revealAnchor) }
                            isExpanded.toggle()
                        }
                    } label: {
                        HStack {
                            summary
                            Spacer(minLength: 8)
                            Image(systemName: "chevron.forward")
                                .font(.footnote.weight(.semibold))
                                .foregroundStyle(Color.accentColor)
                                .rotationEffect(.degrees(isExpanded ? (layoutDirection == .rightToLeft ? -90 : 90) : 0))
                                .accessibilityHidden(true)
                        }
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityValue(isExpanded ? "Expanded" : "Collapsed")
                    .accessibilityHint(isExpanded ? "Hide individual drop times" : "Show individual drop times")

                    VStack(alignment: .leading, spacing: 8) {
                        ForEach(ride.windows.indices, id: \.self) { index in
                            let window = ride.windows[index]
                            if window.interval != nil { timeGrid(window.timeLabels) }
                        }
                    }
                    .padding(.top, 10)
                    .fixedSize(horizontal: false, vertical: true)
                    .onGeometryChange(for: CGFloat.self, of: { $0.size.height }) { timesHeight = $0 }
                    .frame(height: isExpanded ? timesHeight : 0, alignment: .top)
                    .clipped()
                    .accessibilityHidden(!isExpanded)
                }
            } else {
                summary
            }
            if let note = ride.note {
                Text(note).font(.footnote).foregroundStyle(.secondary)
            }
            ForEach(ride.sources) { source in
                DropSourceLink(source: source).font(.footnote)
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 12)
        // The top edge is a stable scroll target even while the row changes height.
        .overlay(alignment: .top) {
            Color.clear.frame(height: 1).id(ride.id).allowsHitTesting(false).accessibilityHidden(true)
        }
        .onGeometryChange(for: UnitPoint?.self) { geometry in
            guard let viewport = geometry.bounds(of: .scrollView) else { return nil }
            let expandedHeight = geometry.size.height + (isExpanded ? 0 : timesHeight)
            guard expandedHeight > viewport.maxY else { return nil }
            let topSpace = max(0, viewport.height - expandedHeight)
            return UnitPoint(x: 0.5, y: topSpace / max(1, viewport.height - 1))
        } action: { revealAnchor = $0 }
    }

    private var summary: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(ride.name).font(.headline).foregroundStyle(.primary)
            ForEach(ride.windows.indices, id: \.self) { index in
                let window = ride.windows[index]
                if window.interval == nil, window.minutes.count > 4 {
                    timeGrid(window.timeLabels)
                } else {
                    Text(window.summary).font(.subheadline.monospacedDigit()).foregroundStyle(.primary)
                }
                if let crowdLabel = window.crowdLabel {
                    Text(crowdLabel).font(.footnote).foregroundStyle(.secondary)
                }
            }
        }
        .fixedSize(horizontal: false, vertical: true)
    }

    private func timeGrid(_ times: [String]) -> some View {
        LazyVGrid(columns: [GridItem(.adaptive(minimum: timeWidth), alignment: .leading)],
                  alignment: .leading, spacing: 8) {
            ForEach(times, id: \.self) { time in
                Text(time)
                    .font(.subheadline.monospacedDigit())
                    .foregroundStyle(.primary)
            }
        }
    }
}

private struct DropSourceLink: View {
    let source: LightningLaneGuide.Source

    var body: some View {
        Link(destination: source.url) {
            HStack(spacing: 6) {
                Text(source.title)
                Image(systemName: "arrow.up.right")
                    .font(.caption2.weight(.semibold))
                    .accessibilityHidden(true)
            }
        }
    }
}
