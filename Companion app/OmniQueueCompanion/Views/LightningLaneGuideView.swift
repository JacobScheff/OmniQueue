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
        return List {
            Section {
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
                .padding(.vertical, 5)
            }
            if attractions.isEmpty {
                ContentUnavailableView.search(text: query)
            } else {
                ForEach(LightningLaneGuide.Pass.allCases) { pass in
                    let rides = attractions.filter { $0.pass == pass }
                    if !rides.isEmpty {
                        Section(pass.rawValue) {
                            ForEach(rides) { ride in
                                LightningLaneDropRow(ride: ride)
                            }
                        }
                    }
                }
            }
            if !attractions.isEmpty {
                Section("About the drop times") {
                    Text("TouringPlans tracks recurring availability. Drops can vary with crowds, ride operations, and park hours. The published data gives the observed minutes without reservation counts or daily success rates.")
                    Text("Sources checked \(LightningLaneGuide.checkedOn)")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                    ForEach(guide.sources + [LightningLaneGuide.methodology]) { source in
                        DropSourceLink(source: source)
                    }
                }
            }
        }
        .listStyle(.insetGrouped)
        .accessibilityIdentifier("lightning-lane-guide")
    }
}

private struct LightningLaneDropRow: View {
    let ride: LightningLaneGuide.Attraction
    @ScaledMetric(relativeTo: .subheadline) private var timeWidth = 85.0

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if ride.windows.contains(where: { $0.interval != nil }) {
                DisclosureGroup {
                    ForEach(ride.windows.indices, id: \.self) { index in
                        let window = ride.windows[index]
                        if window.interval != nil {
                            timeGrid(window.timeLabels).padding(.top, 8)
                        }
                    }
                } label: {
                    summary
                }
                .accessibilityHint("Expand to see each drop time")
            } else {
                summary
            }
            if let note = ride.note {
                Text(note).font(.footnote).foregroundStyle(.secondary)
            }
            ForEach(ride.sources) { source in
                DropSourceLink(source: source)
                    .font(.footnote)
                    .buttonStyle(.borderless)
            }
        }
        .padding(.vertical, 4)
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
