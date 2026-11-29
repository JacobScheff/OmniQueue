import SwiftUI

struct PlanView: View {
    @Environment(AppSession.self) private var session
    @State private var focusedStop: RouteStop?

    var body: some View {
        List {
            Section {
                nextStopCard
                    .listRowInsets(EdgeInsets())
                    .listRowBackground(Color.clear)
            }
            if let route = session.recommendation?.route, session.hasLiveWaits, !route.isEmpty {
                Section("Your Route") {
                    ForEach(route) { stop in
                        Button { focusedStop = stop } label: {
                            HStack {
                                VStack(alignment: .leading, spacing: 3) {
                                    Text(stop.slot == 0 ? "Next stop" : "Stop \(stop.slot + 1)")
                                        .font(.caption.weight(.medium)).foregroundStyle(.secondary)
                                    Text(stop.label).font(.body.weight(.medium))
                                }
                                Spacer()
                                if session.forcedPick?.slot == stop.slot {
                                    Image(systemName: "pin.fill").foregroundStyle(Color.accentColor)
                                }
                                if stop.isRide, let live = session.board.wait(for: stop.actionId) {
                                    PlannerWaitLabel(minutes: live.waitMin, open: live.open, status: live.status)
                                }
                                Image(systemName: "chevron.right")
                                    .font(.caption.weight(.semibold))
                                    .foregroundStyle(.tertiary)
                            }
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .accessibilityIdentifier("route-stop-\(stop.slot)")
                    }
                }
            }
            Section("Preferences") {
                NavigationLink {
                    RidesView().environment(session)
                } label: {
                    Label("Ride Preferences", systemImage: "slider.horizontal.3")
                }
                Link("Powered by ThemeParks.wiki", destination: AppLinks.themeParksWiki)
                    .font(.footnote)
            }
        }
        .navigationTitle("Planner")
        .task { session.boot() }
        .sheet(item: $focusedStop) { stop in
            NavigationStack { RouteAlternatives(session: session, stop: stop) }
                .presentationDragIndicator(.visible)
        }
        .toolbar {
            ToolbarItem(placement: .topBarTrailing) {
                Button {
                    Task { await session.refreshWaits(force: true) }
                } label: {
                    if session.isRefreshingWaits {
                        ProgressView()
                    } else {
                        Label("Refresh live waits", systemImage: "arrow.clockwise")
                    }
                }
                .disabled(session.isRefreshingWaits || session.isBooting)
            }
        }
        .refreshable {
            if !session.isBooting, !session.isRefreshingWaits {
                await session.refreshWaits(force: true)
            }
        }
    }

    private var nextStopCard: some View {
        VStack(alignment: .leading, spacing: 12) {
            Label("Disneyland Park", systemImage: "mappin.circle.fill")
                .font(.subheadline.weight(.semibold))
                .foregroundStyle(Color.accentColor)
            if let error = session.errorMessage {
                Label(error, systemImage: "exclamationmark.circle")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            }
            if let recommendation = session.recommendation, session.hasLiveWaits {
                Text("Up next").font(.subheadline).foregroundStyle(.secondary)
                nextStop(recommendation)
            } else if session.isBooting || session.isRefreshingWaits || session.isPlanning {
                ProgressView(session.hasLiveWaits ? "Planning your next stop" : "Loading Disneyland waits")
            } else if !session.hasLiveWaits {
                Text("Live waits unavailable").font(.title3.weight(.semibold))
                Text(session.waitBoardSummary).font(.subheadline).foregroundStyle(.secondary)
                Button("Retry", systemImage: "arrow.clockwise") {
                    Task { await session.refreshWaits(force: true) }
                }
                .buttonStyle(.bordered)
            } else {
                Text("No recommendation available").font(.title3.weight(.semibold))
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(18)
        .background {
            RoundedRectangle(cornerRadius: 20)
                .fill(Color(.secondarySystemGroupedBackground))
                .overlay {
                    RoundedRectangle(cornerRadius: 20)
                        .fill(.linearGradient(colors: [Color.accentColor.opacity(0.09), .clear],
                                              startPoint: .topLeading, endPoint: .center))
                }
        }
        .overlay {
            RoundedRectangle(cornerRadius: 20)
                .strokeBorder(Color.accentColor.opacity(0.20))
                .allowsHitTesting(false)
        }
    }

    private func nextStop(_ recommendation: Recommendation) -> some View {
        let pick = recommendation.recommended
        return VStack(alignment: .leading, spacing: 8) {
            Button {
                focusedStop = recommendation.route.first
            } label: {
                HStack(alignment: .firstTextBaseline, spacing: 8) {
                    Text(pick.label).font(.system(.title, design: .serif).weight(.semibold))
                    Image(systemName: "chevron.right")
                        .font(.footnote.weight(.semibold))
                        .foregroundStyle(Color.accentColor)
                }
                .foregroundStyle(.primary)
            }
            .buttonStyle(.plain)
            if pick.isRide, let live = session.board.wait(for: pick.actionId) {
                PlannerWaitLabel(minutes: live.waitMin, open: live.open, status: live.status)
                    .font(.subheadline.weight(.medium).monospacedDigit())
            }
            if session.forcedPick?.slot == 0 {
                Button("Clear Pinned Stop", systemImage: "pin.slash") { session.clearForce() }
                    .buttonStyle(.bordered)
            } else {
                DisclosureGroup("Why this pick?") {
                    VStack(alignment: .leading, spacing: 6) {
                        Text("Model preference \(WaitFormatting.percent(pick.prob))")
                        if session.state.mustDos.indices.contains(pick.actionId),
                           session.state.mustDos[pick.actionId] > 0 {
                            Text("On your must-do list")
                        }
                        Text("\(recommendation.openRides) rides open · \(Int(recommendation.meanWaitMin.rounded())) min average wait")
                    }
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.top, 6)
                }
            }
        }
    }
}

private struct RouteAlternatives: View {
    let session: AppSession
    @Environment(\.dismiss) private var dismiss
    @State private var showAll = false
    let stop: RouteStop

    private var alternatives: [DistRow] {
        guard let scores = session.recommendation?.distributionsBySlot, scores.indices.contains(stop.slot) else {
            return []
        }
        return showAll ? scores[stop.slot] : Array(scores[stop.slot].filter(\.legal).prefix(6))
    }

    var body: some View {
        List {
            if stop.isRide, let wait = session.board.wait(for: stop.actionId) {
                Section {
                    LabeledContent {
                        PlannerWaitLabel(minutes: wait.waitMin, open: wait.open, status: wait.status)
                    } label: {
                        Label("Current standby", systemImage: "clock")
                    }
                }
            }
            if session.forcedPick?.slot == stop.slot {
                Button("Clear Pinned Stop", systemImage: "pin.slash") {
                    session.clearForce()
                    dismiss()
                }
            }
            Section("Choose an Alternative") {
                ForEach(alternatives) { row in
                    Button {
                        session.setForce(ForcedPick(slot: stop.slot, actionId: row.actionId))
                        dismiss()
                    } label: {
                        LabeledContent(row.label) {
                            if row.isRide {
                                PlannerWaitLabel(minutes: row.waitMin, open: row.open, status: row.status)
                            }
                        }
                    }
                    .disabled(!row.legal || session.busy)
                    .accessibilityIdentifier("route-alternative-\(row.actionId)")
                }
                Button(showAll ? "Show Top Options" : "Show All Options") { showAll.toggle() }
            }
        }
        .navigationTitle(stop.label)
        .navigationBarTitleDisplayMode(.inline)
        .toolbar { ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } } }
    }
}

private struct PlannerWaitLabel: View {
    let minutes: Double?
    let open: Bool
    let status: String

    var body: some View {
        HStack(spacing: 4) {
            if open, let minutes {
                Circle().fill(WaitPalette.color(Int(minutes.rounded()))).frame(width: 6, height: 6)
                    .accessibilityHidden(true)
            }
            Text(status == "UNKNOWN" ? "No wait reported" : WaitFormatting.label(wait: minutes, open: open, status: status))
                .monospacedDigit()
        }
        .foregroundStyle(.secondary)
    }
}
