import SwiftUI

struct PlanView: View {
    let showRouteMap: () -> Void
    @Environment(AppSession.self) private var session
    @State private var focusedStop: RouteStop?
    @State private var pickingLocation = false
    @State private var editingVisit = false

    var body: some View {
        VisitPage {
            nextStopCard
            Button(action: showRouteMap) {
                Label("Show route on map", systemImage: "map")
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(.bordered)
            if session.hasLiveWaits, let route = session.recommendation?.route, route.count > 1 {
                VisitSection(title: "Later on your route") {
                    ForEach(route.dropFirst()) { stop in
                        routeStop(stop)
                        if stop.id != route.last?.id { Divider().padding(.leading, 46) }
                    }
                }
            }
            VisitSection(title: "Plan settings") {
                Button { pickingLocation = true } label: {
                    VisitSettingLabel(title: "Starting from", symbol: "location", value: session.locationName)
                }
                Divider()
                Button { editingVisit = true } label: {
                    VisitSettingLabel(title: "Visit hours", symbol: "clock", value: session.state.visitHoursLabel)
                }
                Divider()
                NavigationLink { RidesView(session: session) } label: {
                    VisitSettingLabel(title: "Ride preferences", symbol: "slider.horizontal.3")
                }
            }
            .buttonStyle(.plain)
            Link("Wait data from ThemeParks.wiki", destination: AppLinks.themeParksWiki)
                .font(.footnote)
        }
        .navigationTitle("Planner")
        .task { session.boot() }
        .sheet(item: $focusedStop) { stop in
            NavigationStack { RouteAlternatives(session: session, stop: stop) }
                .presentationDragIndicator(.visible)
        }
        .sheet(isPresented: $pickingLocation) { LocationPicker().environment(session) }
        .sheet(isPresented: $editingVisit) { PlannerVisitSettings(session: session) }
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

    private func routeStop(_ stop: RouteStop) -> some View {
        Button { focusedStop = stop } label: {
            HStack(spacing: 14) {
                Text("\(stop.slot + 1)")
                    .font(.subheadline.monospacedDigit().weight(.bold))
                    .frame(width: 32, height: 32)
                    .background(Color.accentColor.opacity(0.12), in: Circle())
                    .foregroundStyle(Color.accentColor)
                VStack(alignment: .leading, spacing: 4) {
                    Text(stop.label).font(.headline)
                    if stop.isRide, let ride = session.catalog.ride(id: stop.actionId) {
                        Text(ride.hubName).font(.caption).foregroundStyle(.secondary)
                    }
                    if stop.isRide, let wait = session.board.wait(for: stop.actionId) {
                        PlannerWaitLabel(minutes: wait.waitMin, open: wait.open, status: wait.status)
                            .font(.subheadline)
                    }
                }
                Spacer(minLength: 0)
                if session.forcedPick?.slot == stop.slot {
                    Image(systemName: "pin.fill").foregroundStyle(Color.accentColor)
                        .accessibilityLabel("Pinned")
                }
                Image(systemName: "chevron.right").font(.caption.bold()).foregroundStyle(.tertiary)
            }
            .padding(.vertical, 14)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityIdentifier("route-stop-\(stop.slot)")
    }

    private var nextStopCard: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack {
                Label("Disneyland Park", systemImage: "mappin.and.ellipse")
                    .font(.subheadline.weight(.semibold))
                Spacer()
                if session.isPlanning { ProgressView().tint(.white) }
            }
            Divider().overlay(.white.opacity(0.35))
            if let error = session.errorMessage {
                Label(error, systemImage: "exclamationmark.circle").font(.footnote)
            }
            if let recommendation = session.recommendation, session.hasLiveWaits {
                nextStop(recommendation)
            } else if session.busy {
                ProgressView(session.hasLiveWaits ? "Planning your next stop" : "Loading Disneyland waits")
                    .tint(.white).padding(.vertical, 14)
            } else if !session.hasLiveWaits {
                Text("Live waits unavailable").font(.system(.title, design: .serif).weight(.semibold))
                Text(session.waitBoardSummary).font(.subheadline)
                Button("Retry", systemImage: "arrow.clockwise") { Task { await session.refreshWaits(force: true) } }
                    .buttonStyle(.bordered)
            } else {
                Text("No recommendation available").font(.system(.title2, design: .serif))
            }
        }
        .foregroundStyle(.white)
        .tint(.white)
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(22)
        .background(LinearGradient(colors: [Color(red: 0.09, green: 0.26, blue: 0.25),
                                           Color(red: 0.12, green: 0.20, blue: 0.27)],
                                   startPoint: .topLeading, endPoint: .bottomTrailing),
                    in: .rect(cornerRadius: 22))
        .environment(\.colorScheme, .dark)
    }

    private func nextStop(_ recommendation: Recommendation) -> some View {
        let pick = recommendation.recommended
        return VStack(alignment: .leading, spacing: 12) {
            Text("NEXT STOP").font(.caption.monospaced().weight(.semibold)).tracking(1.5)
            Button { focusedStop = recommendation.route.first } label: {
                Text(pick.label)
                    .font(.system(.largeTitle, design: .serif).weight(.semibold))
                    .multilineTextAlignment(.leading)
            }
            .buttonStyle(.plain)
            .accessibilityIdentifier("route-stop-0")
            if pick.isRide, let ride = session.catalog.ride(id: pick.actionId) {
                VStack(alignment: .leading, spacing: 4) {
                    Text(ride.hubName)
                    if let live = session.board.wait(for: pick.actionId) {
                        PlannerWaitLabel(minutes: live.waitMin, open: live.open, status: live.status)
                    }
                }
                .font(.subheadline.weight(.medium))
                ViewThatFits(in: .horizontal) {
                    HStack {
                        completeRideButton(ride)
                        alternativesButton(recommendation)
                    }
                    VStack(alignment: .leading) {
                        completeRideButton(ride)
                        alternativesButton(recommendation)
                    }
                }
            }
            if session.forcedPick?.slot == 0 {
                Button("Clear Pinned Stop", systemImage: "pin.slash") { session.clearForce() }
                    .buttonStyle(.bordered)
            } else {
                DisclosureGroup("Why this pick?") {
                    VStack(alignment: .leading, spacing: 6) {
                        Text("Model preference \(WaitFormatting.percent(pick.prob))")
                        if session.state.isMustDo(pick.actionId) { Text("On your must-do list") }
                        Text("\(recommendation.openRides) rides open · \(Int(recommendation.meanWaitMin.rounded())) min average wait")
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.top, 6)
                }
                .font(.footnote)
            }
        }
    }

    private func completeRideButton(_ ride: ParkCatalog.Ride) -> some View {
        Button("Rode it", systemImage: "checkmark") {
            var next = session.state
            next.bumpDone(ride: ride.id, delta: 1)
            next.location = ride.locationKey
            session.clearForce()
            session.commit(next)
        }
        .buttonStyle(.borderedProminent)
        .foregroundStyle(Color(red: 0.09, green: 0.26, blue: 0.25))
        .disabled(session.busy)
        .accessibilityHint("Records this ride, moves your starting location here, and updates your route")
    }

    private func alternativesButton(_ recommendation: Recommendation) -> some View {
        Button("Alternatives", systemImage: "arrow.triangle.branch") { focusedStop = recommendation.route.first }
            .buttonStyle(.bordered)
    }
}

struct PlannerVisitSettings: View {
    let session: AppSession
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    Picker("Arrival", selection: hour(\.arrivalHour)) { hourChoices }
                    Picker("Departure", selection: hour(\.leaveHour)) { hourChoices }
                } header: { Text("Disneyland Park") } footer: {
                    Text("The planner uses your visit window to choose what fits in your day.")
                }
            }
            .navigationTitle("Your Visit")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } } }
        }
        .presentationDetents([.medium, .large])
        .presentationDragIndicator(.visible)
    }

    private var hourChoices: some View {
        ForEach(Array(stride(from: session.catalog.dayStartHour * 2, through: session.catalog.dayEndHour * 2, by: 1)), id: \.self) { halfHour in
            Text(WaitFormatting.hourLabel(Double(halfHour) / 2)).tag(Double(halfHour) / 2)
        }
    }

    private func hour(_ keyPath: WritableKeyPath<GuestState, Double>) -> Binding<Double> {
        Binding(get: { session.state[keyPath: keyPath] }, set: { value in
            var next = session.state
            next[keyPath: keyPath] = value
            if next.arrivalHour > next.leaveHour {
                if keyPath == \GuestState.arrivalHour { next.leaveHour = value }
                else { next.arrivalHour = value }
            }
            if next != session.state { session.commit(next) }
        })
    }
}

struct RouteAlternatives: View {
    let session: AppSession
    @Environment(\.dismiss) private var dismiss
    @State private var showAll = false
    let stop: RouteStop
    var onEdit: (() -> Void)? = nil

    private var alternatives: [DistRow] {
        guard let scores = session.recommendation?.distributionsBySlot, scores.indices.contains(stop.slot) else {
            return []
        }
        return showAll ? scores[stop.slot] : Array(scores[stop.slot].filter(\.legal).prefix(6))
    }

    var body: some View {
        List {
            if stop.isRide, let ride = session.catalog.ride(id: stop.actionId) {
                Section {
                    NavigationLink {
                        RidePreferences(session: session, ride: ride)
                    } label: {
                        Label("Rate this ride", systemImage: "slider.horizontal.3")
                    }
                }
            }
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
                    finishEdit()
                }
            }
            Section("Choose an Alternative") {
                ForEach(alternatives) { row in
                    Button {
                        session.setForce(ForcedPick(slot: stop.slot, actionId: row.actionId))
                        finishEdit()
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

    private func finishEdit() {
        if let onEdit { onEdit() }
        else { dismiss() }
    }
}

struct RouteOverview: View {
    let planner: AppSession
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            List {
                Label(planner.locationName, systemImage: "location.circle")
                    .accessibilityLabel("Starting from \(planner.locationName)")
                ForEach(planner.recommendation?.route ?? []) { stop in
                    NavigationLink {
                        RouteAlternatives(session: planner, stop: stop, onEdit: { dismiss() })
                    } label: {
                        HStack {
                            VStack(alignment: .leading, spacing: 4) {
                                Text("\(stop.slot + 1). \(stop.label)")
                                if stop.isRide {
                                    RouteStandbyWait(wait: planner.board.wait(for: stop.actionId))
                                        .font(.subheadline)
                                }
                            }
                            if planner.forcedPick?.slot == stop.slot {
                                Image(systemName: "pin.fill").accessibilityLabel("Pinned")
                            }
                        }
                    }
                }
            }
            .navigationTitle("Itinerary")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } } }
        }
    }
}

struct RouteStandbyWait: View {
    let wait: RideWait?

    var body: some View {
        Label(wait?.standbyLabel ?? "No wait reported", systemImage: "clock")
            .monospacedDigit()
            .foregroundStyle(.secondary)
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
