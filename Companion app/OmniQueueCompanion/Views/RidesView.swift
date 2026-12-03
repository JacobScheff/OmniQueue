import SwiftUI

enum RidePrioritySort: String, CaseIterable {
    case name = "Name"
    case priority = "My Priority"
    case wait = "Shortest Wait"

    static let storageKey = "omniqueue.ridePriorities.sort"
}

struct RidesView: View {
    let session: AppSession
    @State private var query = ""
    @AppStorage(RidePrioritySort.storageKey) private var sort: RidePrioritySort = .name
    @State private var onlyMustDos = false
    @State private var selectedRide: ParkCatalog.Ride?

    private var rides: [ParkCatalog.Ride] {
        let search = query.trimmingCharacters(in: .whitespacesAndNewlines)
        return session.catalog.rides.filter {
            (!onlyMustDos || session.state.isMustDo($0.id)) &&
            (search.isEmpty || FuzzyMatch.matches(search, in: $0.name, $0.hubName))
        }.sorted { left, right in
            switch sort {
            case .priority:
                let lhs = session.state.score(for: left.id)
                let rhs = session.state.score(for: right.id)
                if lhs != rhs { return lhs > rhs }
            case .wait:
                let lhs = session.board.wait(for: left.id)
                let rhs = session.board.wait(for: right.id)
                let a = lhs?.open == true ? lhs?.waitMin ?? .infinity : .infinity
                let b = rhs?.open == true ? rhs?.waitMin ?? .infinity : .infinity
                if a != b { return a < b }
            case .name: break
            }
            return left.name.localizedStandardCompare(right.name) == .orderedAscending
        }
    }

    var body: some View {
        List {
            Section {
                PreferenceModePicker(session: session)
                Toggle("Must-dos only", isOn: $onlyMustDos)
            } footer: {
                Text(session.usesAdvancedPrefs
                     ? "Fine-tune each ride from 0–100. Changes update your route automatically."
                     : "Choose how much you want to ride: Skip, Low, Medium, or High. Star your must-dos.")
            }
            Section {
                if rides.isEmpty {
                    ContentUnavailableView("No matching rides", systemImage: "magnifyingglass",
                                           description: Text("Try another search or turn off the must-do filter."))
                }
                ForEach(rides) { ride in
                    VStack(alignment: .leading, spacing: 12) {
                        Button { selectedRide = ride } label: {
                            HStack(alignment: .top, spacing: 12) {
                                VStack(alignment: .leading, spacing: 4) {
                                    Text(ride.name).font(.headline).foregroundStyle(.primary)
                                    Text(ride.hubName).font(.caption).foregroundStyle(.secondary)
                                }
                                Spacer(minLength: 0)
                                Image(systemName: "info.circle").foregroundStyle(Color.accentColor)
                            }
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .accessibilityHint("Shows ride details and visit history")
                        RidePriorityControl(session: session, rideID: ride.id)
                        HStack {
                            MustDoButton(session: session, rideID: ride.id)
                            Spacer(minLength: 8)
                            if let live = session.board.wait(for: ride.id), live.status != "UNKNOWN" {
                                Text(WaitFormatting.label(wait: live.waitMin, open: live.open, status: live.status))
                                    .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                            }
                            let count = session.state.timesRidden(ride.id)
                            if count > 0 {
                                Label("Ridden \(count)×", systemImage: "checkmark.circle")
                                    .font(.caption).foregroundStyle(.secondary)
                            }
                        }
                    }
                    .padding(.vertical, 8)
                    .accessibilityIdentifier("ride-preference-\(ride.id)")
                }
            } header: {
                HStack {
                    Text("\(rides.count) rides")
                    Spacer()
                    Menu {
                        Picker("Sort by", selection: $sort) {
                            ForEach(RidePrioritySort.allCases, id: \.self) { Text($0.rawValue).tag($0) }
                        }
                    } label: {
                        Label(sort.rawValue, systemImage: "arrow.up.arrow.down").textCase(nil)
                    }
                }
            }
        }
        .searchable(text: $query, prompt: "Ride or land")
        .navigationTitle("Ride Preferences")
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItemGroup(placement: .topBarTrailing) {
                Button("Undo", systemImage: "arrow.uturn.backward") { session.undo() }.disabled(!session.canUndo)
                Button("Redo", systemImage: "arrow.uturn.forward") { session.redo() }.disabled(!session.canRedo)
            }
        }
        .sheet(item: $selectedRide) { ride in
            NavigationStack {
                RidePreferences(session: session, ride: ride)
                    .toolbar {
                        ToolbarItem(placement: .confirmationAction) { Button("Done") { selectedRide = nil } }
                    }
            }
            .presentationDragIndicator(.visible)
        }
    }
}

struct PreferenceModePicker: View {
    let session: AppSession

    var body: some View {
        Picker("Preference controls", selection: Binding(get: { session.usesAdvancedPrefs }, set: session.setAdvancedPrefs)) {
            Text("Basic").tag(false)
            Text("Advanced").tag(true)
        }
        .pickerStyle(.segmented)
        .accessibilityIdentifier("preference-mode")
    }
}

struct RidePreferences: View {
    let session: AppSession
    let ride: ParkCatalog.Ride

    var body: some View {
        Form {
            Section {
                LabeledContent("Land", value: ride.hubName)
                if let live = session.board.wait(for: ride.id) {
                    LabeledContent("Standby", value: WaitFormatting.label(wait: live.waitMin, open: live.open, status: live.status))
                }
            }
            Section {
                PreferenceModePicker(session: session)
                RidePriorityControl(session: session, rideID: ride.id)
                Toggle("Must-do", isOn: Binding(
                    get: { session.state.isMustDo(ride.id) },
                    set: { enabled in
                        guard enabled != session.state.isMustDo(ride.id) else { return }
                        var next = session.state
                        next.toggleMustDo(ride: ride.id)
                        session.commit(next)
                    }
                ))
            } header: { Text("Your priority") } footer: {
                Text("Your route updates automatically when you change a preference.")
            }
            Section("Visit History") {
                Stepper("Times ridden · \(session.state.timesRidden(ride.id))", value: Binding(
                    get: { session.state.timesRidden(ride.id) },
                    set: { value in
                        var next = session.state
                        next.bumpDone(ride: ride.id, delta: value - next.timesRidden(ride.id))
                        if next != session.state { session.commit(next) }
                    }
                ), in: 0...20)
            }
        }
        .navigationTitle(ride.name)
        .navigationBarTitleDisplayMode(.inline)
    }
}

private struct MustDoButton: View {
    let session: AppSession
    let rideID: Int

    var body: some View {
        let mustDo = session.state.isMustDo(rideID)
        Button {
            var next = session.state
            next.toggleMustDo(ride: rideID)
            session.commit(next)
        } label: {
            Label("Must-do", systemImage: mustDo ? "star.fill" : "star")
        }
        .buttonStyle(.bordered)
        .tint(mustDo ? Color.accentColor : .secondary)
        .controlSize(.small)
        .accessibilityValue(mustDo ? "On" : "Off")
    }
}

private struct RidePriorityControl: View {
    let session: AppSession
    let rideID: Int
    @State private var draft: Double?

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            if session.usesAdvancedPrefs {
                LabeledContent("Priority", value: "\(Int(draft ?? session.state.score(for: rideID))) / 100")
                    .font(.subheadline.monospacedDigit())
                Slider(value: Binding(get: { draft ?? session.state.score(for: rideID) }, set: { draft = $0 }),
                       in: 0...100, step: 1, onEditingChanged: { if !$0 { commitScore() } })
                    .accessibilityLabel("Ride priority")
                    .accessibilityValue("\(Int(draft ?? session.state.score(for: rideID))) out of 100")
                    .accessibilityAdjustableAction { direction in
                        let score = draft ?? session.state.score(for: rideID)
                        switch direction {
                        case .increment: draft = min(100, score + 1)
                        case .decrement: draft = max(0, score - 1)
                        @unknown default: return
                        }
                        commitScore()
                    }
            } else {
                Picker("Ride priority", selection: Binding(
                    get: { session.state.level(for: rideID) },
                    set: { level in
                        var next = session.state
                        next.setLevel(level, ride: rideID)
                        if next != session.state { session.commit(next) }
                    }
                )) {
                    ForEach(PriorityLevel.allCases) { Text($0.title).tag($0) }
                }
                .pickerStyle(.segmented)
            }
        }
        .onChange(of: session.usesAdvancedPrefs) { _, _ in commitScore() }
        .onDisappear { commitScore() }
    }

    private func commitScore() {
        guard let draft else { return }
        var next = session.state
        next.setScore(draft, ride: rideID)
        self.draft = nil
        if next != session.state { session.commit(next) }
    }
}
