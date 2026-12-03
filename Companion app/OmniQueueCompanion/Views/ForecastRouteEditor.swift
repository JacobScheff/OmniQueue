import SwiftUI

struct ForecastRouteEditor: View {
    let request: ForecastRouteRequest
    let save: (ForecastRouteSettings) -> Void
    private let attractions: [ForecastRouteRequest.Attraction]
    private let defaultOrigin: String
    @State private var draft: ForecastRouteSettings
    @Environment(\.dismiss) private var dismiss

    init(request: ForecastRouteRequest, save: @escaping (ForecastRouteSettings) -> Void) {
        self.request = request
        self.save = save
        let attractions = request.attractions
        self.attractions = attractions
        let hasEntrance = ParkWalkRoutes.load(parkID: request.park.entityID)?.entrance != nil
        let saved = request.guest.flatMap { request.catalog?.location(for: $0.location) }
        if let saved, saved.key != "entrance", request.catalog?.coordinate(for: saved.nodeId) != nil {
            defaultOrigin = saved.name
        } else {
            defaultOrigin = hasEntrance ? "Park entrance" : "Park map point"
        }
        var settings = request.settings
        if let id = settings.startID, !attractions.contains(where: { $0.id == id && $0.coordinate != nil }) {
            settings.startID = nil
        }
        _draft = State(initialValue: settings)
    }

    var body: some View {
        NavigationStack {
            Form {
                Section("Visit") {
                    Picker("Start at", selection: $draft.startID) {
                        Text(defaultOrigin).tag(nil as String?)
                        ForEach(attractions.filter { $0.coordinate != nil }) { ride in
                            Text(ride.name).tag(Optional(ride.id))
                        }
                    }
                    if request.start < request.forecastEnd {
                        let first = Date(timeIntervalSince1970: TimeInterval(request.start))
                        let last = Date(timeIntervalSince1970: TimeInterval(request.forecastEnd))
                        let selection = Binding(
                            get: {
                                let chosen = Date(timeIntervalSince1970: TimeInterval(draft.leave ?? request.leave))
                                return min(max(chosen, first), last)
                            },
                            set: { draft.leave = Int($0.timeIntervalSince1970) }
                        )
                        DatePicker("Leave by", selection: selection, in: first...last, displayedComponents: .hourAndMinute)
                            .environment(\.timeZone, request.park.timeZone)
                        if draft.leave != nil {
                            Button("Use default departure") { draft.leave = nil }
                        }
                    }
                }
                Section {
                    ForEach(attractions.filter { !$0.completed }) { ride in
                        rideSettings(ride)
                    }
                } header: {
                    Text("Ride preferences")
                } footer: {
                    Text("Must-dos are required for every option. A skipped ride can still appear if it’s a must-do.")
                }
            }
            .navigationTitle("Route settings")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") { dismiss() }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Apply") {
                        save(draft)
                        dismiss()
                    }
                }
            }
        }
    }

    private func rideSettings(_ ride: ForecastRouteRequest.Attraction) -> some View {
        let preference = Binding(
            get: { draft.preferences[ride.id] ?? .init(level: nil, required: nil) },
            set: { draft.preferences[ride.id] = $0 }
        )
        return DisclosureGroup {
            Picker("Priority", selection: preference.level) {
                Text("Default").tag(nil as PriorityLevel?)
                ForEach(PriorityLevel.allCases) { level in
                    Text(level.title).tag(Optional(level))
                }
            }
            Toggle("Must-do", isOn: Binding(
                get: { preference.wrappedValue.required ?? ride.required },
                set: { preference.wrappedValue.required = $0 }
            ))
            if draft.preferences[ride.id] != nil {
                Button("Use defaults") { draft.preferences.removeValue(forKey: ride.id) }
            }
        } label: {
            HStack {
                Text(ride.name)
                if preference.wrappedValue.required ?? ride.required {
                    Image(systemName: "star.fill").accessibilityLabel("Must-do")
                }
            }
        }
    }
}
