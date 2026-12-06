import SwiftUI

struct ForecastRouteEditor: View {
    enum SectionTab: CaseIterable {
        case visit, rides

        var title: LocalizedStringKey {
            switch self {
            case .visit: "Plan Route"
            case .rides: "Ride Priorities"
            }
        }
    }

    private enum RideFilter: CaseIterable {
        case all, mustDos, edited

        var title: LocalizedStringKey {
            switch self {
            case .all: "All rides"
            case .mustDos: "Must-dos"
            case .edited: "Edited"
            }
        }
    }

    private enum RidePrioritySort: String, CaseIterable {
        case name = "Name"
        case priority = "My Priority"
        case wait = "Shortest Wait"

        static let storageKey = "omniqueue.ridePriorities.sort"

        var title: LocalizedStringKey {
            switch self {
            case .name: "Name"
            case .priority: "My Priority"
            case .wait: "Shortest Wait"
            }
        }
    }

    let park: ForecastPark
    let request: ForecastRouteRequest?
    let forecastStatus: String
    let attractions: [ForecastRouteRequest.Attraction]
    let waits: [String: ForecastReading]
    let savedOriginName: String?
    let suggestedStart: Int?
    let routeActive: Bool
    let buildRoute: (Int) -> Void

    @Environment(\.dismiss) private var dismiss
    @AppStorage("omniqueue.forecast.advancedPriorities") private var advanced = false
    @AppStorage(RidePrioritySort.storageKey) private var sort: RidePrioritySort = .name
    @Binding private var settings: ForecastRouteSettings
    @State private var section: SectionTab
    @State private var focusedRide: String?
    @State private var filter: RideFilter = .all
    @State private var query = ""
    @FocusState private var searching: Bool

    private let step = ForecastRouteSearch.step
    private var earliestStart: Int? { request.map { roundedStart($0.start) } }
    private var latestStart: Int? { request?.latestQueueEntry }
    private var startRange: ClosedRange<Int>? {
        guard let earliestStart, let latestStart, earliestStart <= latestStart else { return nil }
        return earliestStart...latestStart
    }
    private var start: Int? {
        startRange.map { range in
            let preferred = settings.startTime ?? suggestedStart
                ?? request.map { roundedStart($0.suggestedStart) } ?? range.lowerBound
            return min(max(preferred, range.lowerBound), range.upperBound)
        }
    }
    private var departure: Int? { request?.leaveBy(for: settings) }
    private var canBuildRoute: Bool {
        guard let start else { return false }
        return departure.map { roundedStart(start) < $0 } ?? true
    }
    private var offersBuild: Bool { section == .visit && canBuildRoute && !routeActive }

    init(park: ForecastPark, request: ForecastRouteRequest?, forecastStatus: String,
         attractions: [ForecastRouteRequest.Attraction], waits: [String: ForecastReading],
         savedOriginName: String?, suggestedStart: Int?, routeActive: Bool,
         settings: Binding<ForecastRouteSettings>, section: SectionTab, focusedRide: String?,
         buildRoute: @escaping (Int) -> Void) {
        self.park = park
        self.request = request
        self.forecastStatus = forecastStatus
        self.attractions = attractions
        self.waits = waits
        self.savedOriginName = savedOriginName
        self.suggestedStart = suggestedStart
        self.routeActive = routeActive
        self.buildRoute = buildRoute
        _settings = settings
        _section = State(initialValue: section)
        _focusedRide = State(initialValue: focusedRide)
    }
    private var mustDoCount: Int {
        let preferences = settings.preferences
        return attractions.count { ride in
            let preference = preferences[ride.settingsID] ?? preferences[ride.id]
            return !ride.completed && (preference?.required ?? ride.required)
        }
    }
    private var visibleRides: [ForecastRouteRequest.Attraction] {
        let search = query.trimmingCharacters(in: .whitespacesAndNewlines)
        let preferences = settings.preferences
        return attractions.filter { ride in
            if let focusedRide { return ride.id == focusedRide }
            let preference = preferences[ride.settingsID] ?? preferences[ride.id]
            if filter == .mustDos && !(preference?.required ?? ride.required) { return false }
            if filter == .edited && preference == nil { return false }
            return search.isEmpty || FuzzyMatch.matches(search, in: ride.name, ride.catalogRide?.hubName ?? "")
        }.sorted { left, right in
            switch sort {
            case .priority:
                let lhs = (preferences[left.settingsID] ?? preferences[left.id])?.priority ?? left.preference
                let rhs = (preferences[right.settingsID] ?? preferences[right.id])?.priority ?? right.preference
                if lhs != rhs { return lhs > rhs }
            case .wait:
                let lhs = standbyWait(left), rhs = standbyWait(right)
                if lhs != rhs { return lhs < rhs }
            case .name: break
            }
            let order = left.name.localizedStandardCompare(right.name)
            return order == .orderedSame ? left.id < right.id : order == .orderedAscending
        }
    }

    private func standbyWait(_ ride: ForecastRouteRequest.Attraction) -> Int {
        guard let reading = waits[ride.id] ?? waits[ride.settingsID], reading.status == "OPERATING",
              let wait = reading.wait else { return .max }
        return wait.numericMinutes ?? 301
    }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 20) {
                    parkSummary
                    if section == .visit { visitOptions }
                    else { rideOptions }
                }
                .padding(16)
                .frame(maxWidth: 620)
                .frame(maxWidth: .infinity)
            }
            .scrollDismissesKeyboard(.interactively)
            .background(Color(.systemGroupedBackground))
            .safeAreaInset(edge: .top, spacing: 0) {
                Picker("Route setup", selection: $section) {
                    ForEach(SectionTab.allCases, id: \.self) { Text($0.title).tag($0) }
                }
                .pickerStyle(.segmented)
                .frame(maxWidth: 588)
                .padding(.horizontal, 16)
                .padding(.vertical, 8)
                .frame(maxWidth: .infinity)
                .background(.bar)
            }
            .safeAreaInset(edge: .bottom, spacing: 0) {
                Button {
                    if offersBuild, let start { buildRoute(start) }
                    dismiss()
                } label: {
                    Label(offersBuild ? "Build Route" : "Done",
                          systemImage: offersBuild ? "point.topleft.down.to.point.bottomright.curvepath" : "checkmark")
                        .font(.body.weight(.semibold))
                        .frame(maxWidth: .infinity, minHeight: 44)
                }
                .buttonStyle(.borderedProminent)
                .frame(maxWidth: 588)
                .padding(.horizontal, 16)
                .padding(.vertical, 8)
                .frame(maxWidth: .infinity)
                .background(.bar)
                .accessibilityIdentifier("apply-route-setup")
            }
            .navigationTitle(section == .visit ? "Plan your visit" : section.title)
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                if offersBuild {
                    ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } }
                }
            }
            .onChange(of: section) { searching = false }
        }
    }

    private var parkSummary: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(park.name)
                .font(.system(.title2, design: .serif).weight(.semibold))
                .accessibilityAddTraits(.isHeader)
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 16) { summaryLabels }
                VStack(alignment: .leading, spacing: 6) { summaryLabels }
            }
            .font(.subheadline)
            .foregroundStyle(.white.opacity(0.88))
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(18)
        .foregroundStyle(.white)
        .background {
            RoundedRectangle(cornerRadius: 20).fill(
                LinearGradient(colors: [Color(red: 0.12, green: 0.30, blue: 0.48),
                                        Color(red: 0.12, green: 0.20, blue: 0.34)],
                               startPoint: .topLeading, endPoint: .bottomTrailing)
            )
        }
    }

    @ViewBuilder private var summaryLabels: some View {
        if section == .visit, let start, canBuildRoute {
            let startLabel = park.clock(roundedStart(start))
            if let departure {
                Label("\(startLabel)–\(park.clock(departure))", systemImage: "clock")
            } else {
                Label("Start at \(startLabel)", systemImage: "clock")
            }
        }
        Label("\(mustDoCount) must-dos", systemImage: "star.fill")
    }

    private var visitOptions: some View {
        VStack(alignment: .leading, spacing: 16) {
            VisitSection(title: "Start location") {
                NavigationLink {
                    ForecastRouteOriginPicker(attractions: attractions, savedOriginName: savedOriginName, selection: $settings.startID)
                } label: {
                    VisitSettingLabel(title: "Start at", symbol: "location", value: originName)
                }
                .buttonStyle(.plain)
                .accessibilityIdentifier("route-start-location")
            }
            VisitSection(title: "Visit window") {
                if let startRange, let request, let closingTime = request.closingTime, let start {
                    let firstDeparture = roundedStart(start) + 60
                    DatePicker("Start time", selection: Binding(
                        get: { date(start) },
                        set: {
                            let newStart = Int($0.timeIntervalSince1970)
                            var updated = settings
                            updated.startTime = newStart
                            if let departure, roundedStart(newStart) >= departure {
                                updated.leave = closingTime
                            }
                            settings = updated
                        }
                    ), in: date(startRange.lowerBound)...date(startRange.upperBound), displayedComponents: .hourAndMinute)
                    .padding(.vertical, 10)
                    Divider()
                    HStack {
                        Text("Departure").accessibilityHidden(true)
                        Spacer(minLength: 8)
                        Picker("Departure", selection: Binding(
                            get: { settings.departure },
                            set: { settings.departureMode = $0 }
                        )) {
                            Text("Leave at a set time").tag(ForecastRouteSettings.DepartureMode.leaveBy)
                            Text("Stay as long as possible").tag(ForecastRouteSettings.DepartureMode.stayAsLongAsPossible)
                        }
                        .labelsHidden()
                        .pickerStyle(.menu)
                    }
                    .frame(minHeight: 44)
                    if let departure {
                        Divider()
                        DatePicker("Leave by", selection: Binding(
                            get: { date(max(firstDeparture, departure)) },
                            set: { settings.leave = Int($0.timeIntervalSince1970) }
                        ), in: date(firstDeparture)...date(closingTime), displayedComponents: .hourAndMinute)
                        .padding(.vertical, 10)
                    }
                    if settings.startTime != nil {
                        Divider()
                        Button("Use default start time") { settings.startTime = nil }.frame(minHeight: 44)
                    }
                    if departure != nil, settings.leave != nil {
                        Divider()
                        Button("Use default departure") { settings.leave = nil }.frame(minHeight: 44)
                    }
                } else {
                    Label(forecastStatus, systemImage: "clock.badge.exclamationmark")
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                        .padding(.vertical, 14)
                }
            }
            .environment(\.timeZone, park.timeZone)
            if startRange != nil {
                Text(departureHelp)
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            }
            Button {
                section = .rides
            } label: {
                VisitSettingLabel(title: "Edit ride priorities", symbol: "star", value: String(localized: "Choose favorites and must-dos"))
                    .padding(.horizontal, 16)
                    .background(Color(.secondarySystemGroupedBackground), in: .rect(cornerRadius: 18))
            }
            .buttonStyle(.plain)
        }
    }

    private var departureHelp: LocalizedStringKey {
        if !canBuildRoute { return "Choose a departure after your start time." }
        if settings.departure == .stayAsLongAsPossible {
            return "Join the last queue before closing. Your ride and walk to the exit can finish afterward."
        }
        return "Your route reaches the park exit by this time. Times are local to the park."
    }

    private var rideOptions: some View {
        let rides = visibleRides
        return VStack(alignment: .leading, spacing: 12) {
            if focusedRide != nil {
                Button("All ride priorities", systemImage: "list.bullet") { focusedRide = nil }
                    .frame(minHeight: 44)
            } else if !attractions.isEmpty {
                rideSearch
            }
            if !attractions.isEmpty {
                Label {
                    Text("Must-do")
                        .foregroundStyle(.secondary)
                } icon: {
                    Image(systemName: "star.fill")
                        .foregroundStyle(.orange)
                }
                .font(.footnote)
                ViewThatFits(in: .horizontal) {
                    HStack(spacing: 14) {
                        rideListTitle(rides.count).fixedSize()
                        Spacer(minLength: 0)
                        if focusedRide == nil { sortMenu }
                        modeMenu
                    }
                    VStack(alignment: .leading, spacing: 4) {
                        rideListTitle(rides.count)
                        if focusedRide == nil { sortMenu }
                        modeMenu
                    }
                }
            }
            LazyVStack(spacing: 10) {
                if attractions.isEmpty {
                    ContentUnavailableView("Rides unavailable", systemImage: "map",
                                           description: Text("Ride priorities are available once this park’s attraction list loads."))
                } else if rides.isEmpty {
                    ContentUnavailableView("No matching rides", systemImage: "magnifyingglass",
                                           description: Text("Try another search or choose All rides."))
                }
                ForEach(rides) { ride in
                    ForecastRidePriorityCard(
                        ride: ride, advanced: advanced, mustDo: required(ride), priority: priority(ride),
                        hasForecast: request != nil, edited: preference(for: ride) != nil,
                        hasFineScore: preference(for: ride)?.score != nil,
                        setPriority: { level in
                            editPreference(for: ride) {
                                $0.level = Double(level.score) == ride.preference ? nil : level
                                $0.score = nil
                            }
                        },
                        setScore: { score in
                            editPreference(for: ride) {
                                $0.score = Double(score) == ride.preference ? nil : score
                                $0.level = nil
                            }
                        },
                        toggleMustDo: {
                            let isRequired = !required(ride)
                            editPreference(for: ride) { $0.required = isRequired == ride.required ? nil : isRequired }
                        },
                        reset: { setPreference(nil, for: ride) }
                    )
                }
            }
        }
    }

    private func rideListTitle(_ count: Int) -> some View {
        Text(focusedRide == nil ? "\(count) rides" : "Ride priority")
            .font(.subheadline.weight(.semibold))
            .accessibilityAddTraits(.isHeader)
    }

    private var sortMenu: some View {
        Menu {
            Picker("Sort by", selection: $sort) {
                ForEach(RidePrioritySort.allCases, id: \.self) { Text($0.title).tag($0) }
            }
        } label: {
            Label(sort.title, systemImage: "arrow.up.arrow.down")
                .font(.subheadline)
                .fixedSize()
                .frame(minHeight: 44)
        }
        .accessibilityLabel("Sort rides")
        .accessibilityValue(sort.title)
        .accessibilityIdentifier("sort-ride-priorities")
    }

    private var modeMenu: some View {
        Menu {
            Picker("Priority controls", selection: $advanced) {
                Text("Basic").tag(false)
                Text("Advanced").tag(true)
            }
        } label: {
            Label(advanced ? "Advanced" : "Basic", systemImage: "slider.horizontal.3")
                .font(.subheadline)
                .fixedSize()
                .frame(minHeight: 44)
        }
        .accessibilityLabel("Priority controls")
        .accessibilityValue(advanced ? "Advanced" : "Basic")
        .accessibilityIdentifier("ride-priority-mode")
    }

    private var rideSearch: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 10) {
                searchField
                filterMenu
            }
            VStack(alignment: .leading, spacing: 6) {
                searchField
                filterMenu
            }
        }
    }

    private var searchField: some View {
        HStack(spacing: 8) {
            Image(systemName: "magnifyingglass").foregroundStyle(.secondary).accessibilityHidden(true)
            TextField("Find a ride", text: $query)
                .focused($searching)
                .autocorrectionDisabled()
                .submitLabel(.search)
                .onSubmit { searching = false }
            if !query.isEmpty {
                Button("Clear search", systemImage: "xmark.circle.fill") { query = "" }
                    .labelStyle(.iconOnly)
                    .buttonStyle(.plain)
                    .foregroundStyle(.secondary)
                    .frame(minWidth: 44, minHeight: 44)
            }
        }
        .frame(minWidth: 160, minHeight: 46)
        .padding(.leading, 12)
        .padding(.trailing, 4)
        .background(Color(.secondarySystemGroupedBackground), in: .rect(cornerRadius: 12))
    }

    private var filterMenu: some View {
        Menu {
            Picker("Show rides", selection: $filter) {
                ForEach(RideFilter.allCases, id: \.self) { Text($0.title).tag($0) }
            }
        } label: {
            Label(filter.title, systemImage: "line.3.horizontal.decrease")
                .font(.subheadline.weight(.medium))
                .padding(.horizontal, 10)
                .frame(minHeight: 46)
                .background(Color(.secondarySystemGroupedBackground), in: .rect(cornerRadius: 12))
        }
        .accessibilityLabel("Filter rides")
        .accessibilityValue(filter.title)
    }

    private var originName: String {
        if settings.startID == ForecastRouteSettings.entranceID { return String(localized: "Park entrance") }
        return attractions.first { $0.matches(settings.startID) && $0.coordinate != nil }?.name
            ?? savedOriginName ?? String(localized: "Park entrance")
    }

    private func date(_ timestamp: Int) -> Date { Date(timeIntervalSince1970: TimeInterval(timestamp)) }
    private func roundedStart(_ timestamp: Int) -> Int { (timestamp + step - 1) / step * step }
    private func preference(for ride: ForecastRouteRequest.Attraction) -> ForecastRouteSettings.Preference? {
        settings.preferences[ride.settingsID] ?? settings.preferences[ride.id]
    }
    private func required(_ ride: ForecastRouteRequest.Attraction) -> Bool { preference(for: ride)?.required ?? ride.required }
    private func priority(_ ride: ForecastRouteRequest.Attraction) -> Double { preference(for: ride)?.priority ?? ride.preference }

    private func editPreference(for ride: ForecastRouteRequest.Attraction,
                                change: (inout ForecastRouteSettings.Preference) -> Void) {
        var updated = preference(for: ride) ?? .init()
        change(&updated)
        setPreference(updated.priority == nil && updated.required == nil ? nil : updated, for: ride)
    }

    private func setPreference(_ preference: ForecastRouteSettings.Preference?, for ride: ForecastRouteRequest.Attraction) {
        var updated = settings
        if ride.settingsID != ride.id { updated.preferences.removeValue(forKey: ride.id) }
        updated.preferences[ride.settingsID] = preference
        settings = updated
    }
}

private struct ForecastRidePriorityCard: View {
    let ride: ForecastRouteRequest.Attraction
    let advanced: Bool
    let mustDo: Bool
    let priority: Double
    let hasForecast: Bool
    let edited: Bool
    let hasFineScore: Bool
    let setPriority: (PriorityLevel) -> Void
    let setScore: (Int) -> Void
    let toggleMustDo: () -> Void
    let reset: () -> Void
    @State private var sliderValue: Double?

    private var level: PriorityLevel { PriorityLevel.from(weight: PriorityLevel.modelWeight(fromScore: priority)) }
    private var score: Int { Int((sliderValue ?? priority).rounded()) }
    private var status: String? {
        if ride.completed { return String(localized: "Already ridden") }
        if ride.coordinate == nil { return String(localized: "No map location") }
        if hasForecast && !ride.forecasted { return String(localized: "No route forecast today") }
        return ride.catalogRide?.hubName
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .top, spacing: 8) {
                VStack(alignment: .leading, spacing: 4) {
                    Text(ride.name)
                        .font(.headline)
                        .accessibilityAddTraits(.isHeader)
                    if let status {
                        Text(status).font(.subheadline).foregroundStyle(.secondary)
                    }
                }
                Spacer(minLength: 0)
                if edited {
                    Button(action: reset) {
                        Image(systemName: "arrow.counterclockwise")
                            .foregroundStyle(.secondary)
                            .frame(width: 44, height: 44)
                            .background(Color(.tertiarySystemFill), in: Circle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("Reset \(ride.name) to defaults")
                }
                Button(action: toggleMustDo) {
                    Image(systemName: mustDo ? "star.fill" : "star")
                        .font(.body.weight(.semibold))
                        .foregroundStyle(mustDo ? Color.accentColor : .secondary)
                        .frame(width: 44, height: 44)
                        .background(mustDo ? Color.accentColor.opacity(0.12) : Color(.tertiarySystemFill), in: Circle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel("Must-do, \(ride.name)")
                .accessibilityValue(mustDo ? "On" : "Off")
            }
            if advanced {
                LabeledContent("Priority") { Text("\(score) / 100") }
                    .font(.subheadline.monospacedDigit())
                Slider(value: Binding(get: { sliderValue ?? priority }, set: { sliderValue = $0 }),
                       in: 0...100, step: 1, onEditingChanged: { if !$0 { commitSlider() } })
                    .accessibilityLabel("Priority, \(ride.name)")
                    .accessibilityValue("\(score) out of 100")
                    .accessibilityAdjustableAction { direction in
                        switch direction {
                        case .increment: setScore(min(100, score + 1))
                        case .decrement: setScore(max(0, score - 1))
                        @unknown default: break
                        }
                    }
            } else {
                ViewThatFits(in: .horizontal) {
                    HStack(spacing: 5) { priorityButtons(PriorityLevel.allCases) }
                    VStack(spacing: 5) {
                        HStack(spacing: 5) { priorityButtons([.skip, .low]) }
                        HStack(spacing: 5) { priorityButtons([.medium, .high]) }
                    }
                }
                if hasFineScore && score != level.score {
                    Text("Fine score: \(score) / 100")
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
            }
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color(.secondarySystemGroupedBackground), in: .rect(cornerRadius: 16))
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("route-priority-\(ride.id)")
        .onDisappear(perform: commitSlider)
    }

    private func priorityButtons(_ levels: [PriorityLevel]) -> some View {
        ForEach(levels) { choice in
            Button { setPriority(choice) } label: {
                Text(choice.title)
                    .font(.subheadline.weight(level == choice ? .semibold : .medium))
                    .fixedSize()
                    .padding(.horizontal, 6)
                    .frame(maxWidth: .infinity, minHeight: 44)
                    .foregroundStyle(level == choice ? Color.accentColor : Color.primary)
                    .background(level == choice ? Color.accentColor.opacity(0.13) : Color(.tertiarySystemFill),
                                in: .rect(cornerRadius: 9))
                    .overlay {
                        if level == choice {
                            RoundedRectangle(cornerRadius: 9).strokeBorder(Color.accentColor, lineWidth: 1.5)
                        }
                    }
            }
            .buttonStyle(.plain)
            .accessibilityLabel("\(ride.name): \(choice.title)")
            .accessibilityAddTraits(level == choice ? .isSelected : [])
        }
    }

    private func commitSlider() {
        guard let value = sliderValue else { return }
        sliderValue = nil
        setScore(Int(value.rounded()))
    }
}

private struct ForecastRouteOriginPicker: View {
    let attractions: [ForecastRouteRequest.Attraction]
    let savedOriginName: String?
    @Binding var selection: String?
    @Environment(\.dismiss) private var dismiss
    @State private var query = ""

    var body: some View {
        List {
            if query.isEmpty {
                Section {
                    let entrance = String(localized: "Park entrance")
                    choice(savedOriginName ?? entrance, id: nil, icon: "location")
                    if savedOriginName != nil {
                        choice(entrance, id: ForecastRouteSettings.entranceID, icon: "door.left.hand.open")
                    }
                }
            }
            Section("Attractions") {
                ForEach(attractions.filter { $0.coordinate != nil && (query.isEmpty || FuzzyMatch.matches(query, in: $0.name)) }) {
                    choice($0.name, id: $0.settingsID, icon: "mappin", selected: $0.matches(selection))
                }
            }
        }
        .searchable(text: $query, prompt: "Find a start location")
        .navigationTitle("Start location")
        .navigationBarTitleDisplayMode(.inline)
    }

    private func choice(_ name: String, id: String?, icon: String, selected isSelected: Bool? = nil) -> some View {
        let selected = isSelected ?? (selection == id || (id == nil && savedOriginName == nil
                                                           && selection == ForecastRouteSettings.entranceID))
        return Button {
            selection = id
            dismiss()
        } label: {
            HStack {
                Label(name, systemImage: icon)
                Spacer()
                if selected { Image(systemName: "checkmark").accessibilityHidden(true) }
            }
        }
        .accessibilityAddTraits(selected ? .isSelected : [])
    }
}
