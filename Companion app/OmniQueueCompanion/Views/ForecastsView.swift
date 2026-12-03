import CoreLocation
import MapKit
import SwiftUI
import UIKit

struct ForecastsView: View {
    let planner: AppSession?
    @Binding var appearance: AppAppearance
    @Environment(\.scenePhase) private var scenePhase
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.accessibilityReduceTransparency) private var reduceTransparency
    @Environment(\.dynamicTypeSize) private var typeSize
    @ScaledMetric(relativeTo: .title) private var parkTitleLineHeight = 36.0
    @ScaledMetric(relativeTo: .subheadline) private var hoursLineHeight = 20.0
    @ScaledMetric(relativeTo: .subheadline) private var stopCardWidth = 140.0
    private let routeBlue = Color(red: 0.16, green: 0.60, blue: 1)
    fileprivate static let routeStroke = StrokeStyle(lineWidth: 4, lineCap: .round, lineJoin: .round)

    private struct RideSelection: Identifiable {
        let park: ForecastPark
        let ride: ForecastRide
        let presentationID = UUID()
        var id: String { "\(park.id)/\(ride.id)" }
    }

    private struct RouteEditorSelection: Identifiable, Equatable {
        let id = UUID()
        let park: ForecastPark
        let section: ForecastRouteEditor.SectionTab
        let ride: ForecastRide?
        let suggestedStart: Int?
        let activeStart: Int?
        let initialSettings: ForecastRouteSettings
    }

    private struct ParkPins: Identifiable {
        let park: ForecastPark
        let snapshot: WaitSnapshot?
        let rides: [ForecastRide]
        var id: String { park.id }
    }

    private enum RouteStopSelection: Equatable {
        case ride(String)
        case exit

        init(_ stop: PlannerMapRoute.Stop) {
            self = stop.rideID.map(Self.ride) ?? .exit
        }
    }

    private struct CameraFlight: Equatable {
        let start: MapCamera
        let destination: MapCamera
        let expanded: Bool
        private let id = UUID()

        static func == (lhs: Self, rhs: Self) -> Bool { lhs.id == rhs.id }

        func timeline() -> KeyframeTimeline<MapCamera> {
            let travel = MKMapPoint(start.centerCoordinate).distance(to: MKMapPoint(destination.centerCoordinate))
            let viewingDistance = max(start.distance, destination.distance)
            let needsOverview = travel > viewingDistance * 1.8
            let zoomChange = abs(log10(max(1, start.distance) / max(1, destination.distance)))
            let duration = needsOverview
                ? min(2.6, 1.15 + log10(travel / viewingDistance) * 0.55)
                : min(1.5, 0.7 + max(0, zoomChange - 0.6) * 0.35)
            let overviewDistance = max(viewingDistance, min(travel * 0.85, 15_000_000))
            let heading = start.heading + (destination.heading - start.heading).remainder(dividingBy: 360)
            let zeroCoordinate = CLLocationCoordinate2D(latitude: 0, longitude: 0)
            let centers = needsOverview
                ? [(start.centerCoordinate, duration * 0.27), (destination.centerCoordinate, duration * 0.46),
                   (destination.centerCoordinate, duration * 0.27)]
                : [(destination.centerCoordinate, duration)]
            let distances = needsOverview
                ? Self.zoom(from: start.distance, to: overviewDistance, duration: duration * 0.33)
                    + [CubicKeyframe(overviewDistance, duration: duration * 0.34, startVelocity: 0, endVelocity: 0)]
                    + Self.zoom(from: overviewDistance, to: destination.distance, duration: duration * 0.33)
                : Self.zoom(from: start.distance, to: destination.distance, duration: duration)

            return KeyframeTimeline(initialValue: start) {
                KeyframeTrack(\.centerCoordinate) {
                    for (center, time) in centers {
                        CubicKeyframe(center, duration: time,
                                      startVelocity: zeroCoordinate, endVelocity: zeroCoordinate)
                    }
                }
                KeyframeTrack(\.distance) {
                    for keyframe in distances { keyframe }
                }
                KeyframeTrack(\.heading) {
                    CubicKeyframe(heading, duration: duration, startVelocity: 0, endVelocity: 0)
                }
                KeyframeTrack(\.pitch) {
                    CubicKeyframe(destination.pitch, duration: duration, startVelocity: 0, endVelocity: 0)
                }
            }
        }

        private static func zoom(from start: Double, to end: Double, duration: TimeInterval) -> [CubicKeyframe<Double>] {
            // Equal changes in zoom level feel even across street and continental scales.
            let steps = 10
            let startLevel = log(max(1, start))
            let levelChange = log(max(1, end)) - startLevel
            return (1...steps).map { step in
                let progress = Double(step) / Double(steps)
                let eased = progress * progress * (3 - 2 * progress)
                let distance = step == steps ? end : exp(startLevel + levelChange * eased)
                return CubicKeyframe(distance, duration: duration / Double(steps),
                                     startVelocity: step == 1 ? 0 : nil, endVelocity: step == steps ? 0 : nil)
            }
        }
    }

    @AppStorage("omniqueue.forecast.park") private var focusedParkID = "disneyland"
    @Namespace private var mapTransition
    @State private var store = ForecastMapStore()
    @State private var location = ForecastMapLocation()
    @State private var centerWhenLocated = false
    @State private var previewCamera: MapCameraPosition = .automatic
    @State private var expandedCamera: MapCameraPosition = .automatic
    @State private var previewMapSize: CGSize = .zero
    @State private var expandedMapSize: CGSize = .zero
    @State private var lastCamera: MapCamera?
    @State private var cameraFlight: CameraFlight?
    @State private var viewport: MKCoordinateRegion?
    @State private var showsParkSummaries = false
    @State private var mapExpanded = false
    @State private var aerial = true
    @State private var refreshing = false
    @State private var now = Date()
    @State private var selectedTime: Int?
    @State private var playing = false
    @State private var forecastRide: RideSelection?
    @State private var showsRides = false
    @State private var query = ""
    @State private var routePark: String?
    @State private var selectedRouteStop: RouteStopSelection?
    @State private var previewRouteEditor: RouteEditorSelection?
    @State private var expandedRouteEditor: RouteEditorSelection?
    @State private var showsSettings = false
    @State private var showsLivePlanner = false
    @State private var opensRouteAfterLivePlanner = false
    @State private var routeStart = 0
    @State private var routePaused = false
    @AppStorage("omniqueue.forecast.routeSettings") private var routeSettingsData = Data()
    @State private var routeResults: RouteResults?
    @State private var finishedRouteKey: RouteSearchKey?
    @State private var routeCandidate: RouteCandidate?
    @State private var routeProgress: ForecastRouteSearch.Progress?
    @State private var routeError: String?

    private struct RouteSearchKey: Equatable {
        let park: String
        let forecast: UUID
        let rides: [ForecastRide]
        let scheduled: [Int]
        let start: Int
        let guest: GuestState?
        let settings: ForecastRouteSettings
    }

    private struct RouteResults: Sendable {
        let plan: ForecastRoutePlan
        var cursor: ForecastRouteSearch.Options
        var options: [ForecastRouteSearch.Option]
        var following: ForecastRouteSearch.Option?
        var selected = 0

        init(plan: ForecastRoutePlan, cursor: ForecastRouteSearch.Options) {
            self.plan = plan
            var cursor = cursor
            options = cursor.next().map { [$0] } ?? []
            following = cursor.next()
            self.cursor = cursor
        }

        var hasNext: Bool { selected + 1 < options.count || following != nil }

        mutating func selectNext() {
            guard hasNext else { return }
            if selected + 1 == options.count, let following {
                options.append(following)
                self.following = cursor.next()
            }
            selected += 1
        }
    }

    private struct RouteCandidate: Sendable {
        let plan: ForecastRoutePlan
        let option: ForecastRouteSearch.Option
    }

    private enum RouteEvent: Sendable {
        case progress(ForecastRouteSearch.Progress, ForecastRoutePlan)
        case results(RouteResults)
    }

    private var focus: ForecastPark? { store.parks.first { $0.id == focusedParkID } ?? store.parks.first }
    private var showingRoute: Bool { routePark != nil && routePark == focus?.entityID }
    private var routeSettings: [String: ForecastRouteSettings] {
        (try? JSONDecoder().decode([String: ForecastRouteSettings].self, from: routeSettingsData)) ?? [:]
    }
    private var routeRequest: ForecastRouteRequest? {
        guard showingRoute, let park = focus else { return nil }
        // Keep the current search running while the editor saves changes.
        if let editor = previewRouteEditor ?? expandedRouteEditor,
           editor.park.id == park.id, let start = editor.activeStart {
            return forecastRequest(for: park, start: start, settings: editor.initialSettings)
        }
        return forecastRequest(for: park, start: routeStart, settings: savedSettings(for: park))
    }
    private func forecastRequest(for park: ForecastPark, start: Int, settings: ForecastRouteSettings) -> ForecastRouteRequest? {
        guard let data = store.data[park.id], let day = data.day, let forecast = data.forecast,
              forecast.date == day.date, !forecast.snapshots.isEmpty else { return nil }
        let parkPlanner = planner(for: park)
        return ForecastRouteRequest(park: park, day: day, forecast: forecast, rides: data.rides,
                                    catalog: parkPlanner?.catalog, guest: parkPlanner?.state, settings: settings,
                                    requestedStart: start)
    }
    private func planner(for park: ForecastPark) -> AppSession? {
        planner?.catalog.parkEntityId == park.entityID ? planner : nil
    }
    private func savedSettings(for park: ForecastPark) -> ForecastRouteSettings {
        var settings = routeSettings[park.id] ?? ForecastRouteSettings()
        if let opening = store.data[park.id]?.day?.scheduled.first {
            if let start = settings.startTime, start < opening { settings.startTime = nil }
            if let leave = settings.leave, leave < opening { settings.leave = nil }
        }
        return settings
    }
    private var routeSearchKey: RouteSearchKey? {
        guard !routePaused, let request = routeRequest, let data = focusedData else { return nil }
        return RouteSearchKey(park: request.park.id, forecast: data.forecastRevision, rides: request.rides,
                              scheduled: request.day.scheduled, start: request.requestedStart, guest: request.guest,
                              settings: request.settings)
    }
    private var routeStops: [PlannerMapRoute.Stop] { mapRoute?.stops ?? [] }
    private var highlightedRouteSlot: Int? {
        let stops = routeStops
        return stops.first { RouteStopSelection($0) == selectedRouteStop }?.slot ?? stops.first?.slot
    }
    private var mapRoute: PlannerMapRoute? {
        guard showingRoute else { return nil }
        if let routeResults, routeResults.options.indices.contains(routeResults.selected) {
            return PlannerMapRoute(plan: routeResults.plan, option: routeResults.options[routeResults.selected])
        }
        if let routeCandidate {
            return PlannerMapRoute(plan: routeCandidate.plan, option: routeCandidate.option)
        }
        return nil
    }
    private var focusedData: ForecastMapData? { focus.flatMap { store.data[$0.id] } }
    private var timelineData: ForecastMapData? {
        guard let forecastRide else { return focusedData }
        return store.data[forecastRide.park.id]
    }
    private var ticks: [Int] { timelineData?.day?.timeline ?? [] }
    private var nowTick: Int { Int(now.timeIntervalSince1970) / 300 * 300 }
    private var liveIndex: Int { ticks.lastIndex(where: { $0 <= nowTick }) ?? 0 }
    private var index: Int {
        guard let selectedTime else { return liveIndex }
        let ticks = ticks
        return ticks.indices.min(by: { abs(ticks[$0] - selectedTime) < abs(ticks[$1] - selectedTime) }) ?? liveIndex
    }
    private var highlightedTime: Int { selectedTime ?? Int(now.timeIntervalSince1970) }
    private var isForecast: Bool { selectedTime.map { $0 > nowTick } ?? false }
    private var focusedSnapshot: WaitSnapshot? { focusedData?.snapshot(at: selectedTime, now: nowTick) }

    private var visibleParks: [ForecastPark] {
        guard let focus else { return [] }
        return [focus] + store.parks.filter { park in
            guard park.id != focus.id else { return false }
            if let viewport, contains(park, in: viewport) { return true }
            return abs(park.latitude - focus.latitude) < 0.065 && abs(park.longitude - focus.longitude) < 0.065
        }
    }

    var body: some View {
        let search = routeSearchKey
        NavigationStack {
            Group {
                if let focus {
                    ScrollView {
                        VStack(alignment: .leading, spacing: 14) {
                            parkHeader(focus)
                            mapPreview(focus)
                            planningControls(focus)
                            if let forecastRide, !mapExpanded {
                                timelineCard(forecastRide.park, compact: false, inspecting: true)
                            } else if showingRoute {
                                routePanel
                            } else {
                                waitsPanel(focus)
                            }
                            Link("Wait data from ThemeParks.wiki", destination: AppLinks.themeParksWiki)
                                .font(.footnote)
                        }
                        .padding(.horizontal, 16)
                        .padding(.top, 4)
                        .padding(.bottom, 16)
                        .frame(maxWidth: 720)
                        .frame(maxWidth: .infinity)
                    }
                    .refreshable { await refresh() }
                    .background(pageBackground.ignoresSafeArea())
                } else if let error = store.parksError {
                    ContentUnavailableView {
                        Label("Parks unavailable", systemImage: "map")
                    } description: {
                        Text(error)
                    } actions: {
                        Button("Try Again") { Task { await initialize() } }.buttonStyle(.bordered)
                    }
                } else {
                    ProgressView("Loading parks")
                }
            }
            .accessibilityHidden(mapExpanded)
            .navigationTitle("Park Map")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) { mapOptions }
            }
            .sheet(isPresented: $showsSettings) {
                SettingsView(appearance: $appearance, planner: focus.flatMap { planner(for: $0) })
            }
            .sheet(isPresented: $showsLivePlanner, onDismiss: openRouteFromLivePlanner) {
                if let focus, let session = planner(for: focus) {
                    NavigationStack {
                        PlanView {
                            opensRouteAfterLivePlanner = true
                            showsLivePlanner = false
                        }
                        .environment(session)
                    }
                }
            }
            .sheet(item: $previewRouteEditor) { routeEditor($0) }
            .sheet(isPresented: $showsRides, onDismiss: { query = "" }) {
                if let focus { attractions(focus) }
            }
            .fullScreenCover(isPresented: $mapExpanded, onDismiss: fitPreviewRouteAfterClosing) {
                expandedMap
            }
        }
        .task { await initialize() }
        .onChange(of: mapRoute?.routeNodes) { previous, nodes in
            if nodes != nil, previous == nil || routeResults != nil { fitRouteUnlessPanned() }
        }
        .onChange(of: routeResults != nil) { _, finished in
            if finished { fitRouteUnlessPanned() }
        }
        .onChange(of: previewRouteEditor ?? expandedRouteEditor) { previous, current in
            guard current == nil, let previous, previous.activeStart != nil, routePark == previous.park.entityID,
                  previous.initialSettings != savedSettings(for: previous.park) else { return }
            routePaused = false
        }
        .task(id: cameraFlight) {
            if let cameraFlight { await animateCamera(cameraFlight) }
        }
        .task(id: search) { await buildRoute(search) }
        .task(id: visibleParks.map(\.id)) { await store.load(visibleParks.map(\.id)) }
        .task(id: playing) { await play() }
        .task {
            while !Task.isCancelled {
                do { try await Task.sleep(for: .seconds(30)) } catch { break }
                now = Date()
            }
        }
        .onChange(of: ticks) { _, values in
            guard forecastRide == nil, let selectedTime, !values.contains(selectedTime) else { return }
            playing = false
            self.selectedTime = nil
        }
        .onChange(of: scenePhase) { _, phase in
            if phase == .active {
                now = Date()
                if store.requests.isEmpty { Task { await store.load(visibleParks.map(\.id)) } }
            }
        }
        .onChange(of: scenePhase == .active, initial: true) { _, visible in
            location.setUpdatesEnabled(visible)
        }
        .onChange(of: location.fix) { _, fix in
            guard centerWhenLocated, let fix else { return }
            centerWhenLocated = false
            centerMap(on: fix)
        }
        .onChange(of: location.denied) { _, denied in
            if denied { centerWhenLocated = false }
        }
    }

    private var mapOptions: some View {
        Menu("Map options", systemImage: "ellipsis.circle") {
            if let focus, planner(for: focus) != nil {
                Button("Disneyland live planner", systemImage: "list.bullet.clipboard") { showsLivePlanner = true }
            }
            Button("Settings", systemImage: "gearshape") { showsSettings = true }
        }
    }

    private var pageBackground: some View {
        Color(.systemGroupedBackground)
            .overlay(alignment: .top) {
                LinearGradient(colors: [Color.accentColor.opacity(0.15), .clear], startPoint: .top, endPoint: .bottom)
                    .frame(height: 270)
            }
    }

    private func parkHeader(_ park: ForecastPark) -> some View {
        let titleLines = typeSize.isAccessibilitySize ? 2 : 1
        return HStack(alignment: .top, spacing: 10) {
            VStack(alignment: .leading, spacing: 5) {
                parkPicker {
                    HStack(spacing: 8) {
                        Text(park.name)
                            .font(.system(.title, design: .serif).weight(.semibold))
                            .multilineTextAlignment(.leading)
                            .lineLimit(titleLines, reservesSpace: true)
                            .minimumScaleFactor(0.72)
                        Image(systemName: "chevron.down")
                            .font(.caption.weight(.bold))
                            .foregroundStyle(Color.accentColor)
                            .accessibilityHidden(true)
                    }
                    .foregroundStyle(.primary)
                    .frame(height: max(44, parkTitleLineHeight * Double(titleLines)), alignment: .leading)
                }
                .accessibilityLabel("Park, \(park.name)")
                operatingHoursLabel(park)
                    .font(.subheadline.monospacedDigit())
                    .frame(height: hoursLineHeight, alignment: .leading)
                    .accessibilityIdentifier("park-operating-hours")
            }
            Spacer(minLength: 4)
            Button {
                Task { await refresh() }
            } label: {
                Group {
                    if refreshing {
                        ProgressView().controlSize(.small)
                    } else {
                        Image(systemName: "arrow.clockwise").font(.subheadline.weight(.semibold))
                    }
                }
                .frame(width: 32, height: 32)
                .background(.thinMaterial, in: Circle())
                .frame(width: 44, height: 44)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .foregroundStyle(Color.accentColor)
            .accessibilityLabel(refreshing ? "Refreshing waits" : "Refresh waits")
            .disabled(refreshing)
        }
    }

    private func parkPicker<PickerLabel: View>(@ViewBuilder label: () -> PickerLabel) -> some View {
        Menu {
            ForEach(store.parks) { park in
                Button {
                    jump(to: park)
                } label: {
                    if park.id == focus?.id { Label(park.name, systemImage: "checkmark") }
                    else { Text(park.name) }
                }
            }
        } label: {
            label()
        }
        .accessibilityIdentifier("map-park-picker")
    }

    @ViewBuilder
    private func mapPreview(_ park: ForecastPark) -> some View {
        let preview = map(park, expanded: false, camera: $previewCamera)
            .frame(height: 330)
            .clipShape(.rect(cornerRadius: 21))
            .accessibilityAction(named: "Expand map") { expandMap(park) }
        if #available(iOS 18.0, *) {
            preview.matchedTransitionSource(id: "park-map", in: mapTransition)
        } else {
            preview
        }
    }

    @ViewBuilder
    private var expandedMap: some View {
        if let park = focus {
            let expanded = map(park, expanded: true, camera: $expandedCamera)
                .sheet(item: $expandedRouteEditor) { routeEditor($0) }
            if #available(iOS 18.0, *) {
                expanded.navigationTransition(.zoom(sourceID: "park-map", in: mapTransition))
            } else {
                expanded
            }
        }
    }

    private func map(_ park: ForecastPark, expanded: Bool, camera: Binding<MapCameraPosition>) -> some View {
        let inspection = mapExpanded == expanded ? forecastRide : nil
        let pins = (showsParkSummaries ? store.parks : visibleParks).map { item in
            let data = store.data[item.id]
            return ParkPins(park: item, snapshot: data?.snapshot(at: selectedTime, now: nowTick), rides: data?.rides ?? [])
        }
        // Constrain MapKit to the card's actual size. Its intrinsic width can
        // otherwise extend under the rounded clipping and cut off attribution.
        return GeometryReader { geometry in
            MapReader { proxy in
                mapTiles(park, pins: pins, expanded: expanded, camera: camera, proxy: proxy)
                    .frame(width: geometry.size.width, height: geometry.size.height)
                    .background {
                        ForecastMapTapObserver(onTap: inspection.map { selection in
                            { dismissForecastAfterMapTap(selection) }
                        })
                    }
                    .onGeometryChange(for: CGSize.self, of: \.size) { size in
                        if expanded { expandedMapSize = size }
                        else { previewMapSize = size }
                    }
                    .overlay {
                        if let mapRoute, mapExpanded == expanded,
                           scenePhase == .active, !reduceMotion {
                            RouteDirectionLights(route: mapRoute, proxy: proxy)
                                .allowsHitTesting(false)
                                .accessibilityHidden(true)
                        }
                    }
            }
        }
        .overlay(alignment: .top) {
            HStack(spacing: 8) {
                Button { aerial.toggle() } label: {
                    control(aerial ? "Street map" : "Aerial map", icon: aerial ? "map" : "globe.americas")
                }
                locationMenu(park)
                if expanded {
                    parkPicker { control("Jump to a park", icon: "mappin.and.ellipse") }
                }
                Spacer(minLength: 4)
                Button {
                    if expanded {
                        restorePreviewCamera()
                        mapExpanded = false
                    } else {
                        expandMap(park)
                    }
                } label: {
                    control(expanded ? "Close full-screen map" : "Expand map",
                            icon: expanded ? "arrow.down.right.and.arrow.up.left" : "arrow.up.left.and.arrow.down.right")
                }
            }
            .buttonStyle(.plain)
            .padding(10)
        }
        .overlay(alignment: .bottomTrailing) {
            ZStack {
                if let inspection {
                    forecastChart(inspection, height: expanded ? 144 : 122, dismiss: { forecastRide = nil })
                        .frame(maxWidth: expanded ? 350 : 290)
                        .shadow(color: .black.opacity(0.22), radius: 12, y: 5)
                        .accessibilityElement(children: .contain)
                        .accessibilityIdentifier("ride-forecast-popup")
                        .padding(.trailing, 12)
                        .padding(.bottom, 24)
                        .transition(.opacity.combined(with: .scale(scale: 0.97)))
                }
            }
            .animation(reduceMotion ? nil : .easeOut(duration: 0.18), value: inspection?.id)
        }
        .safeAreaInset(edge: .bottom, spacing: 0) {
            if expanded {
                VStack(spacing: 8) {
                    planningControls(park, overMap: true)
                    if let inspection {
                        timelineCard(inspection.park, compact: true, inspecting: true)
                    } else if showingRoute {
                        routePanel
                    } else {
                        timelineCard(park, compact: true)
                    }
                }
                .frame(maxWidth: 440)
                .padding(.horizontal, 12)
                .padding(.bottom, 10)
            }
        }
    }

    private func planningControls(_ park: ForecastPark, overMap: Bool = false) -> some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 8) { planningButtons(park, overMap: overMap) }
            VStack(spacing: 8) { planningButtons(park, overMap: overMap) }
        }
    }

    @ViewBuilder
    private func planningButtons(_ park: ForecastPark, overMap: Bool) -> some View {
        Button {
            openRouteEditor(for: park, section: .visit)
        } label: {
            Label(showingRoute ? "Edit Route" : "Plan Route",
                  systemImage: "point.topleft.down.to.point.bottomright.curvepath")
        }
        .buttonStyle(MapPlanningButtonStyle(tint: Color(red: 0.89, green: 0.43, blue: 0.18), overMap: overMap))
        .accessibilityIdentifier("map-plan-route")

        Button {
            openRouteEditor(for: park, section: .rides)
        } label: {
            Label("Ride priorities", systemImage: "star")
        }
        .buttonStyle(MapPlanningButtonStyle(tint: Color(red: 0.27, green: 0.55, blue: 0.87), overMap: overMap))
        .accessibilityIdentifier("map-ride-priorities")
    }

    private func expandMap(_ park: ForecastPark) {
        guard !mapExpanded else { return }
        cameraFlight = nil
        expandedCamera = .camera(lastCamera ?? defaultCamera(park))
        mapExpanded = true
    }

    private func mapTiles(_ park: ForecastPark, pins: [ParkPins], expanded: Bool,
                          camera: Binding<MapCameraPosition>, proxy: MapProxy) -> some View {
        let itinerary = mapRoute
        let scheduledRideIDs = Set(itinerary?.stops.compactMap(\.rideID) ?? [])
        let titleIDs = routeTitleIDs(itinerary?.pins ?? [], proxy: proxy)
        return Map(position: camera, interactionModes: .all) {
            if let itinerary {
                ForEach(itinerary.legs) { leg in
                    MapPolyline(coordinates: leg.coordinates)
                        .stroke(Color(red: 0.06, green: 0.11, blue: 0.22),
                                style: StrokeStyle(lineWidth: 7, lineCap: .round, lineJoin: .round))
                        .mapOverlayLevel(level: .aboveLabels)
                }
                ForEach(itinerary.legs) { leg in
                    MapPolyline(coordinates: leg.coordinates)
                        .stroke(routeBlue, style: Self.routeStroke)
                        .mapOverlayLevel(level: .aboveLabels)
                }
                Annotation("Starting point", coordinate: itinerary.origin, anchor: .top) {
                    Image(systemName: "location.circle.fill")
                        .font(.title2)
                        .foregroundStyle(.white, Color(red: 0.13, green: 0.25, blue: 0.46))
                        .padding(3)
                        .accessibilityLabel("Starting point")
                }
                .annotationTitles(.hidden)
                if !showsParkSummaries {
                    ForEach(itinerary.pins) { pin in
                        Annotation(pin.stop.label, coordinate: pin.coordinate) {
                            routeRideMarker(pin.stop, park: park)
                        }
                        .annotationTitles(titleIDs.contains(pin.id) ? .visible : .hidden)
                    }
                }
            }
            if location.authorized, let fix = location.fix {
                Annotation("Your location", coordinate: fix.coordinate) {
                    ForecastLocationMarker(location: location)
                }
                .annotationTitles(.hidden)
            }
            ForEach(pins) { group in
                if showsParkSummaries || (group.rides.isEmpty && group.park.entityID != routePark) {
                    Annotation(group.park.name, coordinate: coordinate(group.park)) {
                        Button { jump(to: group.park) } label: { parkPin(group) }
                            .buttonStyle(.plain)
                    }
                } else if let snapshot = group.snapshot {
                    ForEach(group.rides) { ride in
                        if (group.park.entityID != routePark || !scheduledRideIDs.contains(ride.id)),
                           let point = ride.coordinate, let reading = snapshot.readings[ride.id], reading.isComparable {
                            Annotation(ride.name, coordinate: CLLocationCoordinate2D(latitude: point.latitude, longitude: point.longitude)) {
                                Button {
                                    showRideForecast(ride, park: group.park)
                                } label: {
                                    WaitBadge(reading: reading, source: snapshot.source, compact: true)
                                        .frame(minHeight: 44)
                                }
                                .buttonStyle(.plain)
                                .accessibilityLabel("\(ride.name), \(reading.label), \(snapshot.source.rawValue)")
                            }
                        }
                    }
                }
            }
        }
        .mapControls { }
        .mapStyle(aerial ? .imagery(elevation: .realistic) : .standard(elevation: .flat))
        .onChange(of: camera.wrappedValue.positionedByUser) { _, positionedByUser in
            if positionedByUser, mapExpanded == expanded { cameraFlight = nil }
        }
        .onMapCameraChange(frequency: .continuous) { context in
            guard mapExpanded == expanded else { return }
            lastCamera = context.camera
            if location.authorized, location.mapHeading != context.camera.heading {
                location.mapHeading = context.camera.heading
            }
        }
        .onMapCameraChange(frequency: .onEnd) { context in
            if mapExpanded == expanded { cameraChanged(context, positionedByUser: camera.wrappedValue.positionedByUser) }
        }
        .accessibilityLabel("Park wait map")
    }

    private func showRoute(for park: ForecastPark, start: Int?) {
        playing = false
        if focus?.id != park.id { jump(to: park) }
        forecastRide = nil
        let current = Int(Date().timeIntervalSince1970)
        let nextStart = max(start ?? current, current)
        if routePark != park.entityID || routeStart != nextStart {
            selectedRouteStop = nil
        }
        routeStart = nextStart
        routePark = park.entityID
        routePaused = false
    }

    private func hideRoute() {
        routePark = nil
        routePaused = false
        selectedRouteStop = nil
        routeResults = nil
        routeCandidate = nil
    }

    private func buildRoute(_ key: RouteSearchKey?) async {
        guard !Task.isCancelled, key == routeSearchKey else { return }
        if key == finishedRouteKey, routeResults != nil { return }
        routeResults = nil
        routeError = nil
        routeProgress = nil
        if !routePaused { routeCandidate = nil }
        guard let key, let request = routeRequest else { return }
        let step = ForecastRouteSearch.step
        guard request.leave > (request.start + step - 1) / step * step else {
            routeError = "There’s no forecast time left in this visit window."
            return
        }
        routeProgress = .init(fraction: 0, examined: 0, candidate: nil)
        let events = AsyncThrowingStream<RouteEvent, Error>(bufferingPolicy: .bufferingNewest(1)) { updates in
            let worker = Task.detached(priority: .userInitiated) {
                do {
                    let plan = ForecastRoutePlan(request: request)
                    try Task.checkCancellation()
                    let options = try ForecastRouteSearch.solve(plan.input) { progress in
                        updates.yield(.progress(progress, plan))
                    }
                    try Task.checkCancellation()
                    updates.yield(.results(RouteResults(plan: plan, cursor: options)))
                    updates.finish()
                } catch {
                    updates.finish(throwing: error)
                }
            }
            updates.onTermination = { _ in worker.cancel() }
        }
        do {
            for try await event in events {
                guard !Task.isCancelled, key == routeSearchKey else { return }
                switch event {
                case .progress(let progress, let plan):
                    routeProgress = progress
                    if let candidate = progress.candidate {
                        routeCandidate = RouteCandidate(plan: plan, option: candidate)
                    }
                case .results(let results):
                    routeResults = results
                    finishedRouteKey = key
                    routeCandidate = nil
                    routeProgress = nil
                }
            }
        } catch {
            guard !Task.isCancelled, key == routeSearchKey else { return }
            routeProgress = nil
            routeError = "The route couldn’t be calculated."
        }
    }

    private func fitRouteUnlessPanned() {
        let camera = mapExpanded ? expandedCamera : previewCamera
        guard !camera.positionedByUser,
              !routeStops.contains(where: { RouteStopSelection($0) == selectedRouteStop }) else { return }
        fitRoute()
    }

    private func fitRoute() {
        guard let mapRoute else { return }
        let bounds = mapRoute.bounds
        let size = mapExpanded ? expandedMapSize : previewMapSize
        guard size.width > 0, size.height > 0 else {
            setMapPosition(.rect(bounds), animated: true)
            return
        }
        // Let MapKit fit the bounds for this viewport, then ease to its camera.
        let framingMap = MKMapView(frame: CGRect(origin: .zero, size: size))
        framingMap.setVisibleMapRect(bounds, animated: false)
        moveMap(to: MapCamera(framingMap.camera))
    }

    private func routeTitleIDs(_ pins: [PlannerMapRoute.Pin], proxy: MapProxy) -> Set<Int> {
        let selected = pins.first { $0.stop.slot == highlightedRouteSlot }
        var visible = Set([selected?.id].compactMap { $0 })
        guard viewport != nil else { return visible }
        // Give the selected name priority where several stops are close together.
        let frames = pins.compactMap { pin in
            proxy.convert(pin.coordinate, to: .local).map { point in
                (id: pin.id, title: CGRect(x: point.x - 64, y: point.y + 20, width: 128, height: 38),
                 badge: CGRect(x: point.x - 30, y: point.y - 12, width: 60, height: 24))
            }
        }
        var titles = frames.filter { $0.id == selected?.id }.map(\.title)
        for frame in frames where frame.id != selected?.id {
            guard !titles.contains(where: { $0.intersects(frame.title) }),
                  !frames.contains(where: { $0.id != frame.id && $0.badge.intersects(frame.title) }) else { continue }
            titles.append(frame.title)
            visible.insert(frame.id)
        }
        return visible
    }

    private func selectRouteStop(_ stop: PlannerMapRoute.Stop, park: ForecastPark) {
        selectedRouteStop = RouteStopSelection(stop)
        guard let coordinate = mapRoute?.pins.first(where: { $0.stop.slot == stop.slot })?.coordinate else { return }
        let current = lastCamera ?? defaultCamera(park)
        let camera = MapCamera(centerCoordinate: coordinate, distance: min(current.distance, 1_000),
                               heading: current.heading, pitch: current.pitch)
        moveMap(to: camera)
    }

    private func routeRideMarker(_ stop: PlannerMapRoute.Stop, park: ForecastPark) -> some View {
        let isSelected = stop.slot == highlightedRouteSlot
        return Button {
            let alreadyHighlighted = stop.slot == highlightedRouteSlot
            if !alreadyHighlighted || stop.rideID == nil { selectRouteStop(stop, park: park) }
            if alreadyHighlighted || forecastRide != nil, let rideID = stop.rideID {
                let ride = store.data[park.id]?.rides.first { $0.id == rideID }
                    ?? ForecastRide(id: rideID, name: stop.label, coordinate: nil)
                showRideForecast(ride, park: park)
            }
        } label: {
            HStack(spacing: 3) {
                Text(String(stop.slot + 1))
                    .font(.caption2.weight(.semibold).monospacedDigit())
                    .foregroundStyle(.white)
                    .padding(.horizontal, 4)
                    .padding(.vertical, 2)
                    .background(Color(red: 0.13, green: 0.25, blue: 0.46), in: Capsule())
                if let reading = stop.reading {
                    WaitBadge(reading: reading, source: .forecast, compact: true)
                } else {
                    Image(systemName: "door.left.hand.open")
                        .font(.caption2)
                        .padding(4)
                        .background(.regularMaterial, in: Circle())
                }
            }
            .fixedSize()
            .padding(3)
            .background {
                if isSelected { Capsule().fill(routeBlue.opacity(0.25)) }
            }
            .overlay {
                if isSelected { Capsule().strokeBorder(routeBlue, lineWidth: 2) }
            }
            .frame(minWidth: 44, minHeight: 44)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel("Stop \(stop.slot + 1), \(stop.label)\(stop.reading.map { ", forecast " + $0.label } ?? "")")
        .accessibilityHint(stop.rideID != nil && (isSelected || forecastRide != nil)
                           ? "Opens this ride’s forecast" : "Highlights and centers this stop on the map")
        .accessibilityAddTraits(isSelected ? .isSelected : [])
        .accessibilityIdentifier("map-route-stop-\(stop.slot)")
    }

    private var routePanel: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                Text("Your route").font(.headline).accessibilityAddTraits(.isHeader)
                Spacer(minLength: 0)
                if mapRoute != nil {
                    routePanelButton("Fit route", systemImage: "scope", action: fitRoute)
                }
                routePanelButton("Hide route", systemImage: "xmark", action: hideRoute)
            }
            .buttonStyle(.borderless)
            if let request = routeRequest {
                if routePaused {
                    Text("Route search stopped").font(.headline)
                    Button("Search again", systemImage: "play") { routePaused = false }
                } else if let results = routeResults {
                    if results.options.isEmpty {
                        Text("No route fits this visit window").font(.headline)
                        let required = results.plan.attractions.filter { $0.required && !$0.completed }
                        if !required.isEmpty {
                            Text("Required stops \(required.map(\.name).joined(separator: ", "))")
                                .font(.footnote)
                                .foregroundStyle(.secondary)
                        }
                    } else {
                        routeOptionPicker(results)
                        routeSchedule(plan: results.plan, option: results.options[results.selected], park: request.park)
                    }
                    if results.plan.missingLocations > 0 {
                        Text("\(results.plan.missingLocations) forecast attractions are missing map locations.")
                            .font(.footnote)
                            .foregroundStyle(.secondary)
                    }
                } else if let routeError {
                    Text(routeError).font(.footnote)
                } else {
                    Text("Optimizing route on this device").font(.subheadline)
                    ProgressView(value: routeProgress.flatMap { $0.fraction >= 0.005 ? min($0.fraction, 0.99) : nil })
                        .progressViewStyle(.linear)
                        .accessibilityLabel("Route search progress")
                    Text("\(routeProgress?.examined ?? 0, format: .number) states checked")
                        .font(.caption)
                        .monospacedDigit()
                        .foregroundStyle(.secondary)
                    Button("Stop search", role: .cancel) { routePaused = true }
                        .font(.footnote)
                }
                if let candidate = routeCandidate {
                    Text("Best route found so far").font(.caption.weight(.semibold))
                    routeSchedule(plan: candidate.plan, option: candidate.option, park: request.park)
                }
            } else if let park = focus {
                if store.requests[park.id] != nil || refreshing {
                    ProgressView("Loading wait forecasts")
                } else {
                    Text(dataStatus(park) ?? "No wait forecast is available for route planning.")
                        .font(.footnote)
                    Button("Refresh forecasts", systemImage: "arrow.clockwise") {
                        Task { await refresh() }
                    }
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(12)
        .background(.regularMaterial, in: .rect(cornerRadius: 18))
    }

    private func routePanelButton(_ title: String, systemImage: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Label(title, systemImage: systemImage)
                .labelStyle(.iconOnly)
                .frame(minWidth: 44, minHeight: 44)
                .contentShape(Rectangle())
        }
    }

    private func routeSchedule(plan: ForecastRoutePlan, option: ForecastRouteSearch.Option, park: ForecastPark) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("\(option.stops.count) rides · Exit at \(park.clock(option.exitTime))")
                .font(.subheadline.weight(.semibold))
            Text("Start at \(park.clock(plan.input.start)) · Waits forecast at queue entry")
                .font(.caption)
                .foregroundStyle(.secondary)
            if option.stops.isEmpty {
                Text("No attractions scheduled.").font(.footnote)
            }
            ScrollViewReader { proxy in
                ScrollView(.horizontal) {
                    HStack(spacing: 8) {
                        ForEach(routeStops) { stop in routeStopCard(stop, park: park) }
                    }
                }
                .onChange(of: highlightedRouteSlot, initial: true) { _, slot in
                    if let slot { proxy.scrollTo(slot) }
                }
            }
            let walkingEstimate = mapRoute?.usesWalkingEstimates == true
            let durationEstimate = option.stops.contains { plan.attractions[$0.ride].catalogRide == nil }
            if walkingEstimate || durationEstimate {
                DisclosureGroup("Route estimates") {
                    VStack(alignment: .leading, spacing: 4) {
                        if walkingEstimate { Text("Walking times include estimates where mapped walkways are unavailable.") }
                        if durationEstimate { Text("Rides without a listed duration are estimated at 5 minutes.") }
                    }
                    .padding(.top, 4)
                    .foregroundStyle(.secondary)
                }
                .font(.caption)
            }
            if mapRoute?.legs.isEmpty == false {
                Link("Walkways © OpenStreetMap contributors", destination: AppLinks.openStreetMapCopyright)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
    }

    @ViewBuilder
    private func routeOptionPicker(_ results: RouteResults) -> some View {
        if results.options.count > 1 || results.following != nil {
            HStack {
                Button {
                    selectedRouteStop = nil
                    routeResults?.selected -= 1
                } label: {
                    Image(systemName: "chevron.left")
                        .frame(minWidth: 44, minHeight: 44)
                        .background(Color(.secondarySystemGroupedBackground), in: Circle())
                }
                .disabled(results.selected == 0)
                .accessibilityLabel("Previous route")
                Spacer()
                VStack(spacing: 2) {
                    Text("Equally good routes").font(.caption).foregroundStyle(.secondary)
                    if results.following == nil {
                        Text("Option \(results.selected + 1) of \(results.options.count)")
                    } else {
                        Text("Option \(results.selected + 1)")
                    }
                }
                .font(.subheadline.weight(.semibold))
                .accessibilityElement(children: .combine)
                Spacer()
                Button {
                    selectedRouteStop = nil
                    routeResults?.selectNext()
                } label: {
                    Image(systemName: "chevron.right")
                        .frame(minWidth: 44, minHeight: 44)
                        .background(Color(.secondarySystemGroupedBackground), in: Circle())
                }
                .disabled(!results.hasNext)
                .accessibilityLabel("Next route")
            }
        }
    }

    private func routeStopCard(_ stop: PlannerMapRoute.Stop, park: ForecastPark) -> some View {
        let isSelected = stop.slot == highlightedRouteSlot
        return Button { selectRouteStop(stop, park: park) } label: {
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 5) {
                    Text("Stop \(stop.slot + 1) · \(park.clock(stop.time))")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.secondary)
                    Spacer(minLength: 2)
                    if stop.required {
                        Image(systemName: "star.fill")
                            .font(.caption2)
                            .accessibilityLabel("Must-do")
                    }
                }
                Text(stop.label)
                    .font(.subheadline.weight(.semibold))
                    .lineLimit(2, reservesSpace: true)
                    .multilineTextAlignment(.leading)
                if let reading = stop.reading {
                    Label(reading.label, systemImage: "clock")
                        .font(.caption.weight(.medium))
                        .monospacedDigit()
                        .foregroundStyle(.secondary)
                }
                if let risk = stop.wait?.operatingProbability, risk < 0.9 {
                    Text("\(risk.formatted(.percent.precision(.fractionLength(0)))) operating")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            .frame(width: stopCardWidth, alignment: .leading)
            .padding(9)
            .background(Color(.secondarySystemGroupedBackground), in: .rect(cornerRadius: 12))
            .overlay {
                if isSelected {
                    RoundedRectangle(cornerRadius: 12).strokeBorder(routeBlue, lineWidth: 1.5)
                }
            }
        }
        .buttonStyle(.plain)
        .accessibilityHint("Highlights and centers this stop on the map")
        .accessibilityAddTraits(isSelected ? .isSelected : [])
        .accessibilityIdentifier("route-card-\(stop.slot)")
    }

    private func openRouteEditor(for park: ForecastPark, section: ForecastRouteEditor.SectionTab,
                                 ride: ForecastRide? = nil) {
        let settings = savedSettings(for: park)
        let activeStart = routePark == park.entityID ? routeStart : nil
        let timelineParkID = forecastRide?.park.id ?? focus?.id
        let mapTime = park.id == timelineParkID && isForecast ? selectedTime : nil
        let selection = RouteEditorSelection(park: park, section: section, ride: ride,
                                             suggestedStart: settings.startTime == nil ? activeStart ?? mapTime : mapTime,
                                             activeStart: activeStart, initialSettings: settings)
        if mapExpanded { expandedRouteEditor = selection }
        else { previewRouteEditor = selection }
    }

    private func openRouteFromLivePlanner() {
        guard opensRouteAfterLivePlanner else { return }
        opensRouteAfterLivePlanner = false
        guard let focus else { return }
        jumpToLive()
        openRouteEditor(for: focus, section: .visit)
    }

    private func routeEditor(_ selection: RouteEditorSelection) -> some View {
        let park = selection.park
        let session = planner(for: park)
        let data = store.data[park.id]
        let request = forecastRequest(for: park, start: Int(now.timeIntervalSince1970), settings: .init())
        let attractions = ForecastRouteRequest.attractions(rides: data?.rides ?? [], forecast: request?.forecast,
                                                           catalog: session?.catalog, guest: session?.state,
                                                           includeUnforecasted: true)
        let location = session.flatMap { $0.catalog.location(for: $0.state.location) }
        let defaultOrigin = location.flatMap { saved in
            saved.key != "entrance" && session?.catalog.coordinate(for: saved.nodeId) != nil ? saved.name : nil
        } ?? "Park entrance"
        let status = store.requests[park.id] != nil ? "Loading this park’s forecasts…"
            : dataStatus(park) ?? "No forecast time is available for routing today."
        let focusedRide = selection.ride.flatMap { selected in
            attractions.first { $0.matches(selected.id) }?.id ?? attractions.first {
                FuzzyMatch.fold($0.name) == FuzzyMatch.fold(selected.name)
            }?.id
        }
        let settings = Binding(get: { savedSettings(for: park) }, set: { updated in
            let current = savedSettings(for: park)
            guard updated != current else { return }
            var saved = routeSettings
            saved[park.id] = updated
            guard let data = try? JSONEncoder().encode(saved) else { return }
            routeSettingsData = data
            if routePark == park.entityID, updated.startTime != current.startTime {
                let now = Int(Date().timeIntervalSince1970)
                routeStart = max(updated.startTime ?? selection.suggestedStart ?? request?.suggestedStart ?? now, now)
            }
        })
        return ForecastRouteEditor(park: park, request: request, forecastStatus: status, attractions: attractions,
                                   waits: data?.snapshot(at: nil, now: nowTick)?.readings ?? [:],
                                   defaultOrigin: defaultOrigin, suggestedStart: selection.suggestedStart,
                                   routeActive: selection.activeStart != nil, settings: settings,
                                   section: selection.section, focusedRide: focusedRide) { start in
            showRoute(for: park, start: start)
        }
        .id(selection.id)
        .presentationDragIndicator(.visible)
    }

    private func parkPin(_ group: ParkPins) -> some View {
        let average = group.snapshot?.averageMinutes
        return VStack(spacing: 3) {
            Text(group.park.name).font(.caption.weight(.semibold)).lineLimit(2)
            if let average {
                Label("\(average) min avg", systemImage: "clock")
                    .font(.caption2.weight(.medium).monospacedDigit())
                    .foregroundStyle(WaitPalette.color(average))
            } else if store.requests[group.park.id] != nil {
                ProgressView().controlSize(.small)
            } else if group.snapshot != nil {
                Text("No standby waits").font(.caption2).foregroundStyle(.secondary)
            }
        }
        .multilineTextAlignment(.center)
        .foregroundStyle(.primary)
        .padding(.horizontal, 9)
        .padding(.vertical, 6)
        .background(.regularMaterial, in: .rect(cornerRadius: 12))
        .overlay {
            RoundedRectangle(cornerRadius: 12)
                .strokeBorder(group.snapshot?.source.isForecast == true ? Color.indigo : Color.accentColor.opacity(0.65))
        }
    }

    @ViewBuilder
    private func control(_ title: String, icon: String) -> some View {
        let label = Label(title, systemImage: icon)
            .labelStyle(.iconOnly)
            .font(.system(size: 17, weight: .semibold))
            .foregroundStyle(.primary)
            .frame(width: 44, height: 44)
            .contentShape(Circle())
            .accessibilityLabel(title)

        if #available(iOS 26.0, *), !reduceTransparency {
            label.glassEffect(.regular.interactive(), in: Circle())
        } else {
            label.background(.regularMaterial, in: Circle())
        }
    }

    private func locationMenu(_ park: ForecastPark) -> some View {
        Menu {
            Button("Recenter park", systemImage: "scope") { jump(to: park) }
            if location.denied {
                Button("Location settings", systemImage: "gear") {
                    if let settings = URL(string: UIApplication.openSettingsURLString) { UIApplication.shared.open(settings) }
                }
            } else {
                Button("Center on me", systemImage: "location.fill") {
                    if let fix = location.fix {
                        centerMap(on: fix)
                    } else {
                        centerWhenLocated = true
                        location.request()
                    }
                }
            }
        } label: {
            control("Map location options", icon: location.authorized ? "location.fill" : "scope")
        }
    }

    private func waitsPanel(_ park: ForecastPark) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            timelineCard(park, compact: false)
            ViewThatFits(in: .horizontal) {
                HStack(alignment: .center) {
                    WaitScale()
                    Spacer(minLength: 8)
                    attractionsButton
                }
                VStack(alignment: .leading, spacing: 8) {
                    WaitScale()
                    attractionsButton
                }
            }
            if let status = dataStatus(park) {
                Label(status, systemImage: "info.circle")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            }
        }
    }

    private var attractionsButton: some View {
        Button("Attractions", systemImage: "list.bullet") { showsRides = true }
            .buttonStyle(.bordered)
            .disabled(focusedData?.rides.isEmpty != false)
    }

    private func timelineCard(_ park: ForecastPark, compact: Bool, inspecting: Bool = false) -> some View {
        let tint: Color = isForecast ? .indigo : .accentColor
        let operatingHours = timelineData?.day?.operatingHours ?? []
        return VStack(alignment: .leading, spacing: 2) {
            HStack(alignment: .center, spacing: 10) {
                let time = park.clock(highlightedTime)
                Text(time)
                    .font(.system(compact ? .title3 : .title2, design: .rounded).weight(.semibold).monospacedDigit())
                    .accessibilityLabel("Park time, \(time)")
                Spacer(minLength: 0)
                if !inspecting {
                    Text(timelineLabel)
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(compact ? Color.primary : tint)
                        .multilineTextAlignment(.trailing)
                }
                if selectedTime != nil {
                    Button { jumpToLive() } label: {
                        if compact || inspecting { Image(systemName: "dot.radiowaves.left.and.right") }
                        else { Label("Now", systemImage: "dot.radiowaves.left.and.right") }
                    }
                    .font(.caption.weight(.semibold))
                    .buttonStyle(.bordered)
                    .accessibilityLabel("Jump to live waits")
                }
            }
            if ticks.count > 1 {
                HStack(spacing: 8) {
                    Button {
                        if playing { playing = false }
                        else {
                            if index >= ticks.count - 1 { selectedTime = ticks.first }
                            playing = true
                        }
                    } label: {
                        Image(systemName: playing ? "pause.fill" : "play.fill")
                            .font(.subheadline.weight(.semibold))
                            .foregroundStyle(tint)
                            .frame(width: 32, height: 32)
                            .background(tint.opacity(0.12), in: Circle())
                            .frame(minWidth: 44, minHeight: 44)
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel(playing ? "Pause timeline" : "Play timeline")
                    TimelineScrubber(index: index, lastIndex: ticks.count - 1, liveIndex: liveIndex, compact: compact,
                                     playing: playing, spokenValue: "\(park.clock(highlightedTime)), \(timelineLabel)") { index in
                        playing = false
                        select(index)
                    }
                    .frame(height: 44)
                    .background { timelineTrack }
                }
                if let opening = operatingHours.first?.lowerBound, let closing = operatingHours.last?.upperBound {
                    let openingTime = park.clock(opening)
                    let closingTime = park.clock(closing)
                    HStack {
                        Text(openingTime).accessibilityLabel("Opens at \(openingTime)")
                        Spacer()
                        Text(closingTime).accessibilityLabel("Closes at \(closingTime)")
                    }
                    .padding(.leading, 52)
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(compact ? .primary : .secondary)
                }
            }
        }
        .padding(.horizontal, compact ? 12 : 14)
        .padding(.vertical, compact ? 8 : 10)
        .background {
            let shape = RoundedRectangle(cornerRadius: 18)
            if compact && !reduceTransparency {
                shape.fill(.thinMaterial).opacity(0.84)
            } else {
                shape.fill(.regularMaterial)
            }
        }
        .overlay {
            RoundedRectangle(cornerRadius: 18).strokeBorder(tint.opacity(0.26)).allowsHitTesting(false)
        }
    }

    private var timelineTrack: some View {
        GeometryReader { geometry in
            let width = max(geometry.size.width - 12, 0)
            let split = CGFloat(liveIndex) / CGFloat(max(ticks.count - 1, 1))
            let futureColor = Color.indigo.opacity(timelineData?.forecast == nil ? 0.20 : 0.58)
            HStack(spacing: 0) {
                Color.accentColor.opacity(0.63).frame(width: width * split)
                futureColor.frame(width: width * (1 - split))
            }
            .frame(height: 5)
            .clipShape(Capsule())
            .position(x: geometry.size.width / 2, y: geometry.size.height / 2)
        }
        .accessibilityHidden(true)
        .allowsHitTesting(false)
    }

    private var timelineLabel: String {
        if let source = timelineData?.snapshot(at: selectedTime, now: nowTick)?.source { return source.rawValue }
        if selectedTime == nil { return "Live waits" }
        return isForecast ? "No forecast" : "No observation"
    }

    private func dataStatus(_ park: ForecastPark) -> String? {
        let data = store.data[park.id]
        if store.requests[park.id] != nil && data?.forecast == nil && !refreshing { return "Loading waits and forecast…" }
        if data?.dayFailed == true { return "Today’s recorded waits and forecast couldn’t load." }
        if data?.forecastFailed == true { return "The forecast couldn’t load. Pull down to refresh." }
        if data?.liveFailed == true, selectedTime == nil { return "The live feed couldn’t refresh." }
        if data?.day?.state == "closed" { return "The park has no scheduled hours today." }
        if data?.day?.modelAvailable == false { return "A forecast is unavailable for this park." }
        if data?.day?.state == "waiting" { return "The forecast will appear after the first recorded waits." }
        return nil
    }

    private func attractions(_ park: ForecastPark) -> some View {
        NavigationStack {
            List {
                let rides = (focusedData?.rides ?? []).filter { query.isEmpty || $0.name.localizedCaseInsensitiveContains(query) }
                ForEach(rides) { ride in
                    NavigationLink {
                        detail(RideSelection(park: park, ride: ride))
                    } label: {
                        LabeledContent {
                            if let snapshot = focusedSnapshot, let reading = snapshot.readings[ride.id] {
                                WaitBadge(reading: reading, source: snapshot.source, compact: false)
                            } else {
                                Text("No wait reported").foregroundStyle(.secondary)
                            }
                        } label: {
                            Text(ride.name)
                        }
                    }
                }
            }
            .searchable(text: $query, prompt: "Find an attraction")
            .navigationTitle(park.name)
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { ToolbarItem(placement: .confirmationAction) { Button("Done") { showsRides = false } } }
        }
    }

    private func detail(_ selection: RideSelection) -> some View {
        ScrollView {
            forecastChart(selection)
                .padding(16)
                .frame(maxWidth: 740)
                .frame(maxWidth: .infinity)
        }
        .background(Color(.systemGroupedBackground).ignoresSafeArea())
        .navigationBarTitleDisplayMode(.inline)
    }

    private func forecastChart(_ selection: RideSelection, height: CGFloat = 235, dismiss: (() -> Void)? = nil) -> some View {
        ForecastRideDetail(ride: selection.ride, park: selection.park, data: store.data[selection.park.id],
                           selectedTime: selectedTime, now: nowTick, selectTime: inspectTime, chartHeight: height,
                           dismiss: dismiss, editPriority: dismiss == nil ? nil : {
            openRouteEditor(for: selection.park, section: .rides, ride: selection.ride)
        })
    }

    private func showRideForecast(_ ride: ForecastRide, park: ForecastPark) {
        playing = false
        forecastRide = RideSelection(park: park, ride: ride)
    }

    private func dismissForecastAfterMapTap(_ inspection: RideSelection) {
        Task { @MainActor in
            // A ride badge can handle the same tap as the map. Keep its replacement chart.
            await Task.yield()
            if forecastRide?.presentationID == inspection.presentationID { forecastRide = nil }
        }
    }

    private func initialize() async {
        await store.loadParks()
        if lastCamera == nil, let focus { jump(to: focus, animated: false) }
    }

    private func refresh() async {
        guard !refreshing else { return }
        refreshing = true
        defer { refreshing = false }
        async let minimum: Void? = try? Task.sleep(for: .milliseconds(400))
        await store.load(visibleParks.map(\.id), force: true)
        _ = await minimum
        now = Date()
        if showingRoute {
            routeStart = max(routeStart, Int(now.timeIntervalSince1970))
            routePaused = false
        }
    }

    private func jumpToLive() {
        playing = false
        now = Date()
        selectedTime = nil
    }

    private func select(_ index: Int) {
        guard ticks.indices.contains(index) else { return }
        selectedTime = index == liveIndex && forecastRide == nil ? nil : ticks[index]
    }

    private func inspectTime(_ time: Int) {
        guard let nearest = ticks.min(by: { abs($0 - time) < abs($1 - time) }) else { return }
        playing = false
        selectedTime = nearest
    }

    private func play() async {
        guard playing else { return }
        let first = index
        let started = ContinuousClock.now
        while !Task.isCancelled && playing && !ticks.isEmpty {
            let elapsed = started.duration(to: .now).components
            let seconds = Double(elapsed.seconds) + Double(elapsed.attoseconds) / 1e18
            let next = min(first + Int(seconds / 0.35), ticks.count - 1)
            select(next)
            if next >= ticks.count - 1 { playing = false; return }
            do { try await Task.sleep(for: .milliseconds(100)) } catch { return }
        }
    }

    private func jump(to park: ForecastPark, animated: Bool = true) {
        if forecastRide?.park.id != park.id { forecastRide = nil }
        if focusedParkID != park.id { playing = false }
        if routePark != park.entityID { hideRoute() }
        focusedParkID = park.id
        viewport = nil
        showsParkSummaries = false
        moveMap(to: defaultCamera(park), animated: animated)
    }

    private func cameraChanged(_ context: MapCameraUpdateContext, positionedByUser: Bool) {
        lastCamera = context.camera
        guard cameraFlight == nil else { return }
        viewport = context.region
        showsParkSummaries = context.camera.distance > 22_000
        guard positionedByUser, !showsParkSummaries, !showingRoute else { return }
        focusPark(near: context.camera.centerCoordinate)
    }

    private func focusPark(near center: CLLocationCoordinate2D) {
        let origin = MKMapPoint(center)
        if let nearest = store.parks.min(by: { MKMapPoint(coordinate($0)).distance(to: origin) < MKMapPoint(coordinate($1)).distance(to: origin) }),
           MKMapPoint(coordinate(nearest)).distance(to: origin) < 2_500, nearest.id != focusedParkID {
            focusedParkID = nearest.id
            playing = false
        }
    }

    private func restorePreviewCamera() {
        guard let park = focus else { return }
        cameraFlight = nil
        previewCamera = .camera(lastCamera ?? defaultCamera(park))
    }

    private func fitPreviewRouteAfterClosing() {
        if !expandedCamera.positionedByUser { fitRouteUnlessPanned() }
    }

    private func centerMap(on fix: CLLocation) {
        let camera = MapCamera(centerCoordinate: fix.coordinate, distance: 1_250,
                               heading: lastCamera?.heading ?? 0, pitch: lastCamera?.pitch ?? 0)
        if !showingRoute { focusPark(near: fix.coordinate) }
        moveMap(to: camera)
    }

    private func moveMap(to camera: MapCamera, animated: Bool = true) {
        if animated, !reduceMotion, let lastCamera,
           abs(lastCamera.centerCoordinate.longitude - camera.centerCoordinate.longitude) <= 180 {
            cameraFlight = CameraFlight(start: lastCamera, destination: camera, expanded: mapExpanded)
        } else {
            setMapPosition(.camera(camera), animated: animated && lastCamera != nil)
        }
    }

    private func animateCamera(_ flight: CameraFlight) async {
        // Annotation updates can interrupt a MapKit keyframe animation. Drive
        // the camera positions from the timeline so the map can redraw in flight.
        let timeline = flight.timeline()
        let start = ContinuousClock.now
        while !Task.isCancelled, cameraFlight == flight, mapExpanded == flight.expanded {
            let elapsed = start.duration(to: .now).components
            let time = Double(elapsed.seconds) + Double(elapsed.attoseconds) / 1e18
            if time >= timeline.duration {
                cameraFlight = nil
                updateMapPosition(.camera(flight.destination))
                return
            }
            updateMapPosition(.camera(timeline.value(time: time)))
            do { try await Task.sleep(for: .milliseconds(16)) } catch { return }
        }
    }

    private func setMapPosition(_ position: MapCameraPosition, animated: Bool) {
        cameraFlight = nil
        withAnimation(animated && !reduceMotion ? .easeInOut(duration: 0.7) : nil) {
            updateMapPosition(position)
        }
    }

    private func updateMapPosition(_ position: MapCameraPosition) {
        if mapExpanded { expandedCamera = position }
        else { previewCamera = position }
    }

    private func defaultCamera(_ park: ForecastPark) -> MapCamera {
        MapCamera(centerCoordinate: coordinate(park), distance: 1_650, heading: 0, pitch: aerial ? 26 : 0)
    }

    private func coordinate(_ park: ForecastPark) -> CLLocationCoordinate2D {
        CLLocationCoordinate2D(latitude: park.latitude, longitude: park.longitude)
    }

    private func contains(_ park: ForecastPark, in region: MKCoordinateRegion) -> Bool {
        let rawLongitude = abs(park.longitude - region.center.longitude)
        let longitude = min(rawLongitude, 360 - rawLongitude)
        return abs(park.latitude - region.center.latitude) <= region.span.latitudeDelta / 2 + 0.025
            && longitude <= region.span.longitudeDelta / 2 + 0.025
    }

    private func operatingHoursLabel(_ park: ForecastPark) -> some View {
        let hours = operatingHoursText(park)
        return Label(hours, systemImage: "clock")
            .foregroundStyle(.secondary)
            .lineLimit(1, reservesSpace: true)
            .minimumScaleFactor(0.75)
            .accessibilityLabel("Park hours, \(hours)")
    }

    private func operatingHoursText(_ park: ForecastPark) -> String {
        let data = store.data[park.id]
        guard let day = data?.day else {
            return data?.dayFailed == true ? "Hours unavailable" : "Loading today’s hours…"
        }
        let hours = day.operatingHours
        guard !hours.isEmpty else { return "Closed today" }
        return hours.map { "\(park.clock($0.lowerBound))–\(park.clock($0.upperBound))" }.joined(separator: " · ")
    }
}

private struct MapPlanningButtonStyle: ButtonStyle {
    let tint: Color
    let overMap: Bool
    @Environment(\.colorScheme) private var colorScheme
    @Environment(\.accessibilityReduceTransparency) private var reduceTransparency

    func makeBody(configuration: Configuration) -> some View {
        let label = configuration.label
            .font(.subheadline.weight(.semibold))
            .foregroundStyle(.primary)
            .fixedSize()
            .padding(.horizontal, 12)
            .frame(maxWidth: .infinity, minHeight: 48)
            .contentShape(Capsule())

        if #available(iOS 26.0, *), overMap, !reduceTransparency {
            label
                .background((colorScheme == .dark ? Color.black : Color.white).opacity(0.31), in: Capsule())
                .glassEffect(.clear.tint(tint.opacity(0.30)).interactive(), in: Capsule())
        } else {
            label
                .background {
                    Capsule().fill(tint.opacity(0.22))
                        .background {
                            if overMap && !reduceTransparency {
                                Capsule().fill(.thinMaterial)
                            } else {
                                Capsule().fill(Color(.secondarySystemGroupedBackground))
                            }
                        }
                }
                .overlay { Capsule().strokeBorder(tint.opacity(0.36)).allowsHitTesting(false) }
                .opacity(configuration.isPressed ? 0.72 : 1)
        }
    }
}

private struct RouteDirectionLights: View {
    private let trace: RouteDistanceTrace
    private let markers: [CLLocationCoordinate2D]
    private let proxy: MapProxy
    @State private var startedAt = Date()

    init(route: PlannerMapRoute, proxy: MapProxy) {
        trace = RouteDistanceTrace(paths: route.legs.map(\.coordinates))
        markers = [route.origin] + route.pins.map(\.coordinate)
        self.proxy = proxy
    }

    private static let pulseGradient = Gradient(stops: [
        .init(color: .white.opacity(0), location: 0),
        .init(color: .white.opacity(0.08), location: 0.14),
        .init(color: .white.opacity(0.36), location: 0.3),
        .init(color: .white.opacity(0.58), location: 0.5),
        .init(color: .white.opacity(0.36), location: 0.7),
        .init(color: .white.opacity(0.08), location: 0.86),
        .init(color: .white.opacity(0), location: 1)
    ])

    var body: some View {
        if trace.length > 0 {
            TimelineView(.animation(minimumInterval: 1.0 / 30)) { timeline in
                Canvas { context, _ in
                    let count = min(7, max(2, Int((trace.length / 150).rounded())))
                    let spacing = trace.length / Double(count)
                    let elapsed = max(0, timeline.date.timeIntervalSince(startedAt))
                    let phase = (elapsed / 7).truncatingRemainder(dividingBy: 1)
                    let halfLength = spacing * 0.14
                    for marker in markers {
                        if let point = proxy.convert(marker, to: .local) {
                            let badge = CGRect(x: point.x - 22, y: point.y - 20, width: 44, height: 40)
                            context.clip(to: Path(roundedRect: badge, cornerRadius: 10), options: .inverse)
                        }
                    }

                    for light in -1..<count {
                        let center = (Double(light) + phase) * spacing
                        context.drawLayer { layer in
                            // Overlapping round joins should retain the gradient's
                            // opacity instead of adding bright spots at vertices.
                            layer.blendMode = .copy
                            drawPulse(from: center - halfLength, to: center + halfLength, in: layer)
                        }
                    }
                }
            }
        }
    }

    private func drawPulse(from lower: Double, to upper: Double, in context: GraphicsContext) {
        for segment in trace.segments where segment.endDistance > lower && segment.startDistance < upper {
            guard let start = proxy.convert(segment.start, to: .local),
                  let end = proxy.convert(segment.end, to: .local), start != end else { continue }
            let length = segment.endDistance - segment.startDistance
            func point(at distance: Double) -> CGPoint {
                let progress = (distance - segment.startDistance) / length
                return CGPoint(x: start.x + (end.x - start.x) * progress,
                               y: start.y + (end.y - start.y) * progress)
            }

            // Only draw the portion beneath the pulse. Adjacent portions share
            // the same gradient phase even when the route changes direction.
            let path = Path { path in
                path.move(to: point(at: max(lower, segment.startDistance)))
                path.addLine(to: point(at: min(upper, segment.endDistance)))
            }
            context.stroke(path, with: .linearGradient(Self.pulseGradient, startPoint: point(at: lower),
                                                       endPoint: point(at: upper)), style: ForecastsView.routeStroke)
        }
    }
}

@MainActor
@Observable
private final class ForecastMapLocation: NSObject, @preconcurrency CLLocationManagerDelegate {
    private let manager = CLLocationManager()
    private var authorization: CLAuthorizationStatus = .notDetermined
    private var updatesEnabled = false
    private var updating = false
    private(set) var fix: CLLocation?
    private(set) var heading: CLLocationDirection?
    var mapHeading: CLLocationDirection = 0

    override init() {
        super.init()
        authorization = manager.authorizationStatus
        manager.desiredAccuracy = kCLLocationAccuracyBest
        manager.distanceFilter = 3
        manager.delegate = self
    }

    var authorized: Bool { authorization == .authorizedWhenInUse || authorization == .authorizedAlways }
    var denied: Bool { authorization == .denied || authorization == .restricted }

    func request() { if authorization == .notDetermined { manager.requestWhenInUseAuthorization() } }

    func setUpdatesEnabled(_ enabled: Bool) {
        updatesEnabled = enabled
        updateTracking()
    }

    func locationManagerDidChangeAuthorization(_ manager: CLLocationManager) {
        authorization = manager.authorizationStatus
        if !authorized { fix = nil }
        updateTracking()
    }

    func locationManager(_ manager: CLLocationManager, didUpdateLocations locations: [CLLocation]) {
        guard updating, let last = locations.last, last.horizontalAccuracy >= 0 else { return }
        fix = last
    }

    func locationManager(_ manager: CLLocationManager, didFailWithError error: Error) {
        if (error as? CLError)?.code == .denied { locationManagerDidChangeAuthorization(manager) }
    }

    func locationManager(_ manager: CLLocationManager, didUpdateHeading reading: CLHeading) {
        guard updating else { return }
        heading = reading.headingAccuracy >= 0 ? (reading.trueHeading >= 0 ? reading.trueHeading : reading.magneticHeading) : nil
    }

    private func updateTracking() {
        let shouldUpdate = updatesEnabled && authorized
        guard updating != shouldUpdate else { return }
        updating = shouldUpdate
        if shouldUpdate {
            manager.startUpdatingLocation()
            if CLLocationManager.headingAvailable() { manager.startUpdatingHeading() }
        } else {
            manager.stopUpdatingLocation()
            manager.stopUpdatingHeading()
            heading = nil
        }
    }
}

private struct ForecastLocationMarker: View {
    let location: ForecastMapLocation

    var body: some View {
        ZStack {
            if let heading = location.heading {
                Image(systemName: "arrowtriangle.up.fill")
                    .font(.system(size: 13))
                    .foregroundStyle(Color(uiColor: .systemBlue))
                    .offset(y: -15)
                    .frame(width: 38, height: 38)
                    .rotationEffect(.degrees(heading - location.mapHeading))
            }
            Circle()
                .fill(Color(uiColor: .systemBlue))
                .overlay { Circle().strokeBorder(.white, lineWidth: 2.5) }
                .frame(width: 18, height: 18)
        }
        .frame(width: 38, height: 38)
        .shadow(color: .black.opacity(0.22), radius: 2, y: 1)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Your location")
        .accessibilityIdentifier("current-location-marker")
    }
}

private struct ForecastMapTapObserver: UIViewRepresentable {
    let onTap: (() -> Void)?

    func makeUIView(context: Context) -> ObserverView { ObserverView() }

    func updateUIView(_ view: ObserverView, context: Context) {
        view.onTap = onTap
    }

    final class ObserverView: UIView, UIGestureRecognizerDelegate {
        var onTap: (() -> Void)?
        private var dismissOnTap: (() -> Void)?
        private weak var observedWindow: UIWindow?
        private lazy var singleTap = UITapGestureRecognizer(target: self, action: #selector(didTap))
        private let doubleTap = UITapGestureRecognizer()

        init() {
            super.init(frame: .zero)
            isUserInteractionEnabled = false
            doubleTap.numberOfTapsRequired = 2
            singleTap.require(toFail: doubleTap)
            for recognizer in [singleTap, doubleTap] {
                recognizer.delegate = self
                recognizer.cancelsTouchesInView = false
                recognizer.delaysTouchesEnded = false
            }
        }

        required init?(coder: NSCoder) { fatalError("init(coder:) has not been implemented") }

        override func didMoveToWindow() {
            super.didMoveToWindow()
            guard observedWindow !== window else { return }
            // Observe taps without putting a hit-testing layer over MapKit.
            for recognizer in [singleTap, doubleTap] {
                observedWindow?.removeGestureRecognizer(recognizer)
                window?.addGestureRecognizer(recognizer)
            }
            observedWindow = window
            dismissOnTap = nil
        }

        func gestureRecognizer(_ gestureRecognizer: UIGestureRecognizer, shouldReceive touch: UITouch) -> Bool {
            guard let onTap, bounds.contains(touch.location(in: self)) else { return false }
            var touchedView = touch.view
            while let view = touchedView, !(view is MKMapView) { touchedView = view.superview }
            guard touchedView != nil else { return false }
            // Remember which chart was visible before a map annotation handles this tap.
            if gestureRecognizer === singleTap { dismissOnTap = onTap }
            return true
        }

        func gestureRecognizer(_ gestureRecognizer: UIGestureRecognizer,
                               shouldRecognizeSimultaneouslyWith otherGestureRecognizer: UIGestureRecognizer) -> Bool {
            true
        }

        @objc private func didTap() {
            let dismiss = dismissOnTap
            dismissOnTap = nil
            dismiss?()
        }
    }
}

private struct TimelineScrubber: UIViewRepresentable {
    let index: Int
    let lastIndex: Int
    let liveIndex: Int
    let compact: Bool
    let playing: Bool
    let spokenValue: String
    let onChange: (Int) -> Void

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeUIView(context: Context) -> FiveMinuteSlider {
        let slider = FiveMinuteSlider()
        slider.accessibilityLabel = "Operating day timeline"
        slider.accessibilityIdentifier = compact ? "expanded-timeline" : "operating-timeline"
        slider.minimumTrackTintColor = .clear
        slider.maximumTrackTintColor = .clear
        slider.addTarget(context.coordinator, action: #selector(Coordinator.scrub(_:)), for: .valueChanged)
        slider.setContentHuggingPriority(.defaultLow, for: .horizontal)
        slider.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        return slider
    }

    func updateUIView(_ slider: FiveMinuteSlider, context: Context) {
        context.coordinator.onChange = onChange
        let maximum = Float(max(1, lastIndex))
        if slider.maximumValue != maximum { slider.maximumValue = maximum }
        if !slider.isTracking && slider.value != Float(index) { slider.setValue(Float(index), animated: playing) }
        slider.accessibilityValue = spokenValue
        let copper = UIColor(named: "AccentColor") ?? .systemOrange
        let tint: UIColor = index > liveIndex ? .systemIndigo : copper
        if slider.thumbTintColor != tint { slider.thumbTintColor = tint }
    }

    @MainActor
    final class Coordinator: NSObject {
        var onChange: ((Int) -> Void)?

        @objc func scrub(_ slider: UISlider) { onChange?(Int(slider.value.rounded())) }
    }

    final class FiveMinuteSlider: UISlider {
        override func accessibilityIncrement() { step(by: 1) }
        override func accessibilityDecrement() { step(by: -1) }

        private func step(by offset: Float) {
            value = min(max(value.rounded() + offset, minimumValue), maximumValue)
            sendActions(for: .valueChanged)
        }
    }
}
