import CoreLocation
import MapKit
import SwiftUI
import UIKit

private let mapToolbarSpacing: CGFloat = 8

private struct MapAttributionPadding {
    let horizontal: CGFloat
    let vertical: CGFloat

    init(crop: UIEdgeInsets = .zero, bottomInset: CGFloat, size: CGSize) {
        // Keep a usable MapKit viewport even when the preview is partially scrolled away.
        let minimumViewport: CGFloat = 44
        horizontal = min(max(crop.left, crop.right, bottomInset > 0 ? 6 : 0),
                         max(0, (size.width - minimumViewport) / 2))
        vertical = min(max(crop.bottom, bottomInset - 14),
                       max(0, (size.height - minimumViewport) / 2))
    }

    func footer(in screen: CGRect) -> CGRect {
        let height: CGFloat = 36
        return CGRect(x: screen.minX, y: screen.maxY - vertical - height,
                      width: screen.width, height: height).intersection(screen)
    }
}

struct ForecastsView: View {
    let planner: AppSession?
    @Binding var appearance: AppAppearance
    @Environment(\.scenePhase) private var scenePhase
    @Environment(\.colorScheme) private var colorScheme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.accessibilityReduceTransparency) private var reduceTransparency
    @Environment(\.layoutDirection) private var layoutDirection
    @Environment(\.dynamicTypeSize) private var typeSize
    @ScaledMetric(relativeTo: .title) private var parkTitleLineHeight = 36.0
    @ScaledMetric(relativeTo: .subheadline) private var hoursLineHeight = 20.0
    @ScaledMetric(relativeTo: .subheadline) private var stopCardWidth = 140.0
    private let routeBlue = Color(red: 0.16, green: 0.60, blue: 1)
    private let previewMapHeight: CGFloat = 330
    private let timelineTrackInset = 6.0
    private let mapAttributionClearance = 36.0
    private let mapDockSpacing = 8.0

    private struct RideSelection: Identifiable {
        let park: ForecastPark
        let ride: ForecastRide
        let presentationID = UUID()
        var id: String { "\(park.id)/\(ride.id)" }
    }

    private struct MapForecastPopup<Content: View>: View {
        let inspection: RideSelection?
        let animation: Animation?
        @ViewBuilder let content: (RideSelection) -> Content
        @State private var presented: RideSelection?
        @State private var closing = false

        var body: some View {
            ZStack {
                if let presented {
                    content(presented)
                        .opacity(closing ? 0 : 1)
                        .scaleEffect(closing ? ForecastsView.forecastPopupScale : 1, anchor: .bottom)
                        .allowsHitTesting(!closing)
                        .accessibilityHidden(closing)
                }
            }
            .onChange(of: inspection?.presentationID, initial: true) {
                if let inspection {
                    withAnimation(animation) {
                        presented = inspection
                        closing = false
                    }
                } else if let presented {
                    // Keep the chart mounted until its fade finishes.
                    withAnimation(animation, completionCriteria: .removed) {
                        closing = true
                    } completion: {
                        if closing, self.presented?.presentationID == presented.presentationID {
                            self.presented = nil
                        }
                    }
                }
            }
        }
    }

    private struct ForecastPopupLayout: Layout {
        func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
            let content = subviews[0].sizeThatFits(ProposedViewSize(width: proposal.width, height: nil))
            return CGSize(width: proposal.width ?? content.width,
                          height: max(proposal.height ?? 0, content.height))
        }

        func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
            subviews[0].place(at: CGPoint(x: bounds.midX, y: bounds.maxY), anchor: .bottom,
                              proposal: ProposedViewSize(width: bounds.width, height: nil))
        }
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

    private struct MapBadge: Identifiable {
        enum Content {
            case park(ParkPins)
            case cluster([ForecastPark])
            case ride(ForecastPark, ForecastRide, ForecastReading, WaitSource)
            case stop(PlannerMapRoute.Stop)
        }

        let id: String
        let title: String
        let coordinate: CLLocationCoordinate2D
        let content: Content

        var isParkLabel: Bool {
            switch content {
            case .park, .cluster: true
            case .ride, .stop: false
            }
        }

        func anchor(for offset: CGSize, visualSize: CGSize) -> UnitPoint {
            // MapKit anchors the whole button, including its invisible touch padding.
            let size: CGSize
            switch content {
            case .park, .cluster: size = visualSize
            case .ride: size = CGSize(width: visualSize.width, height: max(44, visualSize.height))
            case .stop: size = CGSize(width: max(44, visualSize.width), height: max(44, visualSize.height))
            }
            return UnitPoint(x: 0.5 - offset.width / size.width, y: 0.5 - offset.height / size.height)
        }
    }

    private enum RouteStopSelection: Equatable {
        case ride(String)
        case exit

        init(_ stop: PlannerMapRoute.Stop) {
            self = stop.rideID.map(Self.ride) ?? .exit
        }
    }

    private struct WaitTimeSelection {
        let timestamp: Int
        var preferForecast = false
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
    @AppStorage("omniqueue.forecast.showExtraAttractions") private var showExtraAttractions = false
    @State private var store = ForecastMapStore()
    @State private var location = ForecastMapLocation()
    @State private var centerWhenLocated = false
    @State private var mapCamera: MapCameraPosition?
    @State private var previewMapFrame: CGRect = .zero
    @State private var scrollFrame: CGRect = .zero
    @State private var mapSurfaceFrame: CGRect = .zero
    private var mapSurfaceSize: CGSize { mapSurfaceFrame.size }
    private var visibleMapFrame: CGRect {
        mapExpanded ? mapSurfaceFrame : previewMapFrame.intersection(mapSurfaceFrame)
    }
    @State private var expandedDockHeight: CGFloat = 0
    @State private var compactTimelineHeight: CGFloat = 0
    @State private var forecastPopupHeight: CGFloat = 0
    private var expandedMapControlsHeight: CGFloat {
        expandedDockHeight + (forecastRide == nil ? 0 : forecastPopupHeight + mapDockSpacing)
    }
    @State private var badgeSizes: [String: CGSize] = [:]
    @State private var lastCamera: MapCamera?
    @State private var cameraFlight: CameraFlight?
    @State private var viewport: MKCoordinateRegion?
    private let parkSummaryDistance: CLLocationDistance = 22_000
    private let initialParkBadgeSize = CGSize(width: 140, height: 46)
    private var showsParkSummaries: Bool {
        (lastCamera?.distance ?? mapCamera?.camera?.distance ?? 0) > parkSummaryDistance
    }
    @State private var revealedParks: (ids: Set<String>, maximumDistance: CLLocationDistance)?
    @State private var mapExpanded = false
    @State private var showsMapPlanningMenu = false
    @State private var aerial = true
    @State private var refreshing = false
    @State private var now = Date()
    @State private var waitTimeSelection: WaitTimeSelection?
    @State private var forecastRide: RideSelection?
    @State private var attractionsPark: ForecastPark?
    @State private var showsLightningLaneGuide = false
    @State private var query = ""
    @State private var routePark: String?
    @State private var selectedRouteStop: RouteStopSelection?
    @State private var routeEditorSelection: RouteEditorSelection?
    @State private var showsSettings = false
    @State private var routeStart = 0
    @State private var showsRouteTimeline = false
    @State private var routeDetailsHeight: CGFloat?
    @AppStorage("omniqueue.forecast.routeSettings") private var routeSettingsData = Data()
    @State private var routeResults: RouteResults?
    @State private var finishedRouteKey: RouteSearchKey?

    private struct RouteSearchKey: Equatable {
        let park: String
        let forecast: UUID
        let rides: [ForecastRide]
        let scheduled: [Int]
        let start: Int
        let guest: GuestState?
        let settings: ForecastRouteSettings
    }

    private struct RouteResults {
        let plan: ForecastRoutePlan
        var cursor: ForecastRouteSearch.Options
        var options: [ForecastRouteSearch.Option]
        var following: ForecastRouteSearch.Option?
        private(set) var mapRoute: PlannerMapRoute?
        private(set) var selected = 0 {
            didSet { mapRoute = PlannerMapRoute(plan: plan, option: options[selected]) }
        }

        init(plan: ForecastRoutePlan, cursor: ForecastRouteSearch.Options,
             first: ForecastRouteSearch.Option?, following: ForecastRouteSearch.Option?) {
            self.plan = plan
            self.cursor = cursor
            self.following = following
            options = first.map { [$0] } ?? []
            mapRoute = first.flatMap { PlannerMapRoute(plan: plan, option: $0) }
        }

        var hasNext: Bool { selected + 1 < options.count || following != nil }

        mutating func selectPrevious() {
            guard selected > 0 else { return }
            selected -= 1
        }

        mutating func selectNext() {
            guard hasNext else { return }
            if selected + 1 == options.count, let following {
                options.append(following)
                self.following = cursor.next()
            }
            selected += 1
        }
    }

    private var focus: ForecastPark? { store.parks.first { $0.id == focusedParkID } ?? store.parks.first }
    private var showingRoute: Bool { routePark != nil && routePark == focus?.entityID }
    private var routeSettings: [String: ForecastRouteSettings] {
        (try? JSONDecoder().decode([String: ForecastRouteSettings].self, from: routeSettingsData)) ?? [:]
    }
    private var routeRequest: ForecastRouteRequest? {
        guard showingRoute, let park = focus else { return nil }
        // Keep the current search running while the editor saves changes.
        if let editor = routeEditorSelection,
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
        guard let request = routeRequest, let data = focusedData else { return nil }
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
        showingRoute ? routeResults?.mapRoute : nil
    }
    private var focusedData: ForecastMapData? { focus.flatMap { store.data[$0.id] } }
    private var timelineData: ForecastMapData? {
        guard let forecastRide else { return focusedData }
        return store.data[forecastRide.park.id]
    }
    private var ticks: [Int] { timelineData?.day?.timeline ?? [] }
    private var selectedTime: Int? { waitTimeSelection?.timestamp }
    private var preferForecast: Bool { waitTimeSelection?.preferForecast == true }
    private var nowTick: Int { Int(now.timeIntervalSince1970) / 300 * 300 }
    private var liveIndex: Int { ticks.lastIndex(where: { $0 <= nowTick }) ?? 0 }
    private var index: Int {
        guard let selectedTime else { return liveIndex }
        let ticks = ticks
        return ticks.indices.min(by: { abs(ticks[$0] - selectedTime) < abs(ticks[$1] - selectedTime) }) ?? liveIndex
    }
    private var highlightedTime: Int { selectedTime ?? Int(now.timeIntervalSince1970) }
    private var isForecast: Bool { selectedTime.map { $0 > nowTick } ?? false }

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
        // Read live wait state here so the map's separate hosting controller receives updated pins.
        let showOverview = showsParkSummaries
        let pins = (showOverview ? store.parks : visibleParks).map { park in
            let data = store.data[park.id]
            return ParkPins(park: park, snapshot: waitSnapshot(data),
                            rides: data?.mapRides(showExtraAttractions: showExtraAttractions) ?? [])
        }
        let badges = mapBadges(pins, itinerary: mapRoute, showOverview: showOverview)
        NavigationStack {
            Group {
                if let focus {
                    ScrollView {
                        VStack(alignment: .leading, spacing: 14) {
                            parkHeader(focus)
                            Color.clear.frame(height: previewMapHeight)
                                .onGeometryChange(for: CGRect.self, of: { $0.frame(in: .global) }) { previewMapFrame = $0 }
                            if !showingRoute { planningControls(focus) }
                            if let forecastRide {
                                timelineCard(forecastRide.park, compact: false, inspecting: true)
                            } else if showingRoute {
                                routePanel(focus)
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
                    .onGeometryChange(for: CGRect.self, of: { $0.frame(in: .global) }) { scrollFrame = $0 }
                } else if let error = store.parksError {
                    ContentUnavailableView {
                        Label("Parks unavailable", systemImage: "map")
                    } description: {
                        Text(error)
                    } actions: {
                        Button("Try Again") { Task { await store.loadParks() } }.buttonStyle(.bordered)
                    }
                } else {
                    ProgressView("Loading parks")
                }
            }
            .navigationTitle("Park Map")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) { mapOptions }
            }
            .sheet(isPresented: $showsSettings) {
                SettingsView(appearance: $appearance, showExtraAttractions: $showExtraAttractions,
                             planner: focus.flatMap { planner(for: $0) })
                    .preferredColorScheme(appearance.colorScheme ?? colorScheme)
            }
            .sheet(item: $routeEditorSelection) { routeEditor($0) }
            .sheet(item: $attractionsPark, onDismiss: { query = "" }) { attractions($0) }
            .sheet(isPresented: $showsLightningLaneGuide) {
                if let focus, let guide = LightningLaneGuide.forPark(focus.id) {
                    LightningLaneGuideView(park: focus, guide: guide).id(focus.id)
                }
            }
        }
        .accessibilityHidden(mapExpanded)
        .allowsHitTesting(!mapExpanded)
        .overlay {
            if let focus {
                parkMap(focus, badges: badges, snapshot: pins.first { $0.id == focus.id }?.snapshot)
            }
        }
        .task { await store.loadParks() }
        .onChange(of: mapRoute?.routeNodes) { _, nodes in
            if nodes != nil { fitRouteUnlessPanned() }
        }
        .task(id: cameraFlight) {
            if let cameraFlight { await animateCamera(cameraFlight) }
        }
        .task(id: search) { await buildRoute(search) }
        .task(id: visibleParks.map(\.id)) { await store.load(visibleParks.map(\.id)) }
        .task {
            while !Task.isCancelled {
                do { try await Task.sleep(for: .seconds(30)) } catch { break }
                now = Date()
            }
        }
        .onChange(of: ticks) { _, values in
            guard forecastRide == nil, let selectedTime, !values.contains(selectedTime) else { return }
            waitTimeSelection = nil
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
            if let focus {
                Button("Attractions", systemImage: "list.bullet") { attractionsPark = focus }
                if LightningLaneGuide.forPark(focus.id) != nil {
                    Button("Lightning Lane Drops", systemImage: "bolt.circle") { showsLightningLaneGuide = true }
                }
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

    private func parkMap(_ park: ForecastPark, badges: [MapBadge], snapshot: WaitSnapshot?) -> some View {
        GeometryReader { viewport in
            let safeArea = viewport.safeAreaInsets
            GeometryReader { surface in
                let origin = surface.frame(in: .global).origin
                let screen = CGRect(origin: .zero, size: surface.size)
                let card = previewMapFrame.offsetBy(dx: -origin.x, dy: -origin.y)
                let page = scrollFrame.offsetBy(dx: -origin.x, dy: -origin.y)
                if !card.isEmpty, !screen.isEmpty, !page.isEmpty, let position = Binding($mapCamera) {
                    let frame = mapExpanded ? screen : card
                    let visible = frame.intersection(mapExpanded ? screen : page)
                    let bounds = visible.isNull ? CGRect(origin: frame.origin, size: .zero) : visible
                    let cornerRadius: CGFloat = mapExpanded ? 0 : 21
                    let window = RoundedRectangle(cornerRadius: cornerRadius)
                        .size(bounds.size)
                        .offset(x: bounds.minX, y: bounds.minY)
                    let rightToLeft = layoutDirection == .rightToLeft
                    let inspection = forecastRide
                    let duration = reduceMotion ? 0 : 0.42
                    let dockInset = mapAttributionClearance + safeArea.bottom
                    let popupBottom = mapExpanded ? screen.maxY - dockInset - compactTimelineHeight - mapDockSpacing
                        : card.maxY - 24
                    let popupWidth = min(max(0, frame.width - 24), mapExpanded ? 350 : 290)
                    let previewPadding = MapAttributionPadding(crop: mapCrop(of: card, in: screen),
                                                               bottomInset: safeArea.bottom, size: screen.size)
                    let expandedPadding = MapAttributionPadding(bottomInset: safeArea.bottom, size: screen.size)

                    ForecastMapSurface(
                        content: mapSurface(park, badges: badges, snapshot: snapshot, position: position, size: screen.size,
                                            attribution: mapExpanded ? expandedPadding : previewPadding),
                        leadingControls: mapLeadingControls(park),
                        trailingControls: mapResizeButton,
                        parkPicker: mapParkPicker,
                        dock: expandedMapDock(park, inspection: inspection, bottomInset: dockInset)
                            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .bottom)
                            .ignoresSafeArea(.container),
                        popup: ForecastPopupLayout {
                            MapForecastPopup(inspection: inspection, animation: forecastPopupAnimation) { selection in
                                rideForecastPopup(selection, width: popupWidth, expanded: mapExpanded)
                                    .onGeometryChange(for: CGFloat.self, of: { $0.size.height }) { forecastPopupHeight = $0 }
                            }
                        },
                        placement: .init(clipFrame: bounds, cornerRadius: cornerRadius,
                                         toolbarFrame: frame, topInset: safeArea.top, rightToLeft: rightToLeft,
                                         previewFooter: previewPadding.footer(in: screen),
                                         expandedFooter: expandedPadding.footer(in: screen),
                                         popupAnchor: CGPoint(x: frame.midX, y: popupBottom)),
                        size: screen.size,
                        dockHeight: expandedDockHeight,
                        popupSize: inspection == nil ? .zero : CGSize(width: popupWidth, height: forecastPopupHeight),
                        expanded: mapExpanded, duration: duration
                    )
                    .frame(width: screen.width, height: screen.height)
                    .contentShape(window)
                }
            }
            .onGeometryChange(for: CGRect.self, of: { $0.frame(in: .global) }) { frame in
                guard !frame.isEmpty else { return }
                let resized = frame.size != mapSurfaceSize
                mapSurfaceFrame = frame
                // Seed the camera before mounting MapKit and projecting its first badges.
                if mapCamera == nil {
                    mapCamera = .camera(defaultCamera(park, initialSurfaceHeight: frame.height))
                }
                if resized { fitRouteUnlessPanned() }
            }
            .ignoresSafeArea()
        }
    }

    private func mapCrop(of frame: CGRect, in surface: CGRect) -> UIEdgeInsets {
        let visible = frame.intersection(surface)
        guard !visible.isEmpty else { return .zero }
        return UIEdgeInsets(top: visible.minY - surface.minY, left: visible.minX - surface.minX,
                            bottom: surface.maxY - visible.maxY, right: surface.maxX - visible.maxX)
    }

    private func mapSurface(_ park: ForecastPark, badges: [MapBadge], snapshot: WaitSnapshot?,
                            position: Binding<MapCameraPosition>, size: CGSize, attribution: MapAttributionPadding) -> some View {
        let inspection = forecastRide
        let dismissPlanning = mapExpanded && showsMapPlanningMenu
        return MapReader { proxy in
            let visibleBadges = clusterParkBadges(badges, proxy: proxy, height: size.height)
                .filter { !$0.isParkLabel || isVisibleParkLabel($0, proxy: proxy, size: size) }
            mapTiles(park, badges: visibleBadges, snapshot: snapshot, proxy: proxy, position: position)
                // Position the native attribution with balanced insets to hold MapKit's projection at screen center.
                .safeAreaPadding(.horizontal, attribution.horizontal)
                .safeAreaPadding(.vertical, attribution.vertical)
                .frame(width: size.width, height: size.height)
                .background {
                    ForecastMapGestureObserver(onTap: inspection != nil || dismissPlanning ? {
                        if dismissPlanning { setMapPlanningMenu(false) }
                        if let inspection { dismissForecastAfterMapTap(inspection) }
                    } : nil, onMovement: dismissPlanning ? { setMapPlanningMenu(false) } : nil)
                }
        }
        .frame(width: size.width, height: size.height)
    }

    private func mapLeadingControls(_ park: ForecastPark) -> some View {
        HStack(spacing: mapToolbarSpacing) {
            Button {
                setMapPlanningMenu(false)
                aerial.toggle()
            } label: {
                control(aerial ? "Street map" : "Aerial map", icon: aerial ? "map" : "globe.americas")
            }
            locationMenu(park)
        }
        .buttonStyle(.plain)
        .fixedSize()
    }

    private var mapParkPicker: some View {
        parkPicker { control("Jump to a park", icon: "mappin.and.ellipse") }
            .buttonStyle(.plain)
            .fixedSize()
    }

    private var mapResizeButton: some View {
        Button(action: toggleMapSize) {
            control(mapExpanded ? "Close full-screen map" : "Expand map",
                    icon: mapExpanded ? "arrow.down.right.and.arrow.up.left" : "arrow.up.left.and.arrow.down.right")
        }
        .buttonStyle(.plain)
        .fixedSize()
    }

    private static let forecastPopupScale: CGFloat = 0.97

    private var forecastPopupAnimation: Animation? {
        reduceMotion ? nil : .easeInOut(duration: 0.25)
    }

    private func rideForecastPopup(_ inspection: RideSelection, width: CGFloat, expanded: Bool) -> some View {
        forecastChart(inspection, height: expanded ? 144 : 122, popupWidth: width, dismiss: { forecastRide = nil })
            .frame(width: width)
            .shadow(color: .black.opacity(0.22), radius: 12, y: 5)
            .accessibilityElement(children: .contain)
            .accessibilityIdentifier("ride-forecast-popup")
            .transition(.opacity.combined(with: .scale(scale: Self.forecastPopupScale, anchor: .bottom)))
    }

    private func expandedMapDock(_ park: ForecastPark, inspection: RideSelection?, bottomInset: CGFloat) -> some View {
        VStack(alignment: .trailing, spacing: mapDockSpacing) {
            if inspection == nil {
                if showingRoute {
                    routePanel(park, overMap: true)
                } else {
                    mapPlanningMenu(park)
                }
            }
            if inspection != nil || !showingRoute || showsRouteTimeline {
                timelineCard(inspection?.park ?? park, compact: true, inspecting: inspection != nil)
                    .onGeometryChange(for: CGFloat.self, of: { $0.size.height }) { compactTimelineHeight = $0 }
            }
        }
        .animation(forecastPopupAnimation, value: inspection?.id)
        .frame(maxWidth: 440)
        .padding(.horizontal, 12)
        .frame(maxWidth: .infinity)
        // Keep MapKit’s attribution visible and tappable below the dock.
        .padding(.bottom, bottomInset)
        .onGeometryChange(for: CGFloat.self, of: { $0.size.height }) { height in
            expandedDockHeight = height
        }
    }

    private func planningControls(_ park: ForecastPark) -> some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 8) { planningButtons(park) }
            VStack(spacing: 8) { planningButtons(park) }
        }
    }

    private func mapPlanningMenu(_ park: ForecastPark) -> some View {
        let hiddenOffset: CGFloat = showsMapPlanningMenu ? 0 : (layoutDirection == .leftToRight ? 1 : -1)
        let toggleSpacing: CGFloat = 8
        let slide: Animation = showsMapPlanningMenu
            ? .timingCurve(0.38, 0, 0.18, 1, duration: 0.54)
            : .timingCurve(0.82, 0, 0.62, 1, duration: 0.54)
        return HStack(alignment: .bottom, spacing: toggleSpacing) {
            HStack(spacing: 8) {
                mapPlanningAction(park, section: .visit)
                mapPlanningAction(park, section: .rides)
                    .offset(x: 28 * hiddenOffset)
            }
            .padding(toggleSpacing)
            .visualEffect { content, geometry in
                content.offset(x: geometry.size.width * hiddenOffset)
            }
            .mask {
                HStack(spacing: 0) {
                    Rectangle()
                    LinearGradient(stops: [
                        .init(color: .white, location: 0),
                        .init(color: .white.opacity(0.85), location: 0.25),
                        .init(color: .white.opacity(0.15), location: 0.75),
                        .init(color: .clear, location: 1)
                    ], startPoint: .leading, endPoint: .trailing)
                    // The clear edge stays at the toggle. The fade retreats into the gap as the buttons settle.
                    .frame(width: showsMapPlanningMenu ? toggleSpacing : 68)
                }
            }
            .padding(-toggleSpacing)
            .allowsHitTesting(showsMapPlanningMenu)
            .accessibilityHidden(!showsMapPlanningMenu)
            .accessibilityAction(.escape) { setMapPlanningMenu(false) }
            Button {
                setMapPlanningMenu(!showsMapPlanningMenu)
            } label: {
                control(showsMapPlanningMenu ? "Close route planning" : "Show route planning") {
                    ZStack {
                        Image(systemName: "point.topleft.down.to.point.bottomright.curvepath")
                            .opacity(showsMapPlanningMenu ? 0 : 1)
                        Image(systemName: "xmark")
                            .opacity(showsMapPlanningMenu ? 1 : 0)
                    }
                    .transaction(value: showsMapPlanningMenu) { transaction in
                        if !showsMapPlanningMenu {
                            transaction.animation = reduceMotion ? nil : .easeOut(duration: 0.48)
                        }
                    }
                }
            }
            .buttonStyle(.plain)
            .accessibilityIdentifier("map-planning-menu")
            .zIndex(1)
        }
        .frame(maxWidth: 360, alignment: .trailing)
        // Animate inside the hosted dock so the slide follows the menu state.
        .animation(reduceMotion ? nil : slide, value: showsMapPlanningMenu)
    }

    @ViewBuilder
    private func mapPlanningAction(_ park: ForecastPark, section: ForecastRouteEditor.SectionTab) -> some View {
        let button = planningButton(park, section: section, overMap: true)
            .environment(\.colorScheme, aerial ? .dark : colorScheme)
        if #available(iOS 26.0, *), !reduceTransparency {
            GlassEffectContainer { button }
        } else {
            button
        }
    }

    @ViewBuilder
    private func planningButtons(_ park: ForecastPark) -> some View {
        planningButton(park, section: .visit, overMap: false)
        planningButton(park, section: .rides, overMap: false)
    }

    private func planningButton(_ park: ForecastPark, section: ForecastRouteEditor.SectionTab, overMap: Bool) -> some View {
        let isVisit = section == .visit
        let title: LocalizedStringKey = isVisit && showingRoute ? "Edit Route" : section.title
        let icon = isVisit ? "point.topleft.down.to.point.bottomright.curvepath" : "star"
        let tint = isVisit ? Color(red: 0.89, green: 0.43, blue: 0.18) : Color(red: 0.27, green: 0.55, blue: 0.87)
        return Button {
            openRouteEditor(for: park, section: section)
        } label: {
            Label(title, systemImage: icon)
        }
        .buttonStyle(MapPlanningButtonStyle(tint: tint, overMap: overMap))
        .accessibilityIdentifier(isVisit ? "map-plan-route" : "map-ride-priorities")
    }

    private func setMapPlanningMenu(_ visible: Bool) {
        guard showsMapPlanningMenu != visible else { return }
        showsMapPlanningMenu = visible
    }

    private func toggleMapSize() {
        setMapPlanningMenu(false)
        cameraFlight = nil
        // Keep the page and camera still while the map moves between two stable rectangles.
        mapExpanded.toggle()
    }

    private func mapBadges(_ pins: [ParkPins], itinerary: PlannerMapRoute?, showOverview: Bool) -> [MapBadge] {
        if showOverview {
            return pins.map { group in
                MapBadge(id: "park/\(group.id)", title: group.park.name,
                         coordinate: coordinate(group.park), content: .park(group))
            }
        }
        var badges: [MapBadge] = []
        let scheduled = Set(itinerary?.stops.compactMap(\.rideID) ?? [])
        if let itinerary {
            for pin in itinerary.pins {
                badges.append(MapBadge(id: "stop/\(pin.id)", title: pin.stop.label,
                                       coordinate: pin.coordinate, content: .stop(pin.stop)))
            }
        }
        for group in pins {
            if let snapshot = group.snapshot {
                for ride in group.rides {
                    guard group.park.entityID != routePark || !scheduled.contains(ride.id),
                          let point = ride.coordinate, let reading = snapshot.readings[ride.id], reading.isComparable else { continue }
                    badges.append(MapBadge(id: "ride/\(group.id)/\(ride.id)", title: ride.name,
                                           coordinate: CLLocationCoordinate2D(latitude: point.latitude, longitude: point.longitude),
                                           content: .ride(group.park, ride, reading, snapshot.source)))
                }
            }
        }
        return badges
    }

    private func clusterParkBadges(_ badges: [MapBadge], proxy: MapProxy, height: CGFloat) -> [MapBadge] {
        // Keep individual park names throughout city and metro-area views.
        let individualParkDistance: CLLocationDistance = 250_000
        guard showsParkSummaries, let distance = lastCamera?.distance, distance > individualParkDistance else { return badges }
        var parks: [String: ForecastPark] = [:]
        var items: [MapLabelLayout.Item] = []
        for badge in badges {
            guard case .park(let group) = badge.content,
                  let center = proxy.convert(badge.coordinate, to: .local), center.x.isFinite, center.y.isFinite else { continue }
            if let revealedParks, distance <= revealedParks.maximumDistance, revealedParks.ids.contains(group.id) { continue }
            let size = badgeSizes[badge.id] ?? initialParkBadgeSize
            let frame = CGRect(x: center.x - size.width / 2, y: center.y - size.height / 2, width: size.width, height: size.height)
            items.append(MapLabelLayout.Item(id: badge.id, frame: frame, placement: .park))
            parks[badge.id] = group.park
        }
        // Gradually tighten the label spacing allowance beyond the metro view.
        let maximumOffset = max(5, 12_000 * height / (distance - individualParkDistance))
        let clusters = MapLabelLayout.crowdedParks(items, maximumOffset: maximumOffset) { a, b in
            guard let first = parks[a], let second = parks[b] else { return false }
            return MKMapPoint(coordinate(first)).distance(to: MKMapPoint(coordinate(second))) < 100_000
        }
        guard !clusters.isEmpty else { return badges }
        let collapsed = Set(clusters.joined())
        var result = badges.filter { !collapsed.contains($0.id) }
        for ids in clusters {
            let members = ids.compactMap { parks[$0] }
            let bounds = parkBounds(members)
            let center = MKMapPoint(x: bounds.midX, y: bounds.midY).coordinate
            result.append(MapBadge(id: ids.joined(separator: "|"), title: String(localized: "\(members.count) parks"),
                                   coordinate: center, content: .cluster(members)))
        }
        return result
    }

    private func isVisibleParkLabel(_ badge: MapBadge, proxy: MapProxy, size: CGSize) -> Bool {
        // MapKit can place the annotation once its projection becomes available.
        guard let point = proxy.convert(badge.coordinate, to: .local), point.x.isFinite, point.y.isFinite else {
            return true
        }
        let visible = CGRect(origin: .zero, size: size).insetBy(dx: -160, dy: -100)
        guard visible.contains(point) else { return false }
        guard let camera = lastCamera, camera.distance > 1_000_000 else { return true }
        // A coordinate on the back of the globe can project onto the visible hemisphere.
        guard let surface = proxy.convert(point, from: .local) else { return false }
        return MKMapPoint(surface).distance(to: MKMapPoint(badge.coordinate)) < camera.distance * 0.01
    }

    private func badgeLayout(_ badges: [MapBadge], proxy: MapProxy)
        -> (anchors: [String: UnitPoint], frames: [String: CGRect]) {
        // The continuous camera updates invalidate this projection during pans, zooms and rotation.
        guard lastCamera != nil else { return ([:], [:]) }
        let projected = badges.compactMap { badge -> (badge: MapBadge, item: MapLabelLayout.Item)? in
            guard let center = proxy.convert(badge.coordinate, to: .local),
                  center.x.isFinite, center.y.isFinite else { return nil }
            let initialSize: CGSize
            let placement: MapLabelLayout.Placement
            let attraction = MapLabelLayout.Placement.attraction(latitude: badge.coordinate.latitude,
                                                                longitude: badge.coordinate.longitude)
            switch badge.content {
            case .park, .cluster:
                initialSize = initialParkBadgeSize
                placement = .park
            case .ride:
                initialSize = CGSize(width: 44, height: 24)
                placement = attraction
            case .stop(let stop):
                initialSize = CGSize(width: 64, height: 30)
                placement = stop.rideID == nil ? .fixed : attraction
            }
            let size = badgeSizes[badge.id] ?? initialSize
            let frame = CGRect(x: center.x - size.width / 2, y: center.y - size.height / 2,
                               width: size.width, height: size.height)
            return (badge, MapLabelLayout.Item(id: badge.id, frame: frame, placement: placement))
        }
        let frames = MapLabelLayout.frames(for: projected.map(\.item))
        var anchors: [String: UnitPoint] = [:]
        for (badge, item) in projected {
            guard let frame = frames[item.id] else { continue }
            let offset = CGSize(width: frame.midX - item.frame.midX, height: frame.midY - item.frame.midY)
            if abs(offset.width) > 0.01 || abs(offset.height) > 0.01 {
                anchors[item.id] = badge.anchor(for: offset, visualSize: frame.size)
            }
        }
        return (anchors, frames)
    }

    private func measuredBadge(_ content: some View, id: String) -> some View {
        content.onGeometryChange(for: CGSize.self, of: { $0.size }) { rememberBadgeSize($0, id: id) }
    }

    private func rememberBadgeSize(_ size: CGSize, id: String) {
        if size.width > 0, size.height > 0, badgeSizes[id] != size { badgeSizes[id] = size }
    }

    private func mapTiles(_ park: ForecastPark, badges: [MapBadge], snapshot: WaitSnapshot?,
                          proxy: MapProxy, position: Binding<MapCameraPosition>) -> some View {
        let itinerary = mapRoute
        let selectedSlot = highlightedRouteSlot
        let layout = badgeLayout(badges, proxy: proxy)
        let titleIDs = routeTitleIDs(itinerary?.pins ?? [], selectedSlot: selectedSlot, badgeFrames: layout.frames)
        return Map(position: position, interactionModes: .all) {
            if let itinerary {
                ForEach(itinerary.legs) { leg in
                    MapPolygon(leg.footprint)
                        .foregroundStyle(routeBlue)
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
            }
            if location.authorized, let fix = location.fix {
                Annotation("Your location", coordinate: fix.coordinate) {
                    ForecastLocationMarker(location: location)
                }
                .annotationTitles(.hidden)
            }
            ForEach(badges) { badge in
                let anchor = layout.anchors[badge.id] ?? .center
                switch badge.content {
                case .park(let group):
                    Annotation(badge.title, coordinate: badge.coordinate, anchor: anchor) {
                        Button { jump(to: group.park) } label: {
                            measuredBadge(parkPin(group), id: badge.id)
                        }
                        .buttonStyle(MapAnnotationTapStyle())
                        .accessibilityIdentifier("park-badge-\(group.id)")
                    }
                    .annotationTitles(.hidden)
                case .cluster(let members):
                    Annotation(badge.title, coordinate: badge.coordinate, anchor: anchor) {
                        Button { revealParks(members) } label: {
                            measuredBadge(clusterPin(badge.title), id: badge.id)
                        }
                        .buttonStyle(MapAnnotationTapStyle())
                        .accessibilityHint("Zooms in to show individual parks")
                        .accessibilityIdentifier("park-cluster-\(members.count)")
                    }
                    .annotationTitles(.hidden)
                case let .ride(ridePark, ride, reading, source):
                    Annotation(badge.title, coordinate: badge.coordinate, anchor: anchor) {
                        Button { showRideForecast(ride, park: ridePark) } label: {
                            measuredBadge(WaitBadge(reading: reading, source: source, compact: true), id: badge.id)
                                .frame(minHeight: 44)
                        }
                        .buttonStyle(MapAnnotationTapStyle())
                        .accessibilityLabel("\(ride.name), \(reading.label), \(source.label)")
                    }
                case .stop(let stop):
                    Annotation(badge.title, coordinate: badge.coordinate, anchor: anchor) {
                        routeRideMarker(stop, park: park, snapshot: snapshot,
                                        isSelected: stop.slot == selectedSlot, badgeID: badge.id)
                    }
                    .annotationTitles(titleIDs.contains(stop.place) ? .visible : .hidden)
                }
            }
        }
        .mapControls { }
        .mapStyle(aerial ? .imagery(elevation: .realistic) : .standard(elevation: .flat))
        .onChange(of: position.wrappedValue.positionedByUser) { _, positionedByUser in
            if positionedByUser { cameraFlight = nil }
        }
        .onMapCameraChange(frequency: .continuous) { context in
            lastCamera = context.camera
            if location.authorized, location.mapHeading != context.camera.heading {
                location.mapHeading = context.camera.heading
            }
        }
        .onMapCameraChange(frequency: .onEnd) { context in
            cameraChanged(context, positionedByUser: position.wrappedValue.positionedByUser)
        }
        .accessibilityLabel("Park wait map")
        .accessibilityAction(named: mapExpanded ? "Close full-screen map" : "Expand map", toggleMapSize)
    }

    private func showRoute(for park: ForecastPark, start: Int?) {
        if focus?.id != park.id { jump(to: park) }
        forecastRide = nil
        let current = Int(Date().timeIntervalSince1970)
        let nextStart = max(start ?? current, current)
        if routePark != park.entityID || routeStart != nextStart {
            selectedRouteStop = nil
            showsRouteTimeline = false
        }
        routeStart = nextStart
        routePark = park.entityID
    }

    private func hideRoute() {
        routePark = nil
        showsRouteTimeline = false
        selectedRouteStop = nil
        routeResults = nil
        finishedRouteKey = nil
    }

    private func buildRoute(_ key: RouteSearchKey?) async {
        guard !Task.isCancelled, key == routeSearchKey else { return }
        if let key, key == finishedRouteKey { return }
        routeResults = nil
        finishedRouteKey = nil
        guard let key, let request = routeRequest else { return }
        let step = ForecastRouteSearch.step
        let firstQueueEntry = (request.start + step - 1) / step * step
        guard let latestQueueEntry = request.latestQueueEntry, firstQueueEntry <= latestQueueEntry,
              request.leaveBy(for: request.settings).map({ firstQueueEntry < $0 }) ?? true else {
            finishedRouteKey = key
            return
        }
        let deadline = ContinuousClock.now + .seconds(8)
        let worker = Task.detached(priority: .userInitiated) {
            let plan = try ForecastRoutePlan(request: request, deadline: deadline)
            var options = try ForecastRouteSearch.solve(plan.input, deadline: deadline)
            let first = options.next()
            let following = options.next()
            return (plan, options, first, following)
        }
        let results = await withTaskCancellationHandler {
            try? await worker.value
        } onCancel: {
            worker.cancel()
        }
        guard !Task.isCancelled, key == routeSearchKey else { return }
        if let (plan, cursor, first, following) = results {
            routeResults = RouteResults(plan: plan, cursor: cursor, first: first, following: following)
        }
        finishedRouteKey = key
    }

    private func fitRouteUnlessPanned() {
        guard mapCamera?.positionedByUser != true,
              !routeStops.contains(where: { RouteStopSelection($0) == selectedRouteStop }) else { return }
        fitRoute()
    }

    private func fitRoute() {
        guard let mapRoute else { return }
        let bounds = mapRoute.bounds
        let frame = visibleMapFrame
        guard !frame.isEmpty, !mapSurfaceFrame.isEmpty else {
            setMapPosition(.rect(bounds), animated: true)
            return
        }
        // Let MapKit fit the bounds for this viewport, then ease to its camera.
        let framingMap = MKMapView(frame: CGRect(origin: .zero, size: mapSurfaceSize))
        if mapExpanded {
            let bottom = min(expandedMapControlsHeight, max(0, frame.height - 144))
            let padding = UIEdgeInsets(top: 56, left: 0, bottom: bottom, right: 0)
            framingMap.setVisibleMapRect(bounds, edgePadding: padding, animated: false)
        } else {
            framingMap.setVisibleMapRect(bounds, edgePadding: mapCrop(of: frame, in: mapSurfaceFrame), animated: false)
        }
        moveMap(to: MapCamera(framingMap.camera))
    }

    private func routeTitleIDs(_ pins: [PlannerMapRoute.Pin], selectedSlot: Int?, badgeFrames: [String: CGRect]) -> Set<Int> {
        let selected = pins.first { $0.stop.slot == selectedSlot }
        var visible = Set([selected?.id].compactMap { $0 })
        guard viewport != nil else { return visible }
        // Give the selected name priority where several stops are close together.
        let frames = pins.compactMap { pin in
            badgeFrames["stop/\(pin.id)"].map { badge in
                (id: pin.id, title: CGRect(x: badge.midX - 64, y: badge.midY + max(22, badge.height / 2),
                                           width: 128, height: 38), badge: badge)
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

    private func selectRouteStop(_ stop: PlannerMapRoute.Stop, park: ForecastPark, center: Bool = true) {
        selectedRouteStop = RouteStopSelection(stop)
        if stop.rideID != nil { waitTimeSelection = WaitTimeSelection(timestamp: stop.time, preferForecast: true) }
        guard center, let coordinate = mapRoute?.pins.first(where: { $0.stop.slot == stop.slot })?.coordinate else { return }
        let current = lastCamera ?? defaultCamera(park)
        let camera = MapCamera(centerCoordinate: coordinate, distance: min(current.distance, 1_000),
                               heading: current.heading, pitch: current.pitch)
        // Let MapKit interpolate between stops without updating the route menu every frame.
        setMapPosition(.camera(camera), animated: true)
    }

    private func routeRideMarker(_ stop: PlannerMapRoute.Stop, park: ForecastPark, snapshot: WaitSnapshot?,
                                 isSelected: Bool, badgeID: String) -> some View {
        let reading = stop.rideID.flatMap { snapshot?.readings[$0] }.flatMap { $0.isComparable ? $0 : nil }
        return Button {
            selectRouteStop(stop, park: park, center: !isSelected || stop.rideID == nil)
            if isSelected || forecastRide != nil, let rideID = stop.rideID {
                let ride = store.data[park.id]?.rides.first { $0.id == rideID }
                    ?? ForecastRide(id: rideID, name: stop.label, coordinate: nil)
                showRideForecast(ride, park: park)
            }
        } label: {
            HStack(spacing: 3) {
                Text(stop.slot + 1, format: .number)
                    .font(.caption2.weight(.semibold).monospacedDigit())
                    .foregroundStyle(.white)
                    .padding(.horizontal, 4)
                    .padding(.vertical, 2)
                    .background(Color(red: 0.13, green: 0.25, blue: 0.46), in: Capsule())
                if let reading, let snapshot {
                    WaitBadge(reading: reading, source: snapshot.source, compact: true)
                } else if stop.rideID == nil {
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
            .onGeometryChange(for: CGSize.self, of: { $0.size }) { rememberBadgeSize($0, id: badgeID) }
            .frame(minWidth: 44, minHeight: 44)
            .contentShape(Rectangle())
        }
        .buttonStyle(MapAnnotationTapStyle())
        .accessibilityLabel(reading.map { String(localized: "Stop \(stop.slot + 1), \(stop.label), \($0.label)") }
                            ?? String(localized: "Stop \(stop.slot + 1), \(stop.label)"))
        .accessibilityHint(stop.rideID != nil && (isSelected || forecastRide != nil)
                           ? "Opens this ride’s forecast" : "Highlights and centers this stop on the map")
        .accessibilityAddTraits(isSelected ? .isSelected : [])
        .accessibilityIdentifier("map-route-stop-\(stop.slot)")
    }

    @ViewBuilder
    private func routePanel(_ park: ForecastPark, overMap: Bool = false) -> some View {
        let shape = RoundedRectangle(cornerRadius: overMap ? 22 : 18)
        let route = mapRoute
        let panel = VStack(alignment: .leading, spacing: overMap ? 4 : 8) {
            routePanelHeader(park, route: route, overMap: overMap)
            if let route {
                if overMap {
                    if !showsRouteTimeline { routeWaitTime(park) }
                    let limit: CGFloat = 230
                    ScrollView {
                        routeSchedule(route, park: park, overMap: true)
                            .onGeometryChange(for: CGFloat.self, of: { $0.size.height }) { routeDetailsHeight = $0 }
                    }
                    .scrollBounceBehavior(.basedOnSize)
                    .frame(height: min(routeDetailsHeight ?? limit, limit))
                } else {
                    routeWaitTime(park)
                    routeSchedule(route, park: park, overMap: false)
                }
                if !route.legs.isEmpty {
                    Link("© OpenStreetMap contributors", destination: AppLinks.openStreetMapCopyright)
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, 12)
        .padding(.vertical, overMap ? 6 : 12)

        if #available(iOS 26.0, *), overMap, !reduceTransparency {
            panel.glassEffect(.regular, in: shape)
                .environment(\.colorScheme, aerial ? .dark : colorScheme)
        } else if overMap, reduceTransparency {
            panel.background(Color(.secondarySystemGroupedBackground), in: shape)
        } else {
            panel.background(.regularMaterial, in: shape)
        }
    }

    private func routePanelHeader(_ park: ForecastPark, route: PlannerMapRoute?, overMap: Bool) -> some View {
        HStack(spacing: 4) {
            if let route, let exit = route.stops.last {
                let rideCount = route.stops.count - 1
                VStack(alignment: .leading, spacing: 2) {
                    Text("\(rideCount) rides")
                        .font(.subheadline.weight(.semibold))
                    Text("Exit at \(park.clock(exit.time))")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                .accessibilityElement(children: .combine)
            } else if let key = routeSearchKey, key != finishedRouteKey {
                ProgressView().controlSize(.small).accessibilityLabel("Planning route")
            } else if store.requests[park.id] != nil || refreshing {
                ProgressView().controlSize(.small).accessibilityLabel("Loading forecasts")
            } else {
                Text("No route available").font(.subheadline.weight(.semibold))
            }
            Spacer(minLength: 0)
            if route != nil { routePanelButton("Fit route", systemImage: "scope", action: fitRoute) }
            Menu {
                Button("Edit Route", systemImage: "pencil") { openRouteEditor(for: park, section: .visit) }
                    .accessibilityIdentifier("map-plan-route")
                if overMap {
                    Button(showsRouteTimeline ? "Hide wait timeline" : "Show wait timeline", systemImage: "clock") {
                        showsRouteTimeline.toggle()
                    }
                }
                if let results = routeResults, results.selected > 0 || results.hasNext {
                    Menu("Other routes", systemImage: "arrow.left.arrow.right") {
                        Button("Previous route", systemImage: "chevron.left") {
                            selectedRouteStop = nil
                            routeResults?.selectPrevious()
                        }
                        .disabled(results.selected == 0)
                        Button("Next route", systemImage: "chevron.right") {
                            selectedRouteStop = nil
                            routeResults?.selectNext()
                        }
                        .disabled(!results.hasNext)
                    }
                }
                if routeRequest == nil {
                    Button("Refresh forecasts", systemImage: "arrow.clockwise") { Task { await refresh() } }
                }
                Button("Hide route", systemImage: "xmark", action: hideRoute)
            } label: {
                Label("Route actions", systemImage: "ellipsis")
                    .labelStyle(.iconOnly)
                    .frame(minWidth: 44, minHeight: 44)
                    .contentShape(Rectangle())
            }
        }
        .buttonStyle(.plain)
    }

    @ViewBuilder
    private func routeWaitTime(_ park: ForecastPark) -> some View {
        if let selectedTime {
            Text("Waits at \(park.clock(selectedTime))")
                .font(.caption.weight(.medium).monospacedDigit())
                .foregroundStyle(.secondary)
                .accessibilityIdentifier("route-wait-time")
        }
    }

    private func routePanelButton(_ title: LocalizedStringKey, systemImage: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Label(title, systemImage: systemImage)
                .labelStyle(.iconOnly)
                .frame(minWidth: 44, minHeight: 44)
                .contentShape(Rectangle())
        }
    }

    private func routeSchedule(_ route: PlannerMapRoute, park: ForecastPark, overMap: Bool) -> some View {
        let selectedSlot = highlightedRouteSlot
        return VStack(alignment: .leading, spacing: 8) {
            Text("Start at \(park.clock(route.startTime))")
                .font(.caption)
                .foregroundStyle(.secondary)
            ScrollViewReader { proxy in
                ScrollView(.horizontal) {
                    HStack(alignment: .top, spacing: 8) {
                        ForEach(route.stops) { stop in
                            routeStopCard(stop, park: park, overMap: overMap, isSelected: stop.slot == selectedSlot)
                        }
                    }
                }
                .onChange(of: selectedSlot, initial: true) { _, slot in
                    if let slot { proxy.scrollTo(slot) }
                }
            }
        }
    }

    private func routeStopCard(_ stop: PlannerMapRoute.Stop, park: ForecastPark, overMap: Bool, isSelected: Bool) -> some View {
        Button { selectRouteStop(stop, park: park) } label: {
            VStack(alignment: .leading, spacing: 4) {
                Text("Stop \(stop.slot + 1) · \(park.clock(stop.time))")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
                Text(stop.label)
                    .font(.subheadline.weight(.semibold))
                    .lineLimit(2...)
                    .fixedSize(horizontal: false, vertical: true)
                    .multilineTextAlignment(.leading)
            }
            .frame(width: stopCardWidth, alignment: .leading)
            .padding(9)
            .background(overMap ? Color.primary.opacity(0.08) : Color(.secondarySystemGroupedBackground),
                        in: .rect(cornerRadius: 12))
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
        setMapPlanningMenu(false)
        let settings = savedSettings(for: park)
        let activeStart = routePark == park.entityID ? routeStart : nil
        let timelineParkID = forecastRide?.park.id ?? focus?.id
        let mapTime = park.id == timelineParkID && isForecast ? selectedTime : nil
        let selection = RouteEditorSelection(park: park, section: section, ride: ride,
                                             suggestedStart: settings.startTime == nil ? activeStart ?? mapTime : mapTime,
                                             activeStart: activeStart, initialSettings: settings)
        routeEditorSelection = selection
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
        let savedOriginName = location.flatMap { saved in
            saved.key != "entrance" && session?.catalog.coordinate(for: saved.nodeId) != nil ? saved.name : nil
        }
        let status = store.requests[park.id] != nil ? String(localized: "Loading this park’s forecasts…")
            : dataStatus(park) ?? String(localized: "No forecast time is available for routing today.")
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
                                   savedOriginName: savedOriginName, suggestedStart: selection.suggestedStart,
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

    private func clusterPin(_ title: String) -> some View {
        Text(title)
            .font(.subheadline.weight(.semibold))
            .fixedSize()
            .padding(.horizontal, 12)
            .frame(minHeight: 44)
            .background(.regularMaterial, in: .rect(cornerRadius: 12))
            .overlay { RoundedRectangle(cornerRadius: 12).strokeBorder(Color.accentColor.opacity(0.65)) }
    }

    private func control(_ title: LocalizedStringKey, icon: String) -> some View {
        control(title) { Image(systemName: icon).contentTransition(.identity) }
    }

    @ViewBuilder
    private func control(_ title: LocalizedStringKey, @ViewBuilder symbol: () -> some View) -> some View {
        let label = Label { Text(title) } icon: { symbol() }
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
            if let status = dataStatus(park) {
                Label(status, systemImage: "info.circle")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            }
        }
    }

    @ViewBuilder
    private func timelineCard(_ park: ForecastPark, compact: Bool, inspecting: Bool = false) -> some View {
        let tint: Color = isForecast ? .indigo : .accentColor
        let operatingHours = timelineData?.day?.operatingHours ?? []
        let shape = RoundedRectangle(cornerRadius: 18)
        let liveButton = Button { jumpToLive() } label: {
            if compact || inspecting { Image(systemName: "dot.radiowaves.left.and.right") }
            else { Label("Now", systemImage: "dot.radiowaves.left.and.right") }
        }
        .font(.caption.weight(.semibold))
        .buttonStyle(.bordered)
        .accessibilityLabel("Jump to live waits")
        let card = VStack(alignment: .leading, spacing: 2) {
            ZStack {
                // Reserve the button’s height while keeping the live-time label flush to the edge.
                liveButton.hidden()
                HStack(alignment: .center, spacing: 10) {
                    let time = park.clock(highlightedTime)
                    Text(time)
                        .font(.system(compact ? .title3 : .title2, design: .rounded).weight(.semibold).monospacedDigit())
                        .lineLimit(1)
                        .accessibilityLabel("Park time, \(time)")
                    Spacer(minLength: 0)
                    if !inspecting {
                        Text(timelineLabel)
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(compact ? Color.primary : tint)
                            .lineLimit(1)
                    }
                    if selectedTime != nil { liveButton }
                }
            }
            if ticks.count > 1 {
                TimelineScrubber(index: index, lastIndex: ticks.count - 1, liveIndex: liveIndex, compact: compact,
                                 spokenValue: String(localized: "\(park.clock(highlightedTime)), \(timelineLabel)"), onChange: select)
                    .frame(height: 44)
                    .background { timelineTrack }
                if let opening = operatingHours.first?.lowerBound, let closing = operatingHours.last?.upperBound {
                    let openingTime = park.clock(opening)
                    let closingTime = park.clock(closing)
                    HStack {
                        Text(openingTime).accessibilityLabel("Opens at \(openingTime)")
                        Spacer()
                        Text(closingTime).accessibilityLabel("Closes at \(closingTime)")
                    }
                    .padding(.horizontal, timelineTrackInset)
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(compact ? .primary : .secondary)
                }
            }
        }
        .padding(.horizontal, compact ? 12 : 14)
        .padding(.vertical, compact ? 8 : 10)

        if #available(iOS 26.0, *), compact, !reduceTransparency {
            let glassScheme: ColorScheme = aerial ? .dark : colorScheme
            card
                .shadow(color: (glassScheme == .dark ? Color.black : .white).opacity(0.65), radius: 1.5, y: 1)
                .glassEffect(.regular, in: shape)
                .environment(\.colorScheme, glassScheme)
        } else {
            card
                .background(compact && !reduceTransparency ? .thinMaterial : .regularMaterial, in: shape)
                .overlay { shape.strokeBorder(tint.opacity(0.26)).allowsHitTesting(false) }
        }
    }

    private var timelineTrack: some View {
        GeometryReader { geometry in
            let width = max(geometry.size.width - 2 * timelineTrackInset, 0)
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
        if let source = waitSnapshot(timelineData)?.source { return source.label }
        if selectedTime == nil { return String(localized: "Live waits") }
        return isForecast || preferForecast ? String(localized: "No forecast") : String(localized: "No observation")
    }

    private func waitSnapshot(_ data: ForecastMapData?) -> WaitSnapshot? {
        data?.snapshot(at: selectedTime, now: nowTick, preferForecast: preferForecast)
    }

    private func dataStatus(_ park: ForecastPark) -> String? {
        let data = store.data[park.id]
        if store.requests[park.id] != nil && data?.forecast == nil && !refreshing { return String(localized: "Loading waits and forecast…") }
        if data?.dayFailed == true { return String(localized: "Today’s recorded waits and forecast couldn’t load.") }
        if data?.forecastFailed == true { return String(localized: "The forecast couldn’t load. Pull down to refresh.") }
        if data?.liveFailed == true, selectedTime == nil { return String(localized: "The live feed couldn’t refresh.") }
        if data?.day?.state == "closed" { return String(localized: "The park has no scheduled hours today.") }
        if data?.day?.modelAvailable == false { return String(localized: "A forecast is unavailable for this park.") }
        if data?.day?.state == "waiting" { return String(localized: "The forecast will appear after the first recorded waits.") }
        return nil
    }

    private func attractions(_ park: ForecastPark) -> some View {
        let data = store.data[park.id]
        let rides = (data?.rides ?? []).filter { query.isEmpty || $0.name.localizedCaseInsensitiveContains(query) }
        let snapshot = waitSnapshot(data)
        return NavigationStack {
            List {
                Section(park.name) {
                    ForEach(rides) { ride in
                        NavigationLink {
                            detail(RideSelection(park: park, ride: ride))
                        } label: {
                            LabeledContent {
                                if let snapshot, let reading = snapshot.readings[ride.id] {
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
            }
            .overlay {
                if rides.isEmpty {
                    if store.requests[park.id] != nil, data?.rides.isEmpty != false {
                        ProgressView("Loading attractions")
                    } else if query.isEmpty {
                        ContentUnavailableView("Attractions unavailable", systemImage: "list.bullet")
                    } else {
                        ContentUnavailableView.search(text: query)
                    }
                }
            }
            .searchable(text: $query, prompt: "Find an attraction")
            .navigationTitle("Attractions")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { ToolbarItem(placement: .confirmationAction) { Button("Done") { attractionsPark = nil } } }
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

    private func forecastChart(_ selection: RideSelection, height: CGFloat = 235, popupWidth: CGFloat? = nil,
                               dismiss: (() -> Void)? = nil) -> some View {
        ForecastRideDetail(ride: selection.ride, park: selection.park, data: store.data[selection.park.id],
                           selectedTime: selectedTime, preferForecast: preferForecast, now: nowTick,
                           selectTime: inspectTime, chartHeight: height, popupWidth: popupWidth,
                           dismiss: dismiss, editPriority: dismiss == nil ? nil : {
            openRouteEditor(for: selection.park, section: .rides, ride: selection.ride)
        }, glassColorScheme: dismiss == nil ? nil : (aerial ? .dark : colorScheme))
    }

    private func showRideForecast(_ ride: ForecastRide, park: ForecastPark) {
        setMapPlanningMenu(false)
        forecastRide = RideSelection(park: park, ride: ride)
    }

    private func dismissForecastAfterMapTap(_ inspection: RideSelection) {
        Task { @MainActor in
            // A ride badge can handle the same tap as the map. Keep its replacement chart.
            await Task.yield()
            if forecastRide?.presentationID == inspection.presentationID { forecastRide = nil }
        }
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
        }
    }

    private func jumpToLive() {
        setMapPlanningMenu(false)
        now = Date()
        waitTimeSelection = nil
    }

    private func select(_ index: Int) {
        guard ticks.indices.contains(index) else { return }
        setMapPlanningMenu(false)
        waitTimeSelection = index == liveIndex && forecastRide == nil ? nil : WaitTimeSelection(timestamp: ticks[index])
    }

    private func inspectTime(_ time: Int) {
        guard let nearest = ticks.min(by: { abs($0 - time) < abs($1 - time) }) else { return }
        waitTimeSelection = WaitTimeSelection(timestamp: nearest)
    }

    private func parkBounds(_ parks: [ForecastPark]) -> MKMapRect {
        var bounds = MKMapRect.null
        for park in parks {
            var point = MKMapPoint(coordinate(park))
            if !bounds.isNull {
                let world = MKMapRect.world.width
                point.x -= ((point.x - bounds.midX) / world).rounded() * world
            }
            bounds = bounds.union(MKMapRect(origin: point, size: MKMapSize(width: 1, height: 1)))
        }
        return bounds
    }

    private func revealParks(_ parks: [ForecastPark]) {
        let frame = visibleMapFrame
        guard let lastCamera, !frame.isEmpty else { return }
        setMapPlanningMenu(false)
        let map = MKMapView(frame: CGRect(origin: .zero, size: mapSurfaceSize))
        let crop = mapCrop(of: frame, in: mapSurfaceFrame)
        let side = min(90, frame.width * 0.23)
        let bottom = mapExpanded ? min(expandedMapControlsHeight + 28, frame.height * 0.45) : 36
        map.setVisibleMapRect(parkBounds(parks), edgePadding: UIEdgeInsets(top: crop.top + 78, left: crop.left + side,
                                                                         bottom: crop.bottom + bottom, right: crop.right + side), animated: false)
        var camera = MapCamera(map.camera)
        camera.distance = max(parkSummaryDistance * 1.05, min(camera.distance, lastCamera.distance * 0.82))
        revealedParks = (Set(parks.map(\.id)), camera.distance * 1.2)
        moveMap(to: camera)
    }

    private func jump(to park: ForecastPark, animated: Bool = true) {
        setMapPlanningMenu(false)
        if forecastRide?.park.id != park.id { forecastRide = nil }
        if routePark != park.entityID { hideRoute() }
        focusedParkID = park.id
        revealedParks = nil
        viewport = nil
        moveMap(to: defaultCamera(park), animated: animated)
    }

    private func cameraChanged(_ context: MapCameraUpdateContext, positionedByUser: Bool) {
        lastCamera = context.camera
        guard cameraFlight == nil else { return }
        viewport = context.region
        if let revealedParks, context.camera.distance > revealedParks.maximumDistance {
            self.revealedParks = nil
        }
        guard positionedByUser, !showsParkSummaries, !showingRoute else { return }
        focusPark(near: context.camera.centerCoordinate)
    }

    private func focusPark(near center: CLLocationCoordinate2D) {
        let origin = MKMapPoint(center)
        if let nearest = store.parks.min(by: { MKMapPoint(coordinate($0)).distance(to: origin) < MKMapPoint(coordinate($1)).distance(to: origin) }),
           MKMapPoint(coordinate(nearest)).distance(to: origin) < 2_500, nearest.id != focusedParkID {
            focusedParkID = nearest.id
        }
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
                mapCamera = .camera(flight.destination)
                return
            }
            mapCamera = .camera(timeline.value(time: time))
            do { try await Task.sleep(for: .milliseconds(16)) } catch { return }
        }
    }

    private func setMapPosition(_ position: MapCameraPosition, animated: Bool) {
        cameraFlight = nil
        withAnimation(animated && !reduceMotion ? .easeInOut(duration: 0.7) : nil) {
            mapCamera = position
        }
    }

    private func defaultCamera(_ park: ForecastPark, initialSurfaceHeight: CGFloat? = nil) -> MapCamera {
        let height = initialSurfaceHeight ?? (mapExpanded ? previewMapHeight : mapSurfaceSize.height)
        let scale = max(1, height / previewMapHeight)
        return MapCamera(centerCoordinate: coordinate(park), distance: 1_650 * scale, heading: 0, pitch: aerial ? 26 : 0)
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
            return data?.dayFailed == true ? String(localized: "Hours unavailable") : String(localized: "Loading today’s hours…")
        }
        let hours = day.operatingHours
        guard !hours.isEmpty else { return String(localized: "Closed today") }
        return hours.map {
            String(localized: "\(park.clock($0.lowerBound))–\(park.clock($0.upperBound))")
        }.joined(separator: " · ")
    }
}

private struct MapPlanningButtonStyle: ButtonStyle {
    let tint: Color
    let overMap: Bool
    @Environment(\.accessibilityReduceTransparency) private var reduceTransparency

    func makeBody(configuration: Configuration) -> some View {
        let label = configuration.label
            .font(.subheadline.weight(.semibold))
            .foregroundStyle(.primary)
            .fixedSize(horizontal: !overMap, vertical: true)
            .padding(.horizontal, 12)
            .padding(.vertical, overMap ? 4 : 0)
            .frame(minWidth: 44, maxWidth: overMap ? nil : .infinity, minHeight: overMap ? 44 : 48)
            .contentShape(Capsule())

        if #available(iOS 26.0, *), overMap, !reduceTransparency {
            label.glassEffect(.regular.tint(tint.opacity(0.18)).interactive(), in: Capsule())
        } else {
            let backing = overMap && !reduceTransparency
                ? AnyShapeStyle(.thinMaterial) : AnyShapeStyle(Color(.secondarySystemGroupedBackground))
            label
                .background(tint.opacity(0.22), in: Capsule())
                .background(backing, in: Capsule())
                .overlay { Capsule().strokeBorder(tint.opacity(0.36)).allowsHitTesting(false) }
                .opacity(configuration.isPressed ? 0.72 : 1)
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

private struct MapAnnotationTapStyle: PrimitiveButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .contentShape(Rectangle())
            .simultaneousGesture(TapGesture().onEnded { configuration.trigger() })
            .accessibilityAddTraits(.isButton)
            .accessibilityAction { configuration.trigger() }
    }
}

private struct ForecastMapSurface<Content: View, Leading: View, Trailing: View, Picker: View, Dock: View, Popup: View>: UIViewControllerRepresentable {
    struct Placement: Equatable {
        let clipFrame: CGRect
        let cornerRadius: CGFloat
        let toolbarFrame: CGRect
        let topInset: CGFloat
        let rightToLeft: Bool
        let previewFooter: CGRect
        let expandedFooter: CGRect
        let popupAnchor: CGPoint
    }

    let content: Content
    let leadingControls: Leading
    let trailingControls: Trailing
    let parkPicker: Picker
    let dock: Dock
    let popup: Popup
    let placement: Placement
    let size: CGSize
    let dockHeight: CGFloat
    let popupSize: CGSize
    let expanded: Bool
    let duration: TimeInterval

    func makeUIViewController(context: Context) -> SurfaceController {
        SurfaceController(surface: self)
    }

    func updateUIViewController(_ controller: SurfaceController, context: Context) {
        controller.update(self, transaction: context.transaction)
    }

    final class SurfaceController: UIViewController {
        private let host: UIHostingController<Content>
        private let leadingHost: UIHostingController<Leading>
        private let trailingHost: UIHostingController<Trailing>
        private let pickerHost: UIHostingController<Picker>
        private let dockHost: UIHostingController<Dock>
        private let popupHost: UIHostingController<Popup>
        private let clipView = MapClipView()
        private let attributionOverlay = UIView()
        private weak var fadingAttribution: UIView?
        private let pickerClip = PickerClipView()
        private let dockClip = DockClipView()
        private let popupContainer = ForecastPopupContainer()
        private let initialSize: CGSize
        private var laidOutSize: CGSize = .zero
        private var placement: Placement
        private var expanded: Bool

        init(surface: ForecastMapSurface) {
            host = UIHostingController(rootView: surface.content)
            leadingHost = UIHostingController(rootView: surface.leadingControls)
            trailingHost = UIHostingController(rootView: surface.trailingControls)
            pickerHost = UIHostingController(rootView: surface.parkPicker)
            dockHost = UIHostingController(rootView: surface.dock)
            popupHost = UIHostingController(rootView: surface.popup)
            placement = surface.placement
            initialSize = surface.size
            expanded = surface.expanded
            super.init(nibName: nil, bundle: nil)
        }

        required init?(coder: NSCoder) { fatalError("init(coder:) has not been implemented") }

        override func viewDidLoad() {
            super.viewDidLoad()
            view.backgroundColor = .clear
            clipView.clipsToBounds = true
            clipView.layer.cornerCurve = .continuous
            view.addSubview(clipView)
            // Give the native map its full bounds before the hosting view first lays out.
            host.view.frame = CGRect(origin: .zero, size: initialSize)
            attach(host, to: clipView)
            clipView.mapHost = host.view
            attributionOverlay.isUserInteractionEnabled = false
            attributionOverlay.accessibilityElementsHidden = true
            clipView.addSubview(attributionOverlay)
            dockClip.clipsToBounds = true
            clipView.addSubview(dockClip)
            attach(dockHost, to: dockClip)
            pickerClip.clipsToBounds = true
            clipView.addSubview(pickerClip)
            attach(pickerHost, to: pickerClip)
            attach(leadingHost, to: clipView)
            attach(trailingHost, to: clipView)
            clipView.addSubview(popupContainer)
            attach(popupHost, to: popupContainer)
            popupHost.view.layer.anchorPoint = CGPoint(x: 0.5, y: 1)
        }

        override func viewDidLayoutSubviews() {
            super.viewDidLayoutSubviews()
            let size = view.bounds.size
            guard !view.bounds.isEmpty, size != laidOutSize else { return }
            laidOutSize = size
            UIView.performWithoutAnimation {
                host.view.bounds.size = size
                dockHost.view.bounds.size = size
                popupContainer.bounds.size = size
                popupHost.view.bounds.size = popupContainer.bounds.size
                popupHost.view.layer.position = popupContainer.bottomCenter
                sizeToolbar()
                applyPlacement()
            }
        }

        func update(_ surface: ForecastMapSurface, transaction: Transaction) {
            let placement = surface.placement
            let dockHeight = surface.dockHeight
            let expanded = surface.expanded
            let resizing = expanded != self.expanded
            let animatedResize = resizing && surface.duration > 0
            let footers = animatedResize ? snapshotAttribution(expanding: expanded, placement: placement) : nil
            let outgoingPopupSize = animatedResize ? presentedPopupSize : .zero
            if resizing && !animatedResize {
                attributionOverlay.subviews.forEach { $0.removeFromSuperview() }
            }

            withTransaction(transaction) {
                host.rootView = surface.content
                leadingHost.rootView = surface.leadingControls
                trailingHost.rootView = surface.trailingControls
                pickerHost.rootView = surface.parkPicker
                dockHost.rootView = surface.dock
                popupHost.rootView = surface.popup
            }
            let dockHeightChanged = dockClip.interactiveHeight != dockHeight
            dockClip.interactiveHeight = dockHeight
            dockClip.isUserInteractionEnabled = expanded
            dockClip.accessibilityElementsHidden = !expanded
            pickerClip.isUserInteractionEnabled = expanded
            pickerClip.accessibilityElementsHidden = !expanded
            popupContainer.interactiveSize = resizing
                ? preparePopupResize(from: outgoingPopupSize, to: surface.popupSize)
                : surface.popupSize
            let toolbarChanged = resizing || placement.rightToLeft != self.placement.rightToLeft
            self.expanded = expanded
            guard resizing || placement != self.placement || (!expanded && dockHeightChanged) else { return }
            self.placement = placement
            if toolbarChanged {
                UIView.performWithoutAnimation { sizeToolbar() }
            }
            if animatedResize {
                UIView.animate(withDuration: surface.duration, delay: 0,
                               options: [.beginFromCurrentState, .curveEaseInOut, .allowUserInteraction]) {
                    self.applyPlacement()
                    footers?.fading?.alpha = 0
                    self.popupHost.view.transform = .identity
                } completion: { _ in
                    footers?.fading?.removeFromSuperview()
                    footers?.fixed?.removeFromSuperview()
                }
            } else {
                UIView.performWithoutAnimation { applyPlacement() }
            }
        }

        private var presentedPopupSize: CGSize {
            let contentSize = popupContainer.interactiveSize
            let scale = popupHost.view.layer.presentation()?.affineTransform() ?? .identity
            return CGSize(width: contentSize.width * scale.a, height: contentSize.height * scale.d)
        }

        private func preparePopupResize(from start: CGSize, to popupSize: CGSize) -> CGSize {
            guard let popupView = popupHost.viewIfLoaded else { return popupSize }
            var destination = popupSize
            UIView.performWithoutAnimation {
                popupView.layer.removeAllAnimations()
                popupView.transform = .identity
                guard start.width > 0, start.height > 0, popupSize.width > 0 else { return }

                // The chart lays out once at its destination size. The map animation scales that layer from its current size.
                let height = popupHost.sizeThatFits(in: CGSize(width: popupContainer.bounds.width, height: 0)).height
                guard height > 0 else { return }
                destination.height = height
                popupView.layoutIfNeeded()
                popupView.transform = CGAffineTransform(scaleX: start.width / destination.width,
                                                       y: start.height / destination.height)
            }
            return destination
        }

        private func snapshotAttribution(expanding: Bool, placement: Placement) -> (fading: UIView?, fixed: UIView?)? {
            guard host.viewIfLoaded?.window != nil else { return nil }
            view.layoutIfNeeded()
            host.view.layoutIfNeeded()
            let previewFooter = expanding ? self.placement.previewFooter.intersection(self.placement.clipFrame)
                : placement.previewFooter
            let expandedFooter = self.placement.expandedFooter

            // Preserve the outgoing native footer while MapKit lays out the destination footer.
            // On collapse, fade the uncovered preview area away to reveal its native attribution beneath it.
            let fading = snapshotFooter(previewFooter)
            let fixed = expanding || previewFooter.intersects(expandedFooter) ? nil : snapshotFooter(expandedFooter)
            let previousOpacity = fadingAttribution?.layer.presentation()?.opacity ?? 0
            attributionOverlay.subviews.forEach { $0.removeFromSuperview() }
            if let fixed { attributionOverlay.addSubview(fixed) }
            if let fading {
                fading.alpha = 1 - CGFloat(previousOpacity)
                attributionOverlay.addSubview(fading)
            }
            fadingAttribution = fading
            return (fading, fixed)
        }

        private func snapshotFooter(_ frame: CGRect) -> UIView? {
            let frame = frame.intersection(host.view.bounds)
            guard !frame.isEmpty, let snapshot = host.view.resizableSnapshotView(
                from: frame, afterScreenUpdates: false, withCapInsets: .zero
            ) else { return nil }
            snapshot.frame = frame
            return snapshot
        }

        private func attach<V: View>(_ controller: UIHostingController<V>, to container: UIView) {
            controller.safeAreaRegions = []
            addChild(controller)
            controller.view.backgroundColor = .clear
            container.addSubview(controller.view)
            controller.didMove(toParent: self)
        }

        private func sizeToolbar() {
            let leadingX: CGFloat = placement.rightToLeft ? 1 : 0
            leadingHost.view.layer.anchorPoint = CGPoint(x: leadingX, y: 0)
            trailingHost.view.layer.anchorPoint = CGPoint(x: 1 - leadingX, y: 0)
            pickerHost.view.layer.anchorPoint = CGPoint(x: leadingX, y: 0)
            leadingHost.view.bounds.size = leadingHost.sizeThatFits(in: view.bounds.size)
            trailingHost.view.bounds.size = trailingHost.sizeThatFits(in: view.bounds.size)
            pickerHost.view.bounds.size = pickerHost.sizeThatFits(in: view.bounds.size)
        }

        private func applyPlacement() {
            let clip = placement.clipFrame
            clipView.frame = clip
            clipView.layer.cornerRadius = placement.cornerRadius
            // Counter the clip's movement so the map stays centered on the screen.
            host.view.center = CGPoint(x: view.bounds.midX - clip.minX, y: view.bounds.midY - clip.minY)
            attributionOverlay.frame = CGRect(x: -clip.minX, y: -clip.minY,
                                              width: view.bounds.width, height: view.bounds.height)
            popupContainer.center = CGPoint(x: placement.popupAnchor.x - clip.minX,
                                            y: placement.popupAnchor.y - view.bounds.midY - clip.minY)

            let toolbar = placement.toolbarFrame
            let toolbarInset: CGFloat = 10
            let toolbarTop = placement.topInset + toolbarInset
            let left = toolbar.minX - clip.minX + toolbarInset
            let right = toolbar.maxX - clip.minX - toolbarInset
            let top = toolbar.minY - clip.minY + (expanded ? toolbarTop : toolbarInset)
            leadingHost.view.layer.position = CGPoint(x: placement.rightToLeft ? right : left, y: top)
            trailingHost.view.layer.position = CGPoint(x: placement.rightToLeft ? left : right, y: top)

            // The picker and dock stay at their full-screen positions as the map window reveals them.
            let screen = view.bounds
            let pickerInset = toolbarInset + leadingHost.view.bounds.width + mapToolbarSpacing
            let pickerX = placement.rightToLeft ? screen.width - pickerInset : pickerInset
            pickerClip.frame = CGRect(x: -clip.minX, y: -clip.minY,
                                      width: screen.width, height: expanded ? screen.height : 0)
            pickerHost.view.layer.position = CGPoint(x: pickerX, y: toolbarTop)

            // Start the dock's reveal above its contents so the top clip edge never sweeps over the route panel.
            let dockRevealStart = max(screen.minY, min(clip.maxY, screen.maxY - dockClip.interactiveHeight - 12))
            let dockTop = expanded ? screen.minY : dockRevealStart
            let dockBottom = expanded ? screen.maxY : dockRevealStart
            dockClip.frame = CGRect(x: -clip.minX, y: dockTop - clip.minY,
                                    width: screen.width, height: dockBottom - dockTop)
            dockHost.view.center = CGPoint(x: screen.midX, y: screen.midY - dockTop)
        }

        private final class MapClipView: UIView {
            weak var mapHost: UIView?
            private weak var nativeMap: MKMapView?

            override func hitTest(_ point: CGPoint, with event: UIEvent?) -> UIView? {
                let hit = super.hitTest(point, with: event)
                guard let mapHost, hit === mapHost else { return hit }

                // The hosting view receives touches in the inset margins. Pass them
                // through to the native map when they are inside the rounded window.
                if nativeMap?.isDescendant(of: mapHost) != true {
                    nativeMap = findMap(in: mapHost)
                }
                guard let nativeMap else { return hit }
                return nativeMap.hitTest(convert(point, to: nativeMap), with: event) ?? hit
            }

            private func findMap(in view: UIView) -> MKMapView? {
                if let map = view as? MKMapView { return map }
                return view.subviews.lazy.compactMap { self.findMap(in: $0) }.first
            }
        }

        private final class PickerClipView: UIView {
            override func hitTest(_ point: CGPoint, with event: UIEvent?) -> UIView? {
                let hit = super.hitTest(point, with: event)
                return hit === self ? nil : hit
            }
        }

        private final class DockClipView: UIView {
            var interactiveHeight: CGFloat = 0

            override func point(inside point: CGPoint, with event: UIEvent?) -> Bool {
                point.y >= bounds.maxY - interactiveHeight && super.point(inside: point, with: event)
            }
        }

        private final class ForecastPopupContainer: UIView {
            var interactiveSize: CGSize = .zero
            var bottomCenter: CGPoint { CGPoint(x: bounds.midX, y: bounds.maxY) }

            override func point(inside point: CGPoint, with event: UIEvent?) -> Bool {
                CGRect(x: bounds.midX - interactiveSize.width / 2, y: bounds.maxY - interactiveSize.height,
                       width: interactiveSize.width, height: interactiveSize.height).contains(point)
            }
        }
    }
}

private struct ForecastMapGestureObserver: UIViewRepresentable {
    let onTap: (() -> Void)?
    let onMovement: (() -> Void)?

    func makeUIView(context: Context) -> ObserverView { ObserverView() }

    func updateUIView(_ view: ObserverView, context: Context) {
        view.onTap = onTap
        view.onMovement = onMovement
    }

    final class ObserverView: UIView, UIGestureRecognizerDelegate {
        var onTap: (() -> Void)?
        var onMovement: (() -> Void)? {
            didSet { if onMovement == nil { stopObservingMovement() } }
        }
        private var dismissOnTap: (() -> Void)?
        private weak var observedWindow: UIWindow?
        private lazy var singleTap = UITapGestureRecognizer(target: self, action: #selector(didTap))
        private let observedMovements = NSHashTable<UIGestureRecognizer>.weakObjects()

        init() {
            super.init(frame: .zero)
            isUserInteractionEnabled = false
            singleTap.delegate = self
            singleTap.cancelsTouchesInView = false
            singleTap.delaysTouchesEnded = false
        }

        required init?(coder: NSCoder) { fatalError("init(coder:) has not been implemented") }

        override func didMoveToWindow() {
            super.didMoveToWindow()
            guard observedWindow !== window else { return }
            // Observe map gestures without putting a hit-testing layer over MapKit.
            observedWindow?.removeGestureRecognizer(singleTap)
            window?.addGestureRecognizer(singleTap)
            observedWindow = window
            dismissOnTap = nil
            stopObservingMovement()
        }

        func gestureRecognizer(_ gestureRecognizer: UIGestureRecognizer, shouldReceive touch: UITouch) -> Bool {
            guard onTap != nil || onMovement != nil, bounds.contains(touch.location(in: self)) else { return false }
            var touchedView = touch.view
            while let view = touchedView, !(view is MKMapView) { touchedView = view.superview }
            guard let map = touchedView else { return false }
            if onMovement != nil {
                observeMovement(for: touch, in: map)
            }
            // Remember which chart was visible before a map annotation handles this tap.
            dismissOnTap = onTap
            return onTap != nil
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

        private func observeMovement(for touch: UITouch, in map: UIView) {
            // Only subscribe to MapKit gestures receiving a fresh touch. Camera
            // updates can continue long after the initiating gesture has ended.
            for gesture in touch.gestureRecognizers ?? [] where gesture.state == .possible {
                guard gesture.view?.isDescendant(of: map) == true, !observedMovements.contains(gesture) else { continue }
                switch gesture {
                case is UIPanGestureRecognizer, is UIPinchGestureRecognizer, is UIRotationGestureRecognizer:
                    break
                case let tap as UITapGestureRecognizer where tap.numberOfTapsRequired > 1 || tap.numberOfTouchesRequired > 1:
                    break
                default:
                    continue
                }
                gesture.addTarget(self, action: #selector(didMoveMap(_:)))
                observedMovements.add(gesture)
            }
        }

        private func stopObservingMovement() {
            for gesture in observedMovements.allObjects {
                gesture.removeTarget(self, action: #selector(didMoveMap(_:)))
            }
            observedMovements.removeAllObjects()
        }

        @objc private func didMoveMap(_ gesture: UIGestureRecognizer) {
            if gesture.state == .began || (gesture is UITapGestureRecognizer && gesture.state == .recognized) {
                onMovement?()
            }
        }
    }
}

private struct TimelineScrubber: UIViewRepresentable {
    let index: Int
    let lastIndex: Int
    let liveIndex: Int
    let compact: Bool
    let spokenValue: String
    let onChange: (Int) -> Void

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeUIView(context: Context) -> FiveMinuteSlider {
        let slider = FiveMinuteSlider()
        slider.accessibilityLabel = String(localized: "Operating day timeline")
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
        if !slider.isTracking && slider.value != Float(index) { slider.value = Float(index) }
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
