import CoreLocation
import MapKit
import SwiftUI
import UIKit

struct ForecastsView: View {
    let isVisible: Bool
    @Environment(\.scenePhase) private var scenePhase

    private struct RideSelection: Identifiable {
        let park: ForecastPark
        let ride: ForecastRide
        var id: String { "\(park.id)/\(ride.id)" }
    }

    private struct ParkPins: Identifiable {
        let park: ForecastPark
        let snapshot: WaitSnapshot?
        let rides: [ForecastRide]
        var id: String { park.id }
    }

    @AppStorage("omniqueue.forecast.park") private var focusedParkID = "disneyland"
    @Namespace private var mapTransition
    @State private var store = ForecastMapStore()
    @State private var location = ForecastMapLocation()
    @State private var centerWhenLocated = false
    @State private var previewCamera: MapCameraPosition = .automatic
    @State private var expandedCamera: MapCameraPosition = .automatic
    @State private var lastCamera: MapCamera?
    @State private var viewport: MKCoordinateRegion?
    @State private var showsParkSummaries = false
    @State private var mapExpanded = false
    @State private var aerial = true
    @State private var refreshing = false
    @State private var now = Date()
    @State private var selectedTime: Int?
    @State private var playing = false
    @State private var expandedRide: RideSelection?
    @State private var showsRides = false
    @State private var query = ""

    private var focus: ForecastPark? { store.parks.first { $0.id == focusedParkID } ?? store.parks.first }
    private var focusedData: ForecastMapData? { focus.flatMap { store.data[$0.id] } }
    private var ticks: [Int] { focusedData?.day?.timeline ?? [] }
    private var nowTick: Int { Int(now.timeIntervalSince1970) / 300 * 300 }
    private var liveIndex: Int { ticks.lastIndex(where: { $0 <= nowTick }) ?? 0 }
    private var index: Int { selectedTime.flatMap { ticks.firstIndex(of: $0) } ?? liveIndex }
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
        NavigationStack {
            Group {
                if let focus {
                    ScrollView {
                        VStack(alignment: .leading, spacing: 14) {
                            parkHeader(focus)
                            mapPreview(focus)
                            waitsPanel(focus)
                            Link("Wait data from ThemeParks.wiki", destination: AppLinks.themeParksWiki)
                                .font(.footnote)
                        }
                        .padding(16)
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
            .navigationTitle("Forecasts")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    if !store.parks.isEmpty { jumpMenu() }
                }
            }
            .sheet(isPresented: $showsRides, onDismiss: { query = "" }) {
                if let focus { attractions(focus) }
            }
            .fullScreenCover(isPresented: $mapExpanded, onDismiss: restorePreviewCamera) {
                expandedMap
            }
        }
        .task { await initialize() }
        .task(id: visibleParks.map(\.id)) { await store.load(visibleParks.map(\.id)) }
        .task(id: playing) { await play() }
        .task {
            while !Task.isCancelled {
                do { try await Task.sleep(for: .seconds(30)) } catch { break }
                now = Date()
            }
        }
        .onChange(of: ticks) { _, values in
            guard let selectedTime, !values.contains(selectedTime) else { return }
            playing = false
            self.selectedTime = nil
        }
        .onChange(of: scenePhase) { _, phase in
            if phase == .active {
                now = Date()
                if store.requests.isEmpty { Task { await store.load(visibleParks.map(\.id)) } }
            }
        }
        .onChange(of: isVisible && scenePhase == .active, initial: true) { _, visible in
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

    private var pageBackground: some View {
        Color(.systemGroupedBackground)
            .overlay(alignment: .top) {
                LinearGradient(colors: [Color.accentColor.opacity(0.15), .clear], startPoint: .top, endPoint: .bottom)
                    .frame(height: 270)
            }
    }

    private func parkHeader(_ park: ForecastPark) -> some View {
        HStack(alignment: .center, spacing: 10) {
            VStack(alignment: .leading, spacing: 5) {
                Text(park.name)
                    .font(.system(.title, design: .serif).weight(.semibold))
                    .accessibilityAddTraits(.isHeader)
                Text(todayLabel(park))
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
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

    private func jumpMenu(overMap: Bool = false) -> some View {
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
            if overMap { control("Jump to a park", icon: "mappin.and.ellipse") }
            else { Label("Jump to a park", systemImage: "mappin.and.ellipse") }
        }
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
                .sheet(item: $expandedRide) { ride in detailSheet(ride) { expandedRide = nil } }
            if #available(iOS 18.0, *) {
                expanded.navigationTransition(.zoom(sourceID: "park-map", in: mapTransition))
            } else {
                expanded
            }
        }
    }

    private func map(_ park: ForecastPark, expanded: Bool, camera: Binding<MapCameraPosition>) -> some View {
        let pins = (showsParkSummaries ? store.parks : visibleParks).map { item in
            let data = store.data[item.id]
            return ParkPins(park: item, snapshot: data?.snapshot(at: selectedTime, now: nowTick), rides: data?.rides ?? [])
        }
        // Constrain MapKit to the card's actual size. Its intrinsic width can
        // otherwise extend under the rounded clipping and cut off attribution.
        return GeometryReader { geometry in
            if expanded {
                mapTiles(pins, expanded: true, camera: camera)
                    .frame(width: geometry.size.width, height: geometry.size.height)
            } else {
                mapTiles(pins, expanded: false, camera: camera)
                    .frame(width: geometry.size.width, height: geometry.size.height)
                    .overlay(alignment: .top) {
                        // Use the same immediate button action as the expand
                        // control. Leave the native attribution strip uncovered
                        // so its Legal link receives touches directly.
                        Button { expandMap(park) } label: {
                            Color.clear
                                .frame(height: max(0, geometry.size.height - 44))
                                .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel("Expand park map")
                    }
            }
        }
        .overlay(alignment: .top) {
            HStack(spacing: 8) {
                Button { aerial.toggle() } label: {
                    control(aerial ? "Street map" : "Aerial map", icon: aerial ? "map" : "globe.americas")
                }
                locationMenu(park)
                if expanded { jumpMenu(overMap: true) }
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
        .safeAreaInset(edge: .bottom, spacing: 0) {
            if expanded {
                timelineCard(park, compact: true)
                    .frame(maxWidth: 440)
                    .padding(.horizontal, 12)
                    .padding(.bottom, 10)
            }
        }
    }

    private func expandMap(_ park: ForecastPark) {
        guard !mapExpanded else { return }
        expandedCamera = .camera(lastCamera ?? defaultCamera(park))
        mapExpanded = true
    }

    private func mapTiles(_ pins: [ParkPins], expanded: Bool, camera: Binding<MapCameraPosition>) -> some View {
        // A preview tap opens the map immediately, without competing with
        // MapKit's double-tap zoom recognizer. Pan/zoom/rotate in full screen.
        Map(position: camera, interactionModes: expanded ? .all : []) {
            if location.authorized, let fix = location.fix {
                Annotation("Your location", coordinate: fix.coordinate) {
                    ForecastLocationMarker(location: location)
                }
                .annotationTitles(.hidden)
            }
            ForEach(pins) { group in
                if showsParkSummaries || group.rides.isEmpty {
                    Annotation(group.park.name, coordinate: coordinate(group.park)) {
                        Button { jump(to: group.park) } label: { parkPin(group) }
                            .buttonStyle(.plain)
                            .allowsHitTesting(expanded)
                            .accessibilityHidden(!expanded)
                    }
                } else if let snapshot = group.snapshot {
                    ForEach(group.rides) { ride in
                        if let point = ride.coordinate, let reading = snapshot.readings[ride.id], reading.isComparable {
                            Annotation(ride.name, coordinate: CLLocationCoordinate2D(latitude: point.latitude, longitude: point.longitude)) {
                                Button {
                                    playing = false
                                    let selection = RideSelection(park: group.park, ride: ride)
                                    expandedRide = selection
                                } label: {
                                    WaitBadge(reading: reading, source: snapshot.source, compact: true)
                                        .frame(minHeight: 44)
                                }
                                .buttonStyle(.plain)
                                .allowsHitTesting(expanded)
                                .accessibilityHidden(!expanded)
                                .accessibilityLabel("\(ride.name), \(reading.label), \(snapshot.source.rawValue)")
                            }
                        }
                    }
                }
            }
        }
        .mapControls { }
        .mapStyle(aerial ? .imagery(elevation: .realistic) : .standard(elevation: .flat))
        .onMapCameraChange(frequency: .continuous) { context in
            if mapExpanded == expanded, location.authorized, location.mapHeading != context.camera.heading {
                location.mapHeading = context.camera.heading
            }
        }
        .onMapCameraChange(frequency: .onEnd) { context in
            if mapExpanded == expanded { cameraChanged(context) }
        }
        .accessibilityLabel("Park wait map")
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

    private func control(_ title: String, icon: String) -> some View {
        Label(title, systemImage: icon)
            .labelStyle(.iconOnly)
            .font(.system(size: 17, weight: .semibold))
            .foregroundStyle(.primary)
            .frame(width: 44, height: 44)
            .background(.regularMaterial, in: Circle())
            .accessibilityLabel(title)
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

    private func timelineCard(_ park: ForecastPark, compact: Bool) -> some View {
        let tint: Color = isForecast ? .indigo : .accentColor
        return VStack(alignment: .leading, spacing: compact ? 2 : 6) {
            HStack(alignment: .center, spacing: 10) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(park.clock(highlightedTime))
                        .font(.system(compact ? .title3 : .title2, design: .rounded).weight(.semibold).monospacedDigit())
                    Text(compact ? park.name : "Park time")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
                Spacer(minLength: 0)
                Text(timelineLabel)
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(tint)
                    .multilineTextAlignment(.trailing)
                if selectedTime != nil {
                    Button { jumpToLive() } label: {
                        if compact { Image(systemName: "dot.radiowaves.left.and.right") }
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
                            .frame(width: 36, height: 36)
                            .background(tint.opacity(0.12), in: Circle())
                            .frame(minWidth: 44, minHeight: 44)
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
                if !compact, let first = ticks.first, let last = ticks.last {
                    HStack {
                        Text(park.clock(first))
                        Spacer()
                        Text(park.clock(last))
                    }
                    .padding(.leading, 52)
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.secondary)
                    .accessibilityHidden(true)
                }
            }
        }
        .padding(compact ? 12 : 14)
        .background(.regularMaterial, in: .rect(cornerRadius: 18))
        .overlay {
            RoundedRectangle(cornerRadius: 18).strokeBorder(tint.opacity(0.26)).allowsHitTesting(false)
        }
    }

    private var timelineTrack: some View {
        GeometryReader { geometry in
            let width = max(geometry.size.width - 12, 0)
            let split = CGFloat(liveIndex) / CGFloat(max(ticks.count - 1, 1))
            let futureColor = Color.indigo.opacity(focusedData?.forecast == nil ? 0.20 : 0.58)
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
        if let source = focusedSnapshot?.source { return source.rawValue }
        if selectedTime == nil { return "Live waits" }
        return isForecast ? "No forecast" : "No observation"
    }

    private func dataStatus(_ park: ForecastPark) -> String? {
        if store.requests[park.id] != nil && focusedData?.forecast == nil && !refreshing { return "Loading waits and forecast…" }
        if focusedData?.dayFailed == true { return "Today’s recorded waits and forecast couldn’t load." }
        if focusedData?.forecastFailed == true { return "The forecast couldn’t load. Pull down to refresh." }
        if focusedData?.liveFailed == true, selectedTime == nil { return "The live feed couldn’t refresh." }
        if focusedData?.day?.state == "closed" { return "The park has no scheduled hours today." }
        if focusedData?.day?.modelAvailable == false { return "A forecast is unavailable for this park." }
        if focusedData?.day?.state == "waiting" { return "The forecast will appear after the first recorded waits." }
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
        ForecastRideDetail(ride: selection.ride, park: selection.park, data: store.data[selection.park.id],
                           selectedTime: selectedTime, now: nowTick)
    }

    private func detailSheet(_ selection: RideSelection, dismiss: @escaping () -> Void) -> some View {
        NavigationStack {
            detail(selection)
                .toolbar { ToolbarItem(placement: .confirmationAction) { Button("Done", action: dismiss) } }
        }
    }

    private func initialize() async {
        await store.loadParks()
        if lastCamera == nil, let focus { jump(to: focus) }
    }

    private func refresh() async {
        guard !refreshing else { return }
        refreshing = true
        defer { refreshing = false }
        async let minimum: Void? = try? Task.sleep(for: .milliseconds(400))
        await store.load(visibleParks.map(\.id), force: true)
        _ = await minimum
        now = Date()
    }

    private func jumpToLive() {
        playing = false
        now = Date()
        selectedTime = nil
    }

    private func select(_ index: Int) {
        guard ticks.indices.contains(index) else { return }
        selectedTime = index == liveIndex ? nil : ticks[index]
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

    private func jump(to park: ForecastPark) {
        if focusedParkID != park.id { playing = false }
        focusedParkID = park.id
        viewport = nil
        showsParkSummaries = false
        let camera = defaultCamera(park)
        lastCamera = camera
        if mapExpanded { expandedCamera = .camera(camera) }
        else { previewCamera = .camera(camera) }
    }

    private func cameraChanged(_ context: MapCameraUpdateContext) {
        lastCamera = context.camera
        viewport = context.region
        showsParkSummaries = context.camera.distance > 22_000
        guard !showsParkSummaries else { return }
        let center = context.camera.centerCoordinate
        let origin = MKMapPoint(center)
        if let nearest = store.parks.min(by: { MKMapPoint(coordinate($0)).distance(to: origin) < MKMapPoint(coordinate($1)).distance(to: origin) }),
           MKMapPoint(coordinate(nearest)).distance(to: origin) < 2_500, nearest.id != focusedParkID {
            focusedParkID = nearest.id
            playing = false
        }
    }

    private func restorePreviewCamera() {
        guard let park = focus else { return }
        previewCamera = .camera(lastCamera ?? defaultCamera(park))
    }

    private func centerMap(on fix: CLLocation) {
        let camera = MapCamera(centerCoordinate: fix.coordinate, distance: 1_250,
                               heading: lastCamera?.heading ?? 0, pitch: lastCamera?.pitch ?? 0)
        lastCamera = camera
        if mapExpanded { expandedCamera = .camera(camera) }
        else { previewCamera = .camera(camera) }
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

    private func todayLabel(_ park: ForecastPark) -> String {
        var style = Date.FormatStyle(date: .abbreviated, time: .omitted, timeZone: park.timeZone)
        style.calendar.timeZone = park.timeZone
        let format = DateFormatter()
        format.locale = Locale(identifier: "en_US_POSIX")
        format.timeZone = park.timeZone
        format.dateFormat = "yyyy-MM-dd"
        let dayKey = focusedData?.day?.date
        let date = dayKey.flatMap { format.date(from: $0) } ?? now
        return "Today · \(date.formatted(style))"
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
