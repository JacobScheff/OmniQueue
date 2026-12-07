import Foundation
import Observation

enum WaitSource {
    case live, recorded, interpolated, forecast

    var label: String {
        switch self {
        case .live: String(localized: "Live")
        case .recorded: String(localized: "Recorded")
        case .interpolated: String(localized: "Interpolated")
        case .forecast: String(localized: "Forecast")
        }
    }

    var isForecast: Bool { self == .forecast }
}

struct WaitSnapshot {
    let source: WaitSource
    let readings: [String: ForecastReading]

    init(source: WaitSource, readings: [String: ForecastReading]) {
        self.source = source
        self.readings = readings
    }

    init(frame: ForecastFrame, source: WaitSource) {
        self.init(source: source, readings: Dictionary(frame.rides.map { ($0.id, $0) }, uniquingKeysWith: { first, _ in first }))
    }

    var averageMinutes: Int? {
        let waits = readings.values.compactMap { $0.wait?.chartMinutes }
        guard !waits.isEmpty else { return nil }
        return Int((Double(waits.reduce(0, +)) / Double(waits.count)).rounded())
    }
}

struct ForecastMapData {
    var live: ForecastLiveWaits?
    private(set) var day: ForecastDay?
    var etag: String?
    private(set) var forecast: WaitForecast?
    private(set) var forecastRevision = UUID()
    var loadedAt: Date?
    var liveFailed = false
    var dayFailed = false
    var forecastFailed = false

    private var observations: [Int: WaitSnapshot] = [:]
    private var predictions: [Int: WaitSnapshot] = [:]
    private(set) var rides: [ForecastRide] = []

    func mapRides(showExtraAttractions: Bool) -> [ForecastRide] {
        showExtraAttractions ? rides : rides.filter { !MapExtraAttractions.contains($0) }
    }

    mutating func updateLive(_ waits: ForecastLiveWaits) {
        live = waits
        updateRides()
    }

    mutating func updateDay(_ value: ForecastDay, etag: String?) {
        if day?.date != value.date || day?.defaultStart != value.defaultStart { updateForecast(nil) }
        day = value
        self.etag = etag
        observations = Dictionary(value.snapshots.map { frame in
            (frame.timestamp, WaitSnapshot(frame: frame, source: frame.source == "interpolated" ? .interpolated : .recorded))
        }, uniquingKeysWith: { first, _ in first })
        updateRides()
    }

    mutating func updateForecast(_ value: WaitForecast?) {
        guard forecast != value else { return }
        forecast = value
        forecastRevision = UUID()
        predictions = Dictionary((value?.snapshots ?? []).map { ($0.timestamp, WaitSnapshot(frame: $0, source: .forecast)) },
                                 uniquingKeysWith: { first, _ in first })
    }

    func snapshot(at timestamp: Int?, now: Int, preferForecast: Bool = false) -> WaitSnapshot? {
        guard let timestamp else {
            if let live { return WaitSnapshot(source: .live, readings: live.readings) }
            return day?.latestObservation.flatMap { observations[$0] }
        }
        if preferForecast, let prediction = predictions[timestamp] { return prediction }
        return timestamp <= now ? observations[timestamp] : predictions[timestamp]
    }

    func rideReading(_ rideID: String, at timestamp: Int?, now: Int,
                     preferForecast: Bool = false) -> (reading: ForecastReading, source: WaitSource)? {
        if let snapshot = snapshot(at: timestamp, now: now, preferForecast: preferForecast),
           let reading = snapshot.readings[rideID], reading.isComparable {
            return (reading, snapshot.source)
        }
        if timestamp == now, let reading = live?.readings[rideID], reading.isComparable {
            return (reading, .live)
        }
        if let reading = predictions[timestamp ?? now]?.readings[rideID], reading.isComparable {
            return (reading, .forecast)
        }
        return nil
    }

    private mutating func updateRides() {
        var merged = Dictionary((day?.rides ?? []).map { ($0.id, $0) }, uniquingKeysWith: { first, _ in first })
        for ride in live?.rides ?? [] where merged[ride.id]?.coordinate == nil { merged[ride.id] = ride }
        rides = merged.values.sorted {
            let order = $0.name.localizedStandardCompare($1.name)
            return order == .orderedSame ? $0.id < $1.id : order == .orderedAscending
        }
    }
}

@MainActor
@Observable
final class ForecastMapStore {
    private let client = ForecastClient()
    private(set) var parks: [ForecastPark] = []
    private(set) var data: [String: ForecastMapData] = [:]
    private(set) var loadingParks = false
    private(set) var parksError: String?
    private(set) var requests: [String: UUID] = [:]

    func loadParks() async {
        guard parks.isEmpty, !loadingParks else { return }
        loadingParks = true
        parksError = nil
        defer { loadingParks = false }
        do {
            let options = try await client.parks()
            guard !Task.isCancelled else { return }
            parks = options
            if parks.isEmpty { parksError = String(localized: "No parks were returned. Try again shortly.") }
        } catch is DecodingError {
            if !Task.isCancelled { parksError = String(localized: "Park data couldn’t load. Try again shortly.") }
        } catch {
            if !Task.isCancelled { parksError = error.localizedDescription }
        }
    }

    func load(_ parkIDs: [String], force: Bool = false) async {
        var pending = parkIDs.compactMap { id in parks.first { $0.id == id } }.makeIterator()
        await withTaskGroup(of: Void.self) { group in
            for _ in 0..<3 {
                guard let park = pending.next() else { break }
                group.addTask { await self.load(park, force: force) }
            }
            while await group.next() != nil {
                guard !Task.isCancelled, let park = pending.next() else { continue }
                group.addTask { await self.load(park, force: force) }
            }
        }
    }

    private func load(_ park: ForecastPark, force: Bool) async {
        var value = data[park.id] ?? ForecastMapData()
        if !force, let loadedAt = value.loadedAt, Date().timeIntervalSince(loadedAt) < 60 { return }

        let requestID = UUID()
        requests[park.id] = requestID
        defer { if requests[park.id] == requestID { requests.removeValue(forKey: park.id) } }

        let etag = value.etag
        async let live = try? client.liveWaits(park: park)
        async let day = Self.fetchDay(client, for: park.id, etag: etag)

        let liveResult = await live
        guard requests[park.id] == requestID, !Task.isCancelled else { return }
        value.liveFailed = liveResult == nil
        if let liveResult { value.updateLive(liveResult) }
        data[park.id] = value

        switch await day {
        case .success(let update):
            value.dayFailed = false
            if let (newDay, etag) = update { value.updateDay(newDay, etag: etag) }
        case .failure:
            value.dayFailed = true
        }
        guard requests[park.id] == requestID, !Task.isCancelled else { return }
        data[park.id] = value

        if let day = value.day, day.modelAvailable, day.defaultStart != nil, !value.dayFailed {
            do {
                let forecast = try await client.forecast(park: park.id, date: day.date)
                guard requests[park.id] == requestID, !Task.isCancelled else { return }
                let current = forecast.date == day.date && forecast.kind == "live"
                value.updateForecast(current ? forecast : nil)
                value.forecastFailed = !current
            } catch {
                guard requests[park.id] == requestID, !Task.isCancelled else { return }
                value.forecastFailed = true
            }
        } else if !value.dayFailed {
            value.updateForecast(nil)
            value.forecastFailed = false
        }

        guard requests[park.id] == requestID, !Task.isCancelled else { return }
        value.loadedAt = Date()
        data[park.id] = value
    }

    private nonisolated static func fetchDay(_ client: ForecastClient, for id: String, etag: String?) async
        -> Result<(ForecastDay, String?)?, Error> {
        do { return .success(try await client.day(park: id, etag: etag)) }
        catch { return .failure(error) }
    }
}

private enum MapExtraAttractions {
    static func contains(_ ride: ForecastRide) -> Bool {
        if ids.contains(ride.id) { return true }
        let name = " \(FuzzyMatch.fold(ride.name, locale: Locale(identifier: "en_US_POSIX"))) "
        return eventPhrases.contains { name.contains($0) }
    }

    // Whole phrases catch descriptive names for newly listed event attractions.
    private static let eventPhrases = [
        " halloween maze ", " haunt maze ", " haunted maze ", " haunted house ", " scare zone ",
        " halloween haunt ", " halloween horror nights ", " fright fest ", " scary farm ",
        " howl o scream ", " terror tram ", " trick or treat trail ",
    ]

    // ThemeParks.wiki uses ATTRACTION for rides, seasonal events, and other experiences.
    // IDs cover known extras with names that cannot be classified by event phrases.
    private static let ids: Set<String> = [
        // Disney's Animal Kingdom Theme Park
        "6fbe6d02-4057-43bb-80a3-047b1e8a50ca", // Animal Care at Conservation Station
        "4d27b0d7-2b0a-4569-90fa-e79f117ec7ef", // Discovery Island Trails
        "e7976e25-4322-4587-8ded-fb1d9dcbb83c", // Gorilla Falls Exploration Trail
        "1a8ea967-229a-42a0-8290-59b036c84e14", // Maharajah Jungle Trek
        "bc997600-fcc0-4f6f-b908-a1419b26cfd8", // The Oasis Exhibits
        "bc1ffa86-9b1a-4ce9-84a5-b479dfa3cb53", // Tree of Life
        "6ef1b126-5b0b-46a1-8608-4fcf98ab92c8", // Wilderness Explorers
        "4f391f0e-52be-4f9d-99d6-b3ae0373b43c", // Wildlife Express Train
        // Busch Gardens Tampa
        "41789a8a-fed8-48b4-969a-a7062092fc67", // Anaconda: Fear Has No Escape
        "6f86c909-ede7-491a-b5b0-23aad8895998", // Circus of Fear: Killer Encore
        "4183cc91-a556-45ed-b676-61dc859db065", // Raven's Mill: Lambs To The Slaughter
        "b7a75f55-c885-4eaf-b374-3cc6bd506321", // Shadows of Wonderland: Reign of Madness
        "2924c46f-27f4-4105-8a1c-38ccba225036", // Stranglewood Estate: RePossessed
        // Disney California Adventure Park
        "d2aa0987-49a2-45dc-a635-3a8bf7401230", // Animation Academy
        "1d24dd7a-372b-4195-8ad0-ba9679d72b08", // Games of Pixar Pier
        "c9803366-6f37-4406-82af-7692357e3ca9", // Redwood Creek Challenge Trail
        "44c1f655-25d3-440c-b1a8-db736a12b105", // Sorcerer's Workshop
        "eb77ee1f-3207-44fd-acfc-d7bc18602007", // The Bakery Tour
        // Cedar Point
        "d59e6e83-e504-4cf3-bc48-b7efa3469259", // Clownz: Hall of Infamy Tour
        "04b7a9ca-445b-4653-bc5b-486301e09563", // CornStalkers 2.0: Revenge of the Pumpkin Heads
        "5ed2473d-83f2-4122-8186-f8d3b947badc", // Crystal Rock Massacre
        "77b4fc26-e729-461d-adf1-6c924bd9fdda", // Cut Throat Cove
        "3fb3c01d-ed5e-4e48-8abf-14d872985e95", // Diablo: The Infernal Path
        "9f533061-a2f4-4ab3-afbd-c58311447974", // Fearground Freak Show
        "2cc54c4f-1628-4dd3-beff-1d509c085e27", // Midnight
        "eff4ecc6-1caa-4773-bcb7-0429ff7d3b1b", // Slaughter House
        "cb176916-af2d-4737-9f19-e6a3eab67e0c", // The Conjuring: Beyond Fear
        "68eeab15-8da3-497b-a55f-a85362499f5e", // The Haunting of Eerie Estate
        "a4e56084-3e2e-46d1-b267-a9215e1e9e26", // Tombstone Terrortory: Doc McCoffer's Evil Elixir
        // Disneyland Park
        "e27b1db8-9ec9-4f8b-9ca6-fd6377de66ee", // Adventureland Treehouse inspired by Walt Disney’s Swiss Family Robinson
        "5bd95ae8-181d-449c-8f04-a621e2448961", // Davy Crockett's Explorer Canoes
        "56d0bd6d-5106-4420-8f60-0005475c04c3", // Disneyland Monorail
        "ca32ef8a-ae0d-4c24-bf4f-e59192122e01", // Donald's Duck Pond
        "c2997e65-6db0-413f-a2db-ee995711d931", // Fortune Tellers
        "835deb74-de54-4d7f-9dc4-dacab90fcb60", // Frontierland Shootin' Exposition
        "b0eca3d3-a519-47f9-a5a7-9911126da2df", // Goofy's How-to-Play Yard
        "1b23667a-d8fb-436d-8952-c3e3f2e56d13", // Great Moments with Mr. Lincoln
        "f5bb0d14-7eee-4ede-9230-eb256ce3664c", // Main Street Cinema
        "bcfd1e17-3eab-4203-b597-6257a257d427", // Main Street Vehicles
        "c02fb82d-0860-4e95-8c61-899fa594d20e", // Minnie's House
        "6e2af074-3a67-4f38-9bcf-2f5a572c87df", // Opera House - Walt Disney - A Magical Life
        "07952343-3498-404b-8337-734de9a185c1", // Pirate's Lair on Tom Sawyer Island
        "526ada11-4688-442b-96d4-4077eac4f988", // Pixar Short Film Spotlight
        "c9e39189-7e99-4e0a-97e0-4a0d5654d257", // Sailing Ship Columbia
        "90d5a091-478c-4df1-adfe-c605b4005013", // Sleeping Beauty Castle Walkthrough
        "37858b2a-9c11-4ac6-9f8d-db7fa9088703", // The Disney Gallery
        "05b17c11-fd4c-4b85-ab45-3e269dc56559", // Walt Disney - A Magical Life
        "106c1e5a-a5e7-42d7-96ab-bc100d8faf71", // Walt Disney's Enchanted Tiki Room
        // Dollywood
        "305a41f4-f83f-486c-81f0-f2a011ac251a", // Calico Falls Schoolhouse
        "539b70b5-5e4f-4781-a67e-d2afb47b274d", // Dolly's Tennessee Mountain Home
        "7dd6fcbc-dbab-4a67-bbd7-0f0c20caa010", // Firehouse Fun Yard
        "85fad72b-6e19-4799-a4f6-924364e0374d", // Hidden Hollow
        "3c083fba-3d36-4516-bc12-cde1ed8dc13e", // Lil' Pilots Playground
        "879a9ce0-1778-4c24-9583-f8646423100a", // Robert F. Thomas Chapel
        // EPCOT
        "4f0df9e7-d4c1-45b5-93e2-4a7bc92547b0", // American Heritage Gallery
        "482169b9-2889-4747-8aef-f9d13a37d940", // Awesome Planet
        "6f1d3b25-42c9-4e99-9dce-6c20d7a5deea", // Bijutsu-kan Gallery
        "61fb49f8-e62f-4e1c-ae0e-8ab9929037bc", // Canada Far and Wide in Circle-Vision 360
        "35ed719b-f7f0-488f-8346-4fbf8055d373", // Disney and Pixar Short Film Festival
        "07dbeaea-85fa-45f2-872f-02f9e7510419", // Gallery of Arts and History
        "0f40274d-420a-425a-9377-29fd6e49484f", // House of the Whispering Willows
        "3e5f26ee-c02d-47fd-891e-5e4479073444", // ImageWorks - The "What If" Labs
        "00666fe9-7774-4b53-9fb7-3d333f8aa503", // Impressions de France
        "dae68dee-dfba-4128-b594-6aa12add1070", // Journey of Water, Inspired by Moana
        "3ace01d1-15fc-4fbb-99e4-81a696cb2d05", // Kidcot Fun Stops
        "8f8746cb-c714-4c60-848d-e2dc4e6f586b", // Mexico Folk Art Gallery
        "ee070d46-6a64-41c0-9f12-69dcfcca10a0", // Reflections of China
        "66ff36de-9cb3-4d9a-b891-1665d19ffb3e", // Stave Church Gallery
        "1f542745-cda1-4786-a536-5fff373e5964", // The American Adventure
        // Universal Epic Universe
        "d51621e0-42c5-4890-a01f-ea80de386310", // Astronomica
        "adb664e3-73a0-4fb9-be8f-8bcf52834b93", // Viking Training Camp
        // Hersheypark
        "591888d0-5a42-4ced-aaff-320159348ef8", // Monorail
        // Disney's Hollywood Studios
        "d33c3a9f-c631-474b-9a9d-565f429e41d5", // Off the Page!
        "9211adc9-b296-4667-8e97-b40cf76108e4", // Vacation Fun - An Original Animated Short with Mickey & Minnie
        "d7669edc-eaa1-4af2-bbb5-6e98df564166", // Walt Disney Presents
        // Universal Islands of Adventure
        "f6dba1c6-6f5a-4743-8470-f741ecac555d", // Camp Jurassic™
        "391dea99-303d-42a1-aa86-a846d1c1fa1f", // If I Ran The Zoo™
        "22dcd29e-d76a-45cd-b44a-dd6350dc3f8a", // Jurassic Park Discovery Center
        "8babd50d-c570-423b-bd53-d040cad3e087", // Me Ship, The Olive®
        // Knott's Berry Farm
        "56ae040f-941a-4fe3-992c-1b9f2f83255a", // CarnEVIL
        "f01914ec-f48a-467a-b15c-0a50b5a390cb", // Chilling Chambers
        "0e368598-ecda-4b1f-a2ff-be04af6c2376", // Cinema Slasher
        "19a7f425-22bd-4754-b53e-74fb8cef955b", // Eight Fingers Nine: The Boogeyman
        "5cc2e70b-4c24-4f00-99f8-46a47071d94d", // Forsaken Lake
        "3a782437-5d96-4aaa-9c00-edc92fc80098", // Ghost Town Streets
        "460fd19d-136d-4f34-b788-ba103d6f0438", // Inked
        "aa30fdab-b762-4237-b272-5b676c82d742", // Mary - The Haunting of Worth Home
        "a14bed5b-0934-4a13-824f-835f8a631163", // Origins: The Curse of Calico
        "2ba75ef8-1256-44ed-b1ab-206adf2b9ec5", // Room 13
        "eda4d4d3-a68d-44bf-b48e-e8f2c6cdeca1", // The Gauntlet
        "f57c7eda-2b33-46be-a305-5f9817832ce7", // The Gore-ing '20s
        "73f65128-dffc-4b10-b00c-0edf419c321f", // The Zoo
        "782b2c2c-a026-483e-892a-6b184fc3bbc3", // Unearthed
        "c6aa719f-9d65-4172-9cb5-cda3e1c2c915", // Widows
        // Magic Kingdom Park
        "de737ffc-306b-4f32-8bbb-34e5d370ec8f", // A Pirate's Adventure ~ Treasures of the Seven Seas
        "f010bc01-b450-4476-a5f3-a5f2813104b2", // Casey Jr. Splash 'N' Soak Station
        "90d79335-c907-4069-a021-d0fe1ec73ae2", // Cinderella Castle
        "0f57cecf-5502-4503-8bc3-ba84d3708ace", // Country Bear Musical Jamboree
        "888fb4a4-7adf-47a1-8ba2-c258cc64fd75", // Main Street Vehicles
        "30fe3c64-af71-4c66-a54b-aa61fd7af177", // Swiss Family Treehouse
        "2ebfb38c-5cb5-4de1-86c0-f7af14188022", // The Hall of Presidents
        "8183f3f2-1b59-4b9c-b634-6a863bdf8d84", // Walt Disney's Carousel of Progress
        "6fd1e225-53a0-4a80-a577-4bbc9a471075", // Walt Disney's Enchanted Tiki Room
        // SeaWorld Orlando
        "e9582181-c7eb-42f1-9903-1a3eaa5cb669", // Everything Must Stay
        "9fafa9ff-536e-4d0e-9ecc-06b52151def0", // I Know What You Did Last Summer: The Final Catch
        "8298dbc6-1d2c-4190-b6ea-26abad7a4d34", // RETURNING! The Rave Yard
        "826ad2bb-30c0-47f9-b0a3-b72c9a217caa", // Rosita's Harmony Hills
        "81f82e0a-c26b-4ecb-963f-750e33a780ad", // Rubber Duckie Water Works
        "4a1d892d-4866-4fda-bfc8-9465d292a25a", // The Crawl Space
        "349f10e3-e570-4c82-a669-47d6f77fc1c8", // The Dark Net
        "9f2887ee-aa9c-4ef3-8486-5e1982e99877", // Waterfront Water Works
        // SeaWorld San Diego
        "65954e48-7f34-4c01-86f7-8ef4b4cc5839", // Area 64: Alien Outbreak
        "c1ce1786-8509-4808-83d5-9175c97d8c42", // Circus of the Damned
        "bbb92511-6468-46e6-b72c-5faf1ad042b5", // Death Water Bayou Awakening
        "ffa8181b-6284-48a7-9a0b-84b6a6ab5b6d", // I Know What You Did Last Summer: The Final Catch
        "dfd088eb-2f50-4e63-90e3-9a5061ffb389", // Nightmare Experiment Sweet DreamzZz
        "e903ca11-1c73-4804-9264-dca75e191c54", // Simon's Slaughterhouse
        // Six Flags Discovery Kingdom
        "95e3bae7-3a7d-41a3-9662-c84828ea4760", // Acme Fun Factory
        "72c18097-667b-4c17-938b-e4f6353dd423", // CarnEvil: Ringmaster's Revenge presented by M&M'S®
        "96f2fb0f-6ae0-4f01-8130-973ccafbbd90", // Club Fear 3D presented by SNICKERS®
        "4b85d1a3-dfd4-4237-9958-8f627f0d08f6", // Cornstalkers
        "cd5f5592-c5b3-4159-983c-1f08390be65c", // Dead Water Hollow
        "1de6471a-9612-467d-8365-f2a41a5f3233", // Hay Maze
        "07e86f34-0dbb-450e-af35-bcb3f43bd1ef", // Hotel Hellview 666 presented by SKITTLES®
        "3faa4d2b-5b94-4f09-97a9-a17c4df6bf5c", // Last Stop
        "4f675d33-05b2-4231-a38a-ad551f504cb9", // Lost Souls
        "61d54a02-9e76-4092-98c8-48aec6bacf4e", // Midnight Mansion
        "bbed4a83-0f63-4d0b-95e5-c126b2e0ae33", // Pier of Fear
        "a10694e5-1218-4489-8f36-3fb555ec2e76", // Zoe's Tree House
        // Six Flags Magic Mountain
        "18dc58d5-8f52-43ea-8ffe-833ddc9d03f0", // Camp Duck Amuck Fun Fort
        "0d7e6444-7541-4012-8387-5a1a671603a4", // Carnage presented by M&M'S®
        "5a63b3ef-9844-4855-96c6-955c97e51e09", // City Under Siege
        "254c9927-cbe4-4434-9f4b-cf2d1f859b8a", // Devil's Triangle
        "0a11f3f4-3703-4acc-99a5-9ad198c4eeb3", // Exile Hill
        "7f335112-488e-467e-ab7f-77f239430070", // Final Destination: Death's Playground
        "d2c53a36-0dad-474a-a2bd-d898d878fd64", // Nightmares: Reign of Blood
        "888b3f5c-401b-4765-b65a-9745322ced01", // Phantom Foam Pit
        "bc3f4214-27fe-4155-a300-115bdcb92464", // Plaza de la Muerte
        "033d9e10-8bc4-4c23-a869-c5c1f663d16e", // The Conjuring Universe
        "6a0f95d7-852b-4189-9042-8d6478709085", // The Spellbound Harvest Trail
        "82a7505d-09ad-435e-8332-cab85d774bff", // Thunderbolt Alley
        "aaaa0246-1214-4b52-8888-3ee289f41c94", // Trick 'r Treat
        "e408c3ff-b000-4a79-8b51-ee16945523b9", // Trick or Treat Trail
        "922e3a5f-4d81-4856-bde4-d2916b9e4ddd", // Underworlds of Oz
        "aa67dcab-b8e4-4b38-8cc7-0cfde7cb8932", // Vault: 666 Unlocked
        "e1f9135c-279b-4d42-9955-9225e56d4afc", // Willoughby's: Resurrected
        "d40b1499-f7a3-4d5f-9eca-0f05035d6dc9", // Wolves' Blood
        // Universal Studios Florida
        "41c4491c-f3d9-41e5-963c-21a10a255b39", // Cybergoria
        "be4bc36e-e2d8-474b-9ea7-74c0e3e6c82d", // Evil Dead Burn
        "99accf82-ca8d-425d-abc8-33e69aee75e9", // H.R. Bloodengutz Presents: A Halloween Fright-Tacular!
        "98ac6a78-0320-4949-8824-934d0e73e4e2", // Hellraiser
        "f44a531c-09cf-40c4-b2d4-236e8a9285dc", // Hogwarts™ Express - First Train
        "2122adff-52a3-49ca-9d20-5a6faafc8c77", // Hogwarts™ Express - Last Train
        "53ac1ddd-51b1-4b5b-a72b-3a7b3e25397a", // INVASION: Alien Abduction
        "709e0baf-dd74-4b4e-9d19-7092336c0846", // Jack & Oddfellow: Chaos & Control
        "703771a5-04fc-4e37-8cde-1c0e8329238a", // King Harold’s Swamp Symphony
        "6b57dae1-a6e9-42ba-b59d-8ef4ee8ae11e", // MADLANDS: Caged Cannibals
        "95902d20-daf8-4ea3-bfc1-ed006d815cc3", // Mama Luna Feline Fiesta
        "48f99577-cfc3-40b4-8161-844300c823d4", // Ozzy Osbourne: Prince of Darkness
        "36f026c7-c9b4-4ccf-9a04-6afac3509d34", // Poppy’s Playground
        "24712410-a3a8-4ee0-b2f7-df889424ae76", // Sinners
        "12a4b7d4-3a27-48dd-b355-99fe9f8aab37", // Stranger Things 5
        // Universal Studios Hollywood
        "1047d00d-9995-4b2a-8c53-96c3a3e6f935", // Dead Deader Deadest
        "7254c0aa-f0ec-4964-8a44-5c959f786616", // DinoPlay
        "d6c8780d-ca58-41a1-b918-37761b9113ee", // Evil Dead Burn
        "b10bf063-6412-4091-835d-074c8ef52654", // Hellraiser
        "e320d6fd-ea6c-4a5b-bab2-a730d060376b", // Killceañera: Music by SLASH
        "1b591761-f653-4503-8f15-8d35a0ff6f9a", // Killer Klowns from Outer Space
        "cabc118d-ba89-442e-953b-f2767a7cc2d8", // Ozzy Osbourne: Prince of Darkness
        "3950c3fc-dbb8-470c-b0f6-9c90c4d4e393", // Sinners
        "b9028d14-4f53-42ae-b66a-802fb91064c4", // Stranger Things 5
        "dd9a69bf-dfa4-4c59-a232-04932dbcc390", // Terror Tram starring Art the Clown
    ]
}
