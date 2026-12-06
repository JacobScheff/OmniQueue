import Foundation

struct LightningLaneGuide {
    enum Pass: CaseIterable, Identifiable {
        case multi, single

        var id: Self { self }

        var title: LocalizedStringResource {
            switch self {
            case .multi: "Multi Pass"
            case .single: "Single Pass"
            }
        }
    }

    struct Window {
        typealias ClockTime = (hour: Int, minute: Int)

        let minutes: [Int]
        let interval: Int?
        let crowdLevels: ClosedRange<Int>?

        static func at(_ times: ClockTime..., crowdLevels: ClosedRange<Int>? = nil) -> Self {
            Self(minutes: times.map(minuteOfDay), interval: nil, crowdLevels: crowdLevels)
        }

        static func repeating(every interval: Int = 60, from first: ClockTime, through last: ClockTime,
                              crowdLevels: ClosedRange<Int>? = nil) -> Self {
            Self(minutes: Array(stride(from: minuteOfDay(first), through: minuteOfDay(last), by: interval)),
                 interval: interval, crowdLevels: crowdLevels)
        }

        var timeLabels: [String] { minutes.map(Self.clock) }

        var summary: String {
            guard let interval, let first = minutes.first, let last = minutes.last else {
                return timeLabels.joined(separator: " · ")
            }
            let start = Self.clock(first)
            let end = Self.clock(last)
            if interval == 60 {
                return String(localized: "Hourly, \(start)–\(end)")
            }
            return String(localized: "Every \(interval) minutes, \(start)–\(end)")
        }

        var crowdLabel: String? {
            crowdLevels.map {
                String(localized: "Crowd levels \($0.lowerBound)–\($0.upperBound) on TouringPlans’ 1–10 scale")
            }
        }

        private static func minuteOfDay(_ time: ClockTime) -> Int { time.hour * 60 + time.minute }

        private static func clock(_ minute: Int) -> String {
            WaitFormatting.clockMinute(minute)
        }
    }

    struct Source: Identifiable {
        let title: LocalizedStringResource
        let url: URL
        var id: URL { url }

        init(_ title: LocalizedStringResource, _ url: String) {
            self.title = title
            self.url = URL(string: url)!
        }
    }

    struct Attraction: Identifiable {
        let name: String
        let pass: Pass
        let windows: [Window]
        let note: LocalizedStringResource?
        let sources: [Source]

        var id: String { name }

        init(_ name: String, _ windows: [Window], pass: Pass = .multi, note: LocalizedStringResource? = nil, sources: [Source] = []) {
            self.name = name
            self.windows = windows
            self.pass = pass
            self.note = note
            self.sources = sources
        }
    }

    let attractions: [Attraction]
    let sources: [Source]

    static var checkedOn: String {
        let date = DateComponents(calendar: Calendar(identifier: .gregorian), timeZone: .gmt,
                                  year: 2026, month: 12, day: 2).date!
        return date.formatted(Date.FormatStyle(date: .long, time: .omitted, timeZone: .gmt))
    }
    static let methodology = Source("TouringPlans drop tracking", "https://touringplans.com/blog/same-day-lightning-lane-drop-times/")

    static func forPark(_ parkID: String) -> Self? { guides[parkID] }

    private static let disneylandSources = [
        Source("TouringPlans Disneyland Resort drop table", "https://touringplans.com/disneyland-resort/lightning-lane"),
        Source("Disneyland Lightning Lane terms", "https://disneyland.disney.go.com/lightning-lane-passes/"),
    ]
    private static let disneyWorldSources = [
        Source("TouringPlans Walt Disney World drop table", "https://touringplans.com/walt-disney-world/lightning-lane"),
        Source("Walt Disney World Lightning Lane terms", "https://disneyworld.disney.go.com/lightning-lane-passes/"),
    ]

    // Clock times are local to the park. The last minute of a repeating window is included.
    private static let guides: [String: Self] = [
        "disneyland": Self(attractions: [
            Attraction("Autopia", [.repeating(every: 30, from: (7, 25), through: (20, 55))]),
            Attraction("Big Thunder Mountain Railroad", [.repeating(every: 30, from: (10, 57), through: (20, 27))]),
            Attraction("Buzz Lightyear Astro Blasters", [.repeating(from: (7, 52), through: (20, 52))]),
            Attraction("Haunted Mansion", [.repeating(from: (10, 52), through: (20, 52))]),
            Attraction("Indiana Jones Adventure", [.repeating(from: (10, 57), through: (20, 57))]),
            Attraction("“it’s a small world”", [.repeating(from: (11, 52), through: (17, 52))]),
            Attraction("Matterhorn Bobsleds", [.repeating(from: (10, 57), through: (21, 57))]),
            Attraction("Mickey & Minnie’s Runaway Railway", [.repeating(from: (10, 42), through: (14, 42))]),
            Attraction("Millennium Falcon: Smugglers Run", [.repeating(from: (11, 52), through: (20, 52))]),
            Attraction("Roger Rabbit’s Car Toon Spin", [.repeating(from: (8, 2), through: (21, 2))]),
            Attraction("Space Mountain", [.repeating(from: (9, 52), through: (22, 52))]),
            Attraction("Star Tours – The Adventures Continue", [.repeating(from: (10, 52), through: (17, 52))]),
            Attraction("Tiana’s Bayou Adventure", [.repeating(from: (9, 52), through: (22, 52))]),
            Attraction("Star Wars: Rise of the Resistance", [.at((9, 32), (11, 32), (13, 32))], pass: .single,
                       sources: [Source("TouringPlans ride page", "https://touringplans.com/disneyland/attractions/rise-of-the-resistance?date=2026-09-05")]),
        ], sources: disneylandSources),
        "california-adventure": Self(attractions: [
            Attraction("Goofy’s Sky School", [.repeating(every: 30, from: (8, 17), through: (20, 47))]),
            Attraction("Guardians of the Galaxy – Mission: BREAKOUT!", [.repeating(every: 30, from: (11, 52), through: (18, 52))]),
            Attraction("Grizzly River Run", [.repeating(from: (11, 2), through: (19, 2))]),
            Attraction("Monsters, Inc. Mike & Sulley to the Rescue!", [.repeating(from: (9, 54), through: (22, 54))]),
            Attraction("Soarin’", [.repeating(from: (10, 2), through: (20, 2))],
                       note: "TouringPlans lists these times under Soarin’ Around the World."),
            Attraction("The Little Mermaid – Ariel’s Undersea Adventure", [.repeating(every: 30, from: (8, 22), through: (20, 52))]),
            Attraction("Toy Story Midway Mania!", [.repeating(every: 30, from: (8, 24), through: (20, 54))]),
            Attraction("WEB SLINGERS: A Spider-Man Adventure", [.repeating(every: 30, from: (10, 52), through: (21, 22))]),
            Attraction("Radiator Springs Racers", [.at((10, 32), (13, 32))], pass: .single,
                       sources: [Source("TouringPlans ride page", "https://touringplans.com/disney-california-adventure/attractions/radiator-springs-racers?date=2026-12-08")]),
        ], sources: disneylandSources),
        "hollywood-studios": Self(attractions: [
            Attraction("Millennium Falcon: Smugglers Run", [.at((10, 47), (15, 47))]),
            Attraction("Slinky Dog Dash", [.at((13, 17), (15, 47))]),
            Attraction("The Twilight Zone Tower of Terror", [.at((13, 17), (15, 47))]),
            Attraction("Toy Story Mania!", [.at((13, 17), (15, 47))]),
            Attraction("Star Wars: Rise of the Resistance", [.at((10, 47), (15, 47))], pass: .single,
                       sources: [Source("TouringPlans ride page", "https://touringplans.com/hollywood-studios/attractions/rise-of-the-resistance")]),
        ], sources: disneyWorldSources),
        "epcot": Self(attractions: [
            Attraction("Test Track", [.at((8, 47), (12, 47), (14, 47), (17, 47))]),
        ], sources: disneyWorldSources),
        "magic-kingdom": Self(attractions: [
            Attraction("Tiana’s Bayou Adventure", [.at((9, 47), (11, 47), (13, 47), (14, 17), (15, 47), (17, 47), (19, 47), (21, 47))],
                       note: "Refurbishment began November 2, 2026. TouringPlans lists December 18, 2026 as the scheduled reopening. These times reflect the pre-closure pattern.",
                       sources: [
                           Source("Disney refurbishment notice", "https://disneyworld.disney.go.com/attractions/magic-kingdom/tianas-bayou-adventure/"),
                           Source("TouringPlans reopening and drop times", "https://storage-cdn.touringplans.com/magic-kingdom/attractions/tianas-bayou-adventure?date=2026-12-04"),
                       ]),
        ], sources: disneyWorldSources),
        "animal-kingdom": Self(attractions: [
            Attraction("Expedition Everest – Legend of the Forbidden Mountain", [
                .at((8, 47), (12, 47), crowdLevels: 4...10), .at((15, 47), crowdLevels: 7...10),
            ]),
            Attraction("Kali River Rapids", [.at((13, 47), crowdLevels: 4...10)]),
            Attraction("Kilimanjaro Safaris", [.at((9, 47)), .at((12, 47), crowdLevels: 7...10)]),
            Attraction("Avatar Flight of Passage", [
                .repeating(from: (7, 47), through: (13, 47)), .at((14, 47), (15, 47), (16, 47), crowdLevels: 4...10),
            ], pass: .single,
                       note: "TouringPlans’ August write-up reported no drops on crowd levels 1–3. The earlier times on the current ride page are uncertain on those days.",
                       sources: [Source("TouringPlans ride page", "https://touringplans.com/animal-kingdom/attractions/avatar-flight-of-passage"), methodology]),
        ], sources: disneyWorldSources),
    ]
}
