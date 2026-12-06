import Foundation

enum WaitFormatting {
    static func clockMinute(_ minute: Int) -> String {
        // Use GMT as a fixed clock so the published park-local time stays the same in every time zone.
        Date(timeIntervalSince1970: TimeInterval(minute) * 60)
            .formatted(Date.FormatStyle(date: .omitted, time: .shortened, timeZone: .gmt))
    }
}
