import Foundation

enum WaitFormatting {
    static func hourLabel(_ hour: Double) -> String {
        let h = Int(hour.rounded(.down))
        let m = Int(((hour - Double(h)) * 60).rounded())
        var hour12 = h % 12
        if hour12 == 0 { hour12 = 12 }
        let period = h >= 12 ? "PM" : "AM"
        if m == 0 { return "\(hour12):00 \(period)" }
        return String(format: "%d:%02d %@", hour12, m, period)
    }
}
