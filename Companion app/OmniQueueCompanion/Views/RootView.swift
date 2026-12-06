import SwiftUI

struct RootView: View {
    @State private var plannerSession: AppSession?
    @AppStorage("omniqueue.companion.theme") private var appearance: AppAppearance = .system
    @AppStorage("omniqueue.companion.seenDisclaimer") private var hasSeenDisclaimer = false

    var body: some View {
        ForecastsView(planner: plannerSession, appearance: $appearance)
            .preferredColorScheme(appearance.colorScheme)
            .task { if plannerSession == nil { plannerSession = try? AppSession() } }
            .sheet(isPresented: Binding(
                get: { !hasSeenDisclaimer },
                set: { if !$0 { hasSeenDisclaimer = true } }
            )) {
                DisclaimerSheet { hasSeenDisclaimer = true }
                    .presentationDetents([.medium, .large])
                    .presentationDragIndicator(.visible)
            }
    }
}

enum AppAppearance: String, CaseIterable {
    case system, light, dark

    var title: LocalizedStringKey {
        switch self {
        case .system: "System"
        case .light: "Light"
        case .dark: "Dark"
        }
    }

    var colorScheme: ColorScheme? {
        switch self {
        case .system: return nil
        case .light: return .light
        case .dark: return .dark
        }
    }
}
