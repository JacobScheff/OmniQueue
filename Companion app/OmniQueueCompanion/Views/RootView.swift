import SwiftUI

struct RootView: View {
    private enum Tab: Hashable {
        case forecasts, planner, me
    }

    @State private var selectedTab: Tab = .forecasts
    @State private var plannerSession: AppSession?
    @AppStorage("omniqueue.companion.theme") private var appearance: AppAppearance = .system
    @AppStorage("omniqueue.companion.seenDisclaimer") private var hasSeenDisclaimer = false

    var body: some View {
        TabView(selection: Binding(get: { selectedTab }, set: selectTab)) {
            ForecastsView()
                .tabItem { Label("Forecasts", systemImage: "chart.line.uptrend.xyaxis") }
                .tag(Tab.forecasts)

            NavigationStack {
                if let plannerSession {
                    PlanView()
                        .environment(plannerSession)
                } else {
                    ContentUnavailableView("Planner unavailable", systemImage: "list.bullet.clipboard",
                                           description: Text("Couldn’t load the bundled Disneyland park data."))
                        .navigationTitle("Planner")
                }
            }
            .tabItem { Label("Planner", systemImage: "list.bullet.clipboard") }
            .tag(Tab.planner)

            NavigationStack {
                MeView(plannerSession: plannerSession, appearance: $appearance)
            }
            .tabItem { Label("Me", systemImage: "person.crop.circle") }
            .tag(Tab.me)
        }
        .preferredColorScheme(appearance.colorScheme)
        .sheet(isPresented: Binding(
            get: { !hasSeenDisclaimer },
            set: { if !$0 { hasSeenDisclaimer = true } }
        )) {
            DisclaimerSheet { hasSeenDisclaimer = true }
                .presentationDetents([.medium, .large])
                .presentationDragIndicator(.visible)
        }
    }

    private func selectTab(_ tab: Tab) {
        if tab != .forecasts, plannerSession == nil {
            plannerSession = try? AppSession()
        }
        if tab == .planner {
            plannerSession?.boot()
        }
        selectedTab = tab
    }
}

enum AppAppearance: String, CaseIterable {
    case system, light, dark

    var colorScheme: ColorScheme? {
        switch self {
        case .system: return nil
        case .light: return .light
        case .dark: return .dark
        }
    }
}
