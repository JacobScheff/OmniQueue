import SwiftUI

struct RootView: View {
    private enum Tab: Hashable {
        case forecasts, planner, me
    }

    @State private var selectedTab: Tab = .forecasts
    @State private var plannerSession: AppSession?
    @State private var requestedRoutePark: String?
    @State private var plannerLoadFailed = false
    @AppStorage("omniqueue.companion.theme") private var appearance: AppAppearance = .system
    @AppStorage("omniqueue.companion.seenDisclaimer") private var hasSeenDisclaimer = false

    var body: some View {
        TabView(selection: $selectedTab) {
            ForecastsView(isVisible: selectedTab == .forecasts, planner: plannerSession,
                          requestedRoutePark: $requestedRoutePark)
                .tabItem { Label("Forecasts", systemImage: "chart.line.uptrend.xyaxis") }
                .tag(Tab.forecasts)

            NavigationStack {
                if let plannerSession {
                    PlanView {
                        requestedRoutePark = plannerSession.catalog.parkEntityId
                        selectedTab = .forecasts
                    }
                        .environment(plannerSession)
                } else {
                    plannerPlaceholder(title: "Planner")
                }
            }
            .tabItem { Label("Planner", systemImage: "list.bullet.clipboard") }
            .tag(Tab.planner)

            NavigationStack {
                if let plannerSession {
                    MeView(appearance: $appearance)
                        .environment(plannerSession)
                } else {
                    plannerPlaceholder(title: "Me")
                }
            }
            .tabItem { Label("Me", systemImage: "person.crop.circle") }
            .tag(Tab.me)
        }
        .preferredColorScheme(appearance.colorScheme)
        .task { if plannerSession == nil { loadPlanner() } }
        .sheet(isPresented: Binding(
            get: { !hasSeenDisclaimer },
            set: { if !$0 { hasSeenDisclaimer = true } }
        )) {
            DisclaimerSheet { hasSeenDisclaimer = true }
                .presentationDetents([.medium, .large])
                .presentationDragIndicator(.visible)
        }
    }

    private func plannerPlaceholder(title: String) -> some View {
        Group {
            if plannerLoadFailed {
                ContentUnavailableView {
                    Label("Planner data unavailable", systemImage: "list.bullet.clipboard")
                } description: {
                    Text("The bundled Disneyland park data couldn’t load.")
                } actions: {
                    Button("Try Again", action: loadPlanner)
                }
            } else {
                ProgressView("Loading planner settings")
            }
        }
        .navigationTitle(title)
    }

    private func loadPlanner() {
        plannerSession = try? AppSession()
        plannerLoadFailed = plannerSession == nil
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
