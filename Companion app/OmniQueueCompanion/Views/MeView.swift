import SwiftUI

struct MeView: View {
    @Environment(AppSession.self) private var session
    @Binding var appearance: AppAppearance
    @State private var pickingLocation = false
    @State private var editingVisit = false
    @State private var confirmClearData = false

    var body: some View {
        VisitPage {
            parkPass
            VisitSection(title: "Ride preferences") {
                NavigationLink { RidesView(session: session) } label: {
                    VisitSettingLabel(title: "Manage rides", symbol: "slider.horizontal.3")
                }
                .buttonStyle(.plain)
                Divider()
                Toggle(isOn: Binding(get: { session.usesAdvancedPrefs }, set: session.setAdvancedPrefs)) {
                    VStack(alignment: .leading, spacing: 3) {
                        Text("Advanced ride scores")
                        Text(session.usesAdvancedPrefs ? "Rate each ride from 0 to 100" : "Skip, low, medium or high")
                            .font(.footnote).foregroundStyle(.secondary)
                    }
                }
                .padding(.vertical, 12)
            }
            VisitSection(title: "Appearance") {
                Picker("Appearance", selection: $appearance) {
                    ForEach(AppAppearance.allCases, id: \.self) { choice in
                        Text(choice.rawValue.capitalized).tag(choice)
                    }
                }
                .pickerStyle(.segmented)
                .padding(.vertical, 14)
            }
            VisitSection(title: "Planner data") {
                ViewThatFits(in: .horizontal) {
                    HStack(spacing: 14) { historyActions }
                    VStack(alignment: .leading) { historyActions }
                }
                .buttonStyle(.bordered)
                .padding(.vertical, 12)
                Divider()
                Button("Clear planner data", systemImage: "trash", role: .destructive) {
                    confirmClearData = true
                }
                .frame(minHeight: 48)
            }
            VisitSection(title: "About OmniQueue") {
                externalLink("Website", url: AppLinks.marketing)
                Divider()
                externalLink("Privacy policy", url: AppLinks.privacy)
                Divider()
                externalLink("Support", url: AppLinks.support)
                Divider()
                externalLink("ONNX Runtime license", url: AppLinks.onnxRuntimeLicense)
            }
            VStack(alignment: .leading, spacing: 8) {
                Text(AppLinks.versionLabel).font(.caption.monospaced())
                Text("OmniQueue is an independent app. Planner preferences and visit history stay on this device. Forecast requests include the park and operating date. Location is optional and is used to display your position and heading with Apple Maps.")
                    .font(.footnote)
            }
            .foregroundStyle(.secondary)
        }
        .navigationTitle("Me")
        .sheet(isPresented: $pickingLocation) { LocationPicker().environment(session) }
        .sheet(isPresented: $editingVisit) { PlannerVisitSettings(session: session) }
        .confirmationDialog("Clear planner data?", isPresented: $confirmClearData, titleVisibility: .visible) {
            Button("Clear Data", role: .destructive) { session.reset() }
        } message: {
            Text("Clears your ride preferences, must-dos, visit history, and undo history.")
        }
    }

    private var parkPass: some View {
        VStack(alignment: .leading, spacing: 0) {
            VStack(alignment: .leading, spacing: 18) {
                HStack(alignment: .firstTextBaseline) {
                    Text("YOUR PARK PASS").font(.caption.monospaced().weight(.semibold)).tracking(1.5)
                    Spacer()
                    Image(systemName: "ticket").imageScale(.large).accessibilityHidden(true)
                }
                Text("Disneyland Park")
                    .font(.system(.largeTitle, design: .serif).weight(.semibold))
                    .accessibilityAddTraits(.isHeader)
                Divider().overlay(.white.opacity(0.4))
                HStack(spacing: 28) {
                    passCount(session.state.history.reduce(0, +), title: "Rides logged")
                    passCount(session.state.mustDos.filter { $0 > 0 }.count, title: "Must-dos")
                }
            }
            .foregroundStyle(.white)
            .padding(22)
            .background(LinearGradient(colors: [Color(red: 0.48, green: 0.19, blue: 0.11),
                                               Color(red: 0.37, green: 0.17, blue: 0.18)],
                                       startPoint: .topLeading, endPoint: .bottomTrailing))
            VStack(spacing: 0) {
                Button { pickingLocation = true } label: {
                    VisitSettingLabel(title: "Current location", symbol: "location", value: session.locationName)
                }
                Divider()
                Button { editingVisit = true } label: {
                    VisitSettingLabel(title: "Visit hours", symbol: "clock", value: session.state.visitHoursLabel)
                }
            }
            .buttonStyle(.plain)
            .padding(.horizontal, 16)
        }
        .background(Color(.secondarySystemGroupedBackground))
        .clipShape(.rect(cornerRadius: 22))
    }

    private func passCount(_ count: Int, title: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(count, format: .number).font(.title2.bold().monospacedDigit())
            Text(title).font(.subheadline)
        }
        .accessibilityElement(children: .combine)
    }

    @ViewBuilder private var historyActions: some View {
        Button("Undo", systemImage: "arrow.uturn.backward") { session.undo() }.disabled(!session.canUndo)
        Button("Redo", systemImage: "arrow.uturn.forward") { session.redo() }.disabled(!session.canRedo)
    }

    private func externalLink(_ title: String, url: URL) -> some View {
        Link(destination: url) {
            HStack {
                Text(title)
                Spacer()
                Image(systemName: "arrow.up.right").font(.caption.bold())
            }
            .frame(minHeight: 46)
            .contentShape(Rectangle())
        }
    }
}
