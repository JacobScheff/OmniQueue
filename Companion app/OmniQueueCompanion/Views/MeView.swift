import SwiftUI

struct MeView: View {
    @Environment(AppSession.self) private var session
    @Binding var appearance: AppAppearance
    @State private var pickingLocation = false
    @State private var confirmClearData = false

    var body: some View {
        Form {
            Section("Disneyland Park") {
                Button { pickingLocation = true } label: {
                    HStack(spacing: 12) {
                        Image(systemName: "mappin.circle.fill")
                            .font(.title2)
                            .foregroundStyle(Color.accentColor)
                        VStack(alignment: .leading, spacing: 3) {
                            Text("Current location").font(.caption).foregroundStyle(.secondary)
                            Text(session.locationName).font(.headline).foregroundStyle(.primary)
                        }
                        Spacer()
                        Image(systemName: "chevron.right").font(.caption.weight(.semibold)).foregroundStyle(.tertiary)
                    }
                    .padding(.vertical, 4)
                    .contentShape(Rectangle())
                }
                Picker(selection: hour(\.arrivalHour, in: session)) {
                    hourChoices(session)
                } label: {
                    Label("Arrival", systemImage: "sun.horizon")
                }
                Picker(selection: hour(\.leaveHour, in: session)) {
                    hourChoices(session)
                } label: {
                    Label("Departure", systemImage: "moon.stars")
                }
            }
            Section("Ride Preferences") {
                NavigationLink { RidesView().environment(session) } label: {
                    Label("Manage Rides", systemImage: "slider.horizontal.3")
                }
                Toggle(isOn: Binding(get: { session.usesAdvancedPrefs }, set: session.setAdvancedPrefs)) {
                    Label("Advanced Ride Scores", systemImage: "dial.medium")
                }
            }
            Section("Appearance") {
                Picker("Theme", selection: $appearance) {
                    ForEach(AppAppearance.allCases, id: \.self) { choice in
                        Text(choice.rawValue.capitalized).tag(choice)
                    }
                }
                .pickerStyle(.segmented)
            }
            Section("Planner Data") {
                Button("Undo", systemImage: "arrow.uturn.backward") { session.undo() }
                    .disabled(!session.canUndo)
                Button("Redo", systemImage: "arrow.uturn.forward") { session.redo() }
                    .disabled(!session.canRedo)
                Button(role: .destructive) { confirmClearData = true } label: {
                    Label("Clear Planner Data", systemImage: "trash")
                }
            }
            Section {
                Link(destination: AppLinks.marketing) { Label("Website", systemImage: "globe") }
                Link(destination: AppLinks.privacy) { Label("Privacy Policy", systemImage: "hand.raised") }
                Link(destination: AppLinks.support) { Label("Support", systemImage: "questionmark.circle") }
                Link(destination: AppLinks.onnxRuntimeLicense) { Label("ONNX Runtime License", systemImage: "doc.text") }
                Text(AppLinks.versionLabel).foregroundStyle(.secondary)
            } header: {
                Text("About")
            } footer: {
                Text("OmniQueue is an independent app. Planner preferences and visit history stay on this device. Forecast requests include the park and operating date. Location is optional and is used to display your position and heading with Apple Maps.")
            }
        }
        .navigationTitle("Me")
        .sheet(isPresented: $pickingLocation) {
            LocationPicker()
                .environment(session)
        }
        .confirmationDialog("Clear planner data?", isPresented: $confirmClearData, titleVisibility: .visible) {
            Button("Clear Data", role: .destructive) { session.reset() }
        } message: {
            Text("Clears your ride preferences, must-dos, visit history, and undo history.")
        }
    }

    private func hourChoices(_ session: AppSession) -> some View {
        let hours = stride(from: session.catalog.dayStartHour * 2, through: session.catalog.dayEndHour * 2, by: 1)
            .map { Double($0) / 2 }
        return ForEach(hours, id: \.self) { Text(WaitFormatting.hourLabel($0)).tag($0) }
    }

    private func hour(_ keyPath: WritableKeyPath<GuestState, Double>, in session: AppSession) -> Binding<Double> {
        Binding(get: { session.state[keyPath: keyPath] }, set: { value in
            var updated = session.state
            updated[keyPath: keyPath] = value
            if updated != session.state { session.commit(updated) }
        })
    }
}
