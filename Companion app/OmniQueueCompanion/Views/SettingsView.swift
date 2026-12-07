import SwiftUI

struct SettingsView: View {
    @Binding var appearance: AppAppearance
    @Binding var showExtraAttractions: Bool
    let planner: AppSession?
    @Environment(\.dismiss) private var dismiss
    @State private var confirmClearData = false

    var body: some View {
        NavigationStack {
            Form {
                Section("Appearance") {
                    Picker("Theme", selection: $appearance) {
                        ForEach(AppAppearance.allCases, id: \.self) { choice in
                            Text(choice.title).tag(choice)
                        }
                    }
                    .pickerStyle(.segmented)
                }
                Section("Map") {
                    Toggle("Show extra attractions", isOn: $showExtraAttractions)
                }
                if let planner {
                    Section {
                        Button("Reset saved Disneyland defaults", systemImage: "trash", role: .destructive) {
                            confirmClearData = true
                        }
                    } header: {
                        Text("Disneyland route defaults")
                    } footer: {
                        Text("Saved preferences and visit history are used as defaults for Disneyland routes.")
                    }
                    .confirmationDialog("Reset saved Disneyland defaults?", isPresented: $confirmClearData,
                                        titleVisibility: .visible) {
                        Button("Reset Defaults", role: .destructive) { planner.reset() }
                    } message: {
                        Text("Resets the saved location, visit hours, priorities, must-dos, and ride history used as defaults for Disneyland routes.")
                    }
                }
                Section {
                    externalLink("Website", url: AppLinks.marketing)
                    externalLink("Privacy policy", url: AppLinks.privacy)
                    externalLink("Support", url: AppLinks.support)
                } header: {
                    Text("About OmniQueue")
                } footer: {
                    Text("OmniQueue is an independent app. Route settings stay on this device. Forecast requests include the park and operating date. Optional location access displays your position and heading with Apple Maps.")
                }
                Text(AppLinks.versionLabel).font(.caption.monospaced()).foregroundStyle(.secondary)
            }
            .navigationTitle("Settings")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } } }
        }
    }

    private func externalLink(_ title: LocalizedStringKey, url: URL) -> some View {
        Link(destination: url) {
            HStack {
                Text(title)
                Spacer()
                Image(systemName: "arrow.up.right").font(.caption.bold())
            }
        }
    }
}
