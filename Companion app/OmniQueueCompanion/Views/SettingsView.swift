import SwiftUI

struct SettingsView: View {
    @Binding var appearance: AppAppearance
    let planner: AppSession?
    @Environment(\.dismiss) private var dismiss
    @State private var confirmClearData = false

    var body: some View {
        NavigationStack {
            Form {
                Section("Appearance") {
                    Picker("Theme", selection: $appearance) {
                        ForEach(AppAppearance.allCases, id: \.self) { choice in
                            Text(choice.rawValue.capitalized).tag(choice)
                        }
                    }
                    .pickerStyle(.segmented)
                }
                if let planner {
                    Section {
                        Button("Clear live planner data", systemImage: "trash", role: .destructive) {
                            confirmClearData = true
                        }
                    } header: {
                        Text("Disneyland live planner")
                    } footer: {
                        Text("Live planner preferences and visit history are stored on this device.")
                    }
                    .confirmationDialog("Clear Disneyland live planner data?", isPresented: $confirmClearData,
                                        titleVisibility: .visible) {
                        Button("Clear Data", role: .destructive) { planner.reset() }
                    } message: {
                        Text("Clears the live planner’s saved location, visit hours, priorities, must-dos, and ride history.")
                    }
                }
                Section {
                    externalLink("Website", url: AppLinks.marketing)
                    externalLink("Privacy policy", url: AppLinks.privacy)
                    externalLink("Support", url: AppLinks.support)
                    externalLink("ONNX Runtime license", url: AppLinks.onnxRuntimeLicense)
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

    private func externalLink(_ title: String, url: URL) -> some View {
        Link(destination: url) {
            HStack {
                Text(title)
                Spacer()
                Image(systemName: "arrow.up.right").font(.caption.bold())
            }
        }
    }
}
