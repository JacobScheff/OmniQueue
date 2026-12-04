import Foundation
import Observation

@MainActor
@Observable
final class AppSession {
    let catalog: ParkCatalog
    private(set) var state: GuestState

    private let store: StateStore
    private let usesAdvancedPrefs: Bool

    init() throws {
        let catalog = try ParkCatalog.loadFromBundle()
        let store = StateStore()
        let (savedState, past, future) = store.load(catalog: catalog)
        let usesAdvancedPrefs = UserDefaults.standard.string(forKey: "omniqueue.companion.prefMode") == "advanced"
        self.store = store
        self.catalog = catalog
        self.usesAdvancedPrefs = usesAdvancedPrefs
        var state = savedState
        if usesAdvancedPrefs, state.fillMissingScores() {
            store.save(state: state, past: past, future: future)
        }
        self.state = state
    }

    func reset() {
        var defaults = GuestState.default(catalog: catalog)
        if usesAdvancedPrefs {
            defaults.fillMissingScores()
        }
        state = defaults
        store.save(state: defaults, past: [], future: [])
    }
}
