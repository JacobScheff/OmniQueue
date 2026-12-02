# OmniQueue Companion (iOS)

OmniQueue opens to **Forecasts**, with a MapKit preview for the ten parks in the Python wait-time lab. Pan, rotate, tilt, or zoom directly on the map and tap a wait badge for attraction details. The expand button opens the same view of the park in full screen. Zoom out to see park averages or use **Jump to a park** to move the camera. The scrubber moves through the focused park’s operating day and shows other visible parks’ waits at the same instant. **Now** returns to live waits. The attraction chart shows recorded waits, the current median forecast, and its 10th–90th percentile range. Displaying position and heading on the map uses optional Apple Maps location access. Native Apple Maps attribution stays visible and interactive; the timeline sits below the map in full screen.

Switch to **Planner** for the Disneyland itinerary. The bundled v2 ONNX route model and live Disneyland wait feed start when you open Planner. Adjust your starting location, visit hours, and ride preferences directly from Planner. Ride Preferences has inline Skip/Low/Medium/High choices in Basic mode and 0–100 sliders in Advanced mode, plus must-dos, search, sorting, and undo/redo. Tap a ride’s name for details and visit history. Tap a route stop to compare alternatives or rate the ride; **Rode it** records the next ride and moves the planner’s starting location there. The **Me** tab shows your Disneyland park pass with rides logged, must-dos, current location, and visit hours. It also includes ride preferences, appearance, and planner data controls. Guest state stays on-device.

The forecast service must include the current `legal_starts` logic: seasonal attractions absent from today’s collector catalog use the model’s existing UNKNOWN slots instead of blocking the entire park’s forecasts. Deploy the updated service as well as rebuilding the iOS app for the Universal forecast fix.

On the Disneyland map, tap **Route** to see your itinerary, or open it from Planner with **Show route on map**. The blue line connects your starting point and all stops. Short, evenly spaced gradients travel along the line in walking order and stay off when Reduce Motion is enabled. Numbered pins show the reported standby waits, and the scrollable itinerary below the map shows ride names and waits in order. Tap a pin or ride card, or use **Edit stops** to choose an alternative and update the route. Use **Fit route** to bring all stops back into view. The route uses the live planner and OpenStreetMap walkway data. Apple Maps 3D imagery remains available in both the compact and full-screen map.

### Future forecast-based planner

The [DP itinerary explorer](../Park/docs/dp-planner.md) in `Park/plan.py` is the reference for planning routes from time-varying forecasts. When replacing the ONNX planner, use the selected park’s forecast and match its attraction IDs to that park’s walk data. Keep park-specific preferences and visit history scoped to the park so adding new parks preserves existing Disneyland plans. The map matches the planner catalog to the selected park by entity ID and looks for a bundled `WalkRoutes-<park entity ID>.json` using that catalog’s routing node IDs.

### Build

Open `OmniQueueCompanion.xcodeproj` in a current Xcode release with the iOS 17+ deployment target and select a Development Team for signing. Set the target’s user-defined `OMNIQUEUE_FORECAST_URL` build setting to the service’s HTTPS base URL.

Xcode uses the local Swift package in `Vendor/ONNXRuntime`, copied from Microsoft’s ONNX Runtime 1.24.2 commit `b7fb7f7dea8a2469e6335d95a61b8f36d0dc83b2`. Its manifest points to the [mirrored release archives](https://github.com/TypeWhisper/onnxruntime-swift-package-manager/releases/tag/1.24.2) and Swift Package Manager verifies them against Microsoft’s original SHA-256 checksums.

The equivalent simulator build from this directory is:

```bash
xcodebuild -project OmniQueueCompanion.xcodeproj -scheme OmniQueueCompanion \
  -destination 'generic/platform=iOS Simulator' \
  OMNIQUEUE_FORECAST_URL="https://YOUR-SERVICE.onrender.com" build
```

See the [forecast service setup](../Wait%20Time%20Predictions/README.md#ios-forecast-service) to deploy, publish a model, and seed history before testing Forecasts.

After ride or walk-graph changes, regenerate the bundled park catalog and walking paths from the repo root:

```bash
python3 "Companion app/export_park_data.py"
```

Copy an updated `v2.onnx` from `Park/companion/model/` into `OmniQueueCompanion/Resources/` if the checkpoint changes.

## App Store Connect

Public site URLs (also linked from the Me tab and the disclaimer):

| Field | URL |
|-------|-----|
| Marketing | https://www.jacobscheff.com/OmniQueue |
| Privacy Policy | https://www.jacobscheff.com/OmniQueue#privacy |
| Support | https://www.jacobscheff.com/OmniQueue#support |

Bundle ID: `app.omniqueue` · Display name: OmniQueue · Category: Travel · Version `2.0` / build `2` · iPhone, iOS 17+.

Set a build number higher than the last uploaded build before archiving. The app target links ONNX Runtime statically and skips Swift Package Manager’s automatic embedding of static binary frameworks. In the archive, confirm `onnxruntime.framework` is absent from the app’s `Frameworks` directory and the app dSYM UUID matches the app executable. The app dSYM includes the linked ONNX Runtime symbols.

### Before Archive → Upload

1. Confirm the marketing / privacy / support pages above are live and open in Safari.
2. In Xcode: select the **Any iOS Device** destination → **Product → Archive** → **Distribute App → App Store Connect**.
3. Export compliance: the project sets `ITSAppUsesNonExemptEncryption = NO` (HTTPS only). Answer the Connect questionnaire the same way if asked again.
4. Review App Privacy responses and the privacy policy against the deployed service’s request logging and retention. Forecast requests contain the park and operating date. Guest preferences and visit history stay in on-device `UserDefaults`. Optional location and heading are used by Apple Maps and are not sent to the forecast service.
5. Age rating: no restricted content; travel utility.
6. Lead with Forecasts in screenshots, include Planner, and describe the independent app in the listing.
7. Suggested review notes:

> OmniQueue is an independent app that opens to a map of ten theme parks. There is no login. In Forecasts, pan the map or jump to a park, then use today’s timeline to view recorded waits and predictions. Switch to Planner for Disneyland ride preferences and on-device recommendations. Set your current Disneyland stop in Me.

OmniQueue is not affiliated with, authorized by, or endorsed by The Walt Disney Company. Wait times are unofficial estimates powered by ThemeParks.wiki.
