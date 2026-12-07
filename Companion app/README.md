# OmniQueue Companion (iOS)

OmniQueue opens to **Park Map**, with a MapKit preview for the parks in the Python wait-time lab. Tap the park name in the preview or the pin button in full screen to switch parks. The preview shows operating hours below the park name in the park’s time zone. Pan, rotate, tilt, or zoom directly on the map and tap a wait badge for attraction details. The scrubber shows opening and closing times in both map views. It moves through the focused park’s operating day and shows other visible parks’ waits at the same instant. **Now** returns to live waits. The attraction chart shows recorded waits, the current median forecast, and its 10th–90th percentile range. Displaying position and heading on the map uses optional Apple Maps location access. Native Apple Maps attribution stays visible and interactive.

**Map options** opens **Attractions** for the selected park, with searchable wait listings and attraction charts. **Settings** in the same menu contains appearance and support. When viewing Disneyland, it also offers a reset for saved route defaults.

The iOS interface is available in English, Spanish, French, German, Brazilian Portuguese, Japanese, Simplified Chinese, and Traditional Chinese. OmniQueue follows the language selected for the app in iOS Settings, or the device’s preferred language if there’s no app-specific choice. Times use the device’s regional format and the park’s local time zone. Park and attraction names are supplied by the park data feeds and bundled catalog.

The forecast service must include the current `legal_starts` logic: seasonal attractions absent from today’s collector catalog use the model’s existing UNKNOWN slots instead of blocking the entire park’s forecasts. Deploy the updated service as well as rebuilding the iOS app for the Universal forecast fix.

The app reads its park list from the forecast service, and live waits come from ThemeParks.wiki. New parks appear when the service publishes the catalog. Recorded waits depend on the collector, and forecasts and forecast-based routes require an active model for the park. Rebuild the iOS app to include new walkway snapshots.

### Lightning Lane drops

At a U.S. Disney park, open **Map options → Lightning Lane Drops** for the selected park’s observed same-day Multi Pass and Single Pass drops. Times are in the park’s time zone. Tap a repeating schedule to see its individual minutes. The guide includes crowd-level conditions, dated notes, and links to the timing sources. It uses bundled historical observations reviewed December 2, 2026. Release size and live availability vary.

### Forecast routes

On the full-screen map, tap the route icon above the bottom-right of the timeline to reveal **Plan Route** and **Ride Priorities**. Use **Plan Route** to choose a starting point, start time, and departure. Choose **Leave at a set time** to reach the park exit by your deadline, or **Stay as long as possible** to join a final queue before closing and finish the ride and walk out afterward. A future time selected on the timeline becomes the default start if there is no saved start time. Switch to **Ride Priorities** within the same sheet, open it from the map, or tap **Edit ride priority** on a ride’s wait chart. Set Skip, Low, Medium, or High inline, switch to fine scores from 0 to 100, and star must-dos. Search or filter the list, and sort by name, priority, or shortest wait. The app remembers the sort and scoring mode. Changes save immediately, including when you swipe down or tap **Done**. **Build Route** starts a new route. An open route reflects edits when you close the sheet. Each park’s preferences and visit settings stay on this device. At Disneyland the forecast route uses the saved Disneyland location, visit hours, priorities, must-dos, and completed rides as defaults.

The map route uses the [DP itinerary explorer](../Park/docs/dp-planner.md) in `Park/plan.py` as its reference. The Swift search uses the p90 wait forecast at each five-minute queue-entry opportunity, ride duration, a five-minute buffer, squared preference rewards, walking costs, and operating probability when supplied. The route includes every outstanding must-do and schedules queue entries during park hours using the available forecasts. The route panel shows the itinerary automatically. Swipe through the stops to see where to go and when. The search explores a fixed number of candidates at most and breaks ties consistently. The same forecast, visit settings, ride history, and starting time produce the same itinerary. Browse tied alternatives in **Route actions → Other routes**.

The app computes routes on-device from the downloaded forecast, attraction coordinates, and bundled OpenStreetMap walkways. The route starts and ends at the mapped entrance by default. Blue lines follow the original walkway vertices. Where a walkway is missing or an attraction is off the mapped network, the itinerary estimates walking time and the map leaves the gap open. Missing ride durations are estimated at five minutes, and attractions without locations can’t be scheduled. Tap a scheduled ride to show waits at its planned queue-entry time. The route summary shows that time while the slider is hidden. Open **Route actions → Show wait timeline** to scrub while viewing a route on the expanded map. Tap **Fit route** to bring the itinerary into view.

### Build

Open `OmniQueueCompanion.xcodeproj` in a current Xcode release with the iOS 17+ deployment target and select a Development Team for signing. Set the target’s user-defined `OMNIQUEUE_FORECAST_URL` build setting to the service’s HTTPS base URL.

The equivalent simulator build from this directory is:

```bash
xcodebuild -project OmniQueueCompanion.xcodeproj -scheme OmniQueueCompanion \
  -destination 'generic/platform=iOS Simulator' \
  OMNIQUEUE_FORECAST_URL="https://YOUR-SERVICE.onrender.com" build
```

Deploy the service, publish a model, and seed history before testing the park map. [Forecast service setup](../Wait%20Time%20Predictions/README.md#ios-forecast-service)

Xcode’s string catalogs in `OmniQueueCompanion/Resources` contain the app copy and the system location permission prompt. Use the scheme’s **App Language** and **App Region** options to preview a translation. Check route counts and park-local times alongside the map, route editor, settings, and Lightning Lane guide.

After Disneyland attraction or point-of-interest updates, regenerate the bundled Disneyland catalog from the repo root.

```bash
python3 "Companion app/export_park_data.py"
```

Refresh the iOS walkway snapshots separately with Python 3.9 or newer. The exporter bundles every selected OpenStreetMap way and its original node IDs, coordinates, and tags. Each snapshot records the extract bounds, the OpenStreetMap timestamp and the entrance node. Forecast routing uses pedestrian ways, respecting tagged access and direction. Walkway data is available under the Open Database License. [OpenStreetMap copyright and license](https://www.openstreetmap.org/copyright)

```bash
python3 "Companion app/export_walkways.py"
```

Run the Swift route regression tests from the repo root on macOS:

```bash
xcrun swiftc -O \
  "Companion app"/OmniQueueCompanion/Engine/{ForecastRouteSearch,ForecastClient,ForecastMapData,ThemeParkFeed,FuzzyMatch}.swift \
  "Companion app"/OmniQueueCompanion/Models/{PlannerMapRoute,ParkWalkRoutes,ParkCatalog,GuestState}.swift \
  "Companion app/Tests/ForecastRouteSearchTests.swift" -o /tmp/omniqueue-route-tests
/tmp/omniqueue-route-tests
```

## App Store Connect

These public site URLs are also linked from Settings and the disclaimer.

| Field | URL |
|-------|-----|
| Marketing | https://www.jacobscheff.com/OmniQueue |
| Privacy Policy | https://www.jacobscheff.com/OmniQueue#privacy |
| Support | https://www.jacobscheff.com/OmniQueue#support |

Bundle ID: `app.omniqueue` · Display name: OmniQueue · Category: Travel · Version `2.0` / build `2` · iPhone, iOS 17+.

Set a build number higher than the last uploaded build before archiving. In the archive, confirm the app dSYM UUID matches the app executable.

### Before Archive → Upload

1. Confirm the marketing / privacy / support pages above are live and open in Safari.
2. In Xcode: select the **Any iOS Device** destination → **Product → Archive** → **Distribute App → App Store Connect**.
3. Export compliance: the project sets `ITSAppUsesNonExemptEncryption = NO` (HTTPS only). Answer the Connect questionnaire the same way if asked again.
4. Review App Privacy responses and the privacy policy against the deployed service’s request logging and retention. Forecast requests contain the park and operating date. Guest preferences and visit history stay in on-device `UserDefaults`. Optional location and heading are used by Apple Maps and are not sent to the forecast service.
5. Age rating: no restricted content; travel utility.
6. Lead with Park Map in screenshots, show the route editor, and describe the independent app in the listing.
7. Suggested review notes:

> OmniQueue is an independent theme park map with no login. Tap the park name to switch parks, then use the timeline to view today’s recorded waits and predictions. Tap Plan Route or Ride priorities to customize an on-device itinerary for the selected park.

OmniQueue is not affiliated with, authorized by, or endorsed by The Walt Disney Company. Wait times are unofficial estimates powered by ThemeParks.wiki.
