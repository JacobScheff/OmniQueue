# Wait time predictions

See the [Disneyland hybrid experiment](reports/disneyland-hybrid.md) for results, local training and replay commands, or the [original feasibility study](reports/disneyland-hybrid-plan.md) for the simulator audit and proposed tests.

## iOS forecast service

The iOS forecast API uses Render's Free web service and Firestore's free quota. It reads five-minute observations from the existing Vercel collector and executes the same PyTorch prediction code as the local lab. Firestore stores model checkpoints, activation metadata, and the wait history. Days sourced from the live collector can appear in the app. The paid, mixed-source, and unlabeled archive stays private for internal use.

The forecast service caches recent results in memory. Firestore keeps the first live forecast issued for each park's operating day. Historical requests can show that saved forecast or replay another start with the currently published model. This limits archive growth on Firestore's 1 GiB free tier. Forecast snapshots include each attraction’s p10, p50, and p90 waits and its operating probability when the model supplies one. The mobile route search uses p90 and operating probability on-device.

For forecasts and map display, missing opening slots use the first recorded wait or status in the same operating session. For example, if the 8:00 reading is missing and the first reading arrives at 8:05, the earliest forecast starts at 8:10. The four-slot daily limit for missing snapshots includes opening gaps. Individual rides can also use their first reading after up to four missing opening slots. The app marks estimated snapshots as interpolated. Replays require the source readings to precede the forecast start. This opening repair leaves the archive, event schedules and training data unchanged.

After a scheduled break, the same opening rules apply again. A reading from the earlier session cannot fill the reopening gap. The mobile API omits predictions during scheduled breaks, and the local map shows those gaps on the timeline. Forecasts can start once the preceding five-minute slot is in the same operating session and the required history is available.

If a Firestore write fails, the running service keeps the first live forecast in memory and retries on the next live request for that park and operating day. A restart clears pending retries. If a coordinate refresh fails, the service keeps the last good coordinates and retries on a request after one minute.

### Model publication

Install `requirements-model.txt` in the same Python environment you use to run the lab. On Windows with an uv-managed virtual environment, run `uv pip install --python .venv/Scripts/python.exe -r requirements-model.txt` from this directory. Use Application Default Credentials with Firestore write access, then publish a saved run from **iOS Models** or from the Data & models workshop. Publishing uses that run's best validation checkpoint. A run trained with validation disabled has its final checkpoint as its only publishable artifact. The lab runs a CPU sample forecast and verifies the chunks uploaded to Firestore before updating the park's single active iOS model.

```powershell
python -m ml.forecast_admin publish --park disneyland --checkpoint path/to/best.pt
python -m ml.forecast_admin activate --park disneyland --version FULL_PUBLISHED_VERSION
```

The second command reactivates an existing published version after checking its checksum again.

Open **iOS Models** in the lab to check every park at once. The page lists saved runs separately, groups each run's best and latest slots, and shows the one active published version per park. **Publish best** replaces that park's current iOS selection and keeps previous versions available for rollback. Local publishing uses the repository's Firebase project by default. Set `GOOGLE_CLOUD_PROJECT` to switch to a staging project.

### Render Free

1. Sync the repository's `render.yaml` from the branch containing the forecast service in a free Render workspace. The blueprint includes `omniqueue-forecasts`. For manual setup, create a Free Docker web service with `Wait Time Predictions` as its root directory and `/health` as its health check.
2. Set `GOOGLE_CLOUD_PROJECT` to `omniqueue-9ce1b` and enter a dedicated Google service-account JSON key as the `FIRESTORE_SERVICE_ACCOUNT_JSON` secret in Render. The hosting identity needs Firestore read access and permission to create issued forecasts. Keep publisher credentials in the local lab.
3. Check `/health`, `/v1/parks`, and the day and forecast endpoints with a published model. Set Render's HTTPS service URL in the iOS target as described in the [companion README](../Companion%20app/README.md).

Render spins down free web services after inactivity. A first request can take about a minute, and monthly free compute hours are shared within the workspace. The collector continues on its existing Vercel schedule. [Render free web service limits](https://render.com/docs/free)

## Local lab

The ML code and interactive map are in `ml/`. Start the shared park lab from this folder:

```powershell
.venv/Scripts/python.exe app.py --device auto
```

Or use `python app.py --device auto` with an interpreter containing `requirements-model.txt`. The lab opens at `http://127.0.0.1:8766`. The **Park** menu includes the Disney and Universal parks, Knott's Berry Farm, SeaWorld San Diego, SeaWorld Orlando, Six Flags Magic Mountain, Six Flags Discovery Kingdom, Busch Gardens Tampa Bay, Cedar Point, Dollywood, and Hersheypark. Each park has independent dates, raw history, attraction coordinates, trained models, and model selection. Each park uses its local time zone. The aerial map can fall back to streets if imagery is unavailable.

**Data & models** opens a full-width model workshop. Name a new model, choose the maximum epochs and train/validation/test percentages, and review the randomized whole-day counts, ranges and exact date assignments before starting. Each run saves separately, so new training never overwrites an earlier named run. With validation enabled, the best validation checkpoint and latest completed epoch are saved automatically; without validation, the final training epoch is saved. **Use this model for forecasts when training finishes** is checked by default; uncheck it to keep the current map model active.

Choose a saved model to inspect its name, epoch, training range and split counts. **Use for forecasts** explicitly activates it and returns to the map; merely selecting a model leaves the map unchanged. New runs use seeded random day splits; existing models retain their original saved splits until retrained. The active model is remembered separately for each park across app restarts. **Save a named copy** preserves a selected best/latest checkpoint under another name without switching the map automatically. Existing Best/Latest/Saved slots remain accessible as earlier models.

**Move model to Deleted** moves a named run's best/latest checkpoints and test reports into `checkpoints/<park>/deleted/<deletion-id>/`. Earlier checkpoint slots move only the selected checkpoint and its report. Expand **Deleted models** and choose **Restore** to return files to the library, then **Use for forecasts** to activate them. Deleting an active model pauses forecasts and remembers that choice after restarting. Restoration never overwrites an existing model. Back up the entire park checkpoint folder to preserve models, deleted files, and their recovery manifests.

**Evaluate test split** evaluates exactly the test dates saved inside the selected checkpoint, even after more data is downloaded. It never trains or updates weights and rejects overlapping/missing saved splits. Results show accuracy, MAE, MSE (squared minutes), RMSE and numeric-pair coverage at each forecast horizon, plus the exact held-out dates. The complete report is saved alongside that model and displayed again when selected. Reports are ignored if the model file has changed. Models without a test split need a new training run with a nonzero test percentage before testing.

**Stop & discard model** stops queued or running UI training and removes that unfinished run, including its best/latest checkpoints and temporary save files. It keeps the previously active model selected and retains the job log. Completed models cannot be discarded through this training control.

Training and evaluation automatically expand a large log console with epoch/test-day progress, elapsed time, follow/pause output, and a full-log download. **Show model controls** returns to the forms while a job runs; the job keeps logging. Jobs run sequentially, and other parks remain browsable. Keep the server open until the job finishes.

Use **Refresh live data for all parks** under **Data & models** to refresh recent Firebase snapshots across every supported park in one job. Up to four parks refresh concurrently. The button shows how many parks have been processed and identifies any that failed. It does not download historical wait times. Under **Refresh park data**, **Refresh live** does the same for the selected park. The history buttons require confirmation: **Refresh all data** downloads uncached paid history and recent Firestore observations, and **Re-fetch history** also replaces cached API downloads. Refreshing does not train a model.

Data remains in `data/<park>/waits.json.gz`, raw history in `data/<park>/themeparks-history/`, and coordinates in `data/<park>/attraction_locations.json`. New named models use `checkpoints/<park>/runs/<run-id>/best.pt` and `best.latest.pt`; test reports use `.test.json`, and complete job logs are under `data/<park>/jobs/`. `checkpoints/<park>/active-model.json` remembers the model used by the UI. The **Where files are stored** section shows the absolute local paths for the selected park. Main datasets and raw daily history are gzip-compressed JSON; `.pt` checkpoints contain PyTorch weights, architecture settings, ride IDs, the seed and exact train/validation/test dates. Model training does not upload weights to Firebase. Existing `waits.pt`, `waits.latest.pt` and `waits.saved.pt` remain available. On first use, legacy Disneyland files are copied into its park folders without overwriting newer files. Models containing excluded untimed attractions require a new training run.

Command-line equivalents accept `--park` with `disneyland`, `california-adventure`, `magic-kingdom`, `animal-kingdom`, `hollywood-studios`, `epcot`, `universal-studios-hollywood`, `universal-studios-florida`, `islands-of-adventure`, or `epic-universe`:

```powershell
python ml/data.py --park epcot
python ml/data.py --park epcot --history-only
python ml/data.py --park epcot --live-only
python ml/train.py --park epcot --device auto --epochs 200
python ml/visualize.py --park epcot --device auto
python ml/run.py 18:00 --park epcot
python ml/test.py --park epcot
```

The existing ThemeParks.wiki key file and `THEMEPARKS_API_KEY` continue to work. Firestore uses `CREDENTIALS`, defaults to `credentials/credentials.json` if present, then tries `FIRESTORE_SERVICE_ACCOUNT_JSON` or Google application credentials. Redeploy the collector to include all supported parks in the existing five-minute scheduler call, or use `?park=epcot` to collect one. `GET /api/collect` lists the active park slugs. Collection uses authenticated POST. If `COLLECTOR_PARKS` is set in production, include the new slugs or remove that override.

After deployment, wait 6–7 minutes and verify scheduled Firebase collection before backfilling recent gaps. New parks can stay empty until **Refresh all data** is clicked. For a permanent handoff, run `python ml/data.py --park epic-universe --firestore-start-date YYYY-MM-DD` with the first operating date owned by the collector. This stores `firestore_start_date` in that park's dataset. ThemeParks.wiki backfills stop before that date, including during **Re-fetch history**; new dates refresh from Firebase. The recent retrievable API tail can fill older gaps before the archive is finalized, but those API-only days remain provisional and excluded from training until a later history refresh finalizes them. **Refresh live** never queries before the handoff. The marker cannot be changed accidentally by rerunning the command with another date. A park that is closed begins recording at its next published opening; waiting does not manufacture observations outside operating hours.

For a handoff partway through an operating day, the local cache can retain a one-time historical prefix with an exclusive `history_before` UTC bucket boundary. Subsequent Firebase refreshes preserve only that older prefix and replace the entire newer tail from Firebase; historical values cannot fill missing new buckets. California Adventure's November 21, 2026 prefix ends before 21:35 Pacific, when the production collector first recorded that park. Initial history downloads for the remaining new parks are left to the user's **Refresh all data** action. Refreshing data never retrains models.

The downloader obtains each park's actual archive bounds and the key's history allowance, shares a persistent local budget of 600 REST requests/minute and 1,200 history requests/hour across runs, honors Retry-After, and retries transient failures. A full multi-park initial download may pause for hourly quota recovery; cached days and raw responses survive interruption. Other programs using the same key can still consume quota. Only currently listed attractions with archived standby-queue coverage enter newly imported history; curated untimed-attraction exclusions also apply. Temporary downtime/refurbishment of a wait-bearing ride remains useful data.

New training runs learn CLOSED as an output and save an outage-duration estimate fitted only on training days. The ride-specific estimate gives the probability of reopening in the next five minutes, conditional on how long it has already been DOWN. Sparse observations borrow evidence from other rides. Only observed operating-to-DOWN onsets establish training durations; session breaks, interpolated/unknown observations, and DOWN-to-CLOSED changes censor them. An outage already underway at the first history tick has an unknown onset, so its observed age is a lower bound.

CLOSED probabilities come from the neural head. For v3 and v4, direct horizon probabilities already describe future availability. Generated DOWN predictions never start a second outage-duration process. If the last actual observation is DOWN, its remaining survival probability provides a floor for DOWN probability, conditional on not becoming CLOSED. That floor decays from the observed outage age without resetting on generated states. This inference correction works with existing v3 checkpoints without retraining. Autoregressive v1/v2 models retain their conditional reopening policy and median remaining-duration decoding during evaluation.

For v3 and v4, the map, terminal and held-out evaluator use exact probabilities and the same causal availability decoder. Starting from the last observed status, a predicted operating ride becomes unavailable at 65% combined DOWN/CLOSED probability. An unavailable ride reopens at 35% or less. Between those thresholds it keeps its previous availability. Switching DOWN/CLOSED labels also requires 65% of the unavailable probability. These defaults are in `ml/availability.py`. They suppress uncertain switching without imposing a minimum outage length. They trade sensitivity for fewer speculative breakdowns, so probability and missed-outage metrics should be reviewed alongside false alarms. The displayed wait is the exact median conditional on operating, with exact p10/p90 bounds. DOWN and CLOSED probabilities remain separate and are never replaced with the decoded labels. Direct forecasts do not depend on the sample count or random seed. Older autoregressive map forecasts retain their sampled majority policy. Saved reports from an earlier inference-policy version are hidden until **Evaluate test split** is run again.

An exact raw operating wait of **13 minutes means 5 minutes**. This conversion happens before five-minute rounding; 12 and 14 are rounded normally. Existing token caches cannot distinguish a former 13 from a genuine 15. Rebuild imported days offline with `python ml/backfill.py --reencode-cache` (using saved raw history, with a backup), then refresh collected days with `python ml/data.py --refresh` using Firestore credentials. Retrain after rebuilding the cache.

```text
ml/
  config.py   settings
  data.py     fetch, save, and prepare the dataset
  model.py    causal ride GRU, cross-ride attention, direct horizon forecasts
  train.py    training on complete days
  test.py     evaluate held-out complete days
  run.py      forecasts from a trained checkpoint
  visualize.py local interactive wait-time map
  visualizer/  map HTML, JavaScript, and styles
```

Edit `ml/config.py` to set dates, credentials, paths, and model settings. Run the following commands from `Wait Time Predictions`. Dataset and checkpoint paths default to this folder regardless of where Python is launched.

Fetch and cache historical API observations and recent Firestore observations for training and prediction.

```powershell
python ml/data.py
```

Leave `START_DATE = None` for the full paid history window, or set it and optionally `END_DATE` to restrict dates. Set `CREDENTIALS` in the config if needed. `END_DATE = None` includes today. Credentials can also come from `FIRESTORE_SERVICE_ACCOUNT_JSON` or Google application default credentials. Completed days and finished incomplete days are cached. Current-day observations refresh once per five-minute bucket, with a final read after closing. Set `REFRESH = True` to recheck the configured date range.

To add history from before your collector started, save a ThemeParks.wiki API key in `credentials/themeparks-api-key.txt` (only the key), or set `THEMEPARKS_API_KEY`, then run:

```powershell
python ml/backfill.py
```

The backfill reads the key's permitted history window and downloads finalized history for the selected park through the archive's recorded date, which can trail live data by several days. Completed API imports are reused unless `--refresh` is passed. Better complete local observations are preserved if an API response is incomplete. The original dataset is backed up before the first write, and raw responses are cached under `data/<park>/themeparks-history/` so interrupted runs can resume. Optional `--since YYYY-MM-DD` and `--until YYYY-MM-DD` restrict the operating dates. Key files, raw responses, and dataset backups are excluded from Git.

Historical change records are sampled onto the published operating schedule every five minutes, using only the latest state at or before each tick. The API's opening state supplies unchanged values; missing observations remain missing, and degraded opening states stop the import. Operating days that cross midnight use both calendar days. Imported days carry source and sampling metadata and train alongside collected days automatically; no change to the Firestore export start date is needed. The importer selects currently listed attractions with archived standby queues, applies untimed-attraction exclusions, and uses the names in each historical response. Source archive gaps may still exist even when every reconstructed bucket is present. History API: [ThemeParks.wiki](https://www.themeparks.wiki/api).

The exporter shows days checked, elapsed time, estimated time remaining, and its current stage. While reading Firestore, it reports received snapshots against the day's expected count. The first export can take several minutes depending on the number of days, authentication, and network latency. Fully cached exports finish quickly. Each finished day is saved, so a restarted export reuses that work.

An empty Firestore response records an incomplete day and moves on. Firestore reads use a 30-second request timeout with automatic query retries disabled. A failed request reports its error and leaves that day uncached so it can be retried on the next run.

Set `TRAIN_SPLIT`, `VAL_SPLIT`, and `TEST_SPLIT` in `ml/config.py` (defaults: `0.70`, `0.15`, `0.15`, summing to 1). By default, complete operating days are randomly assigned to train, validation and test using `SEED` (default 42). The same dates, fractions and seed reproduce the same assignment regardless of input order. Each operating day keeps its observations in time order. A day is assigned to only one group, including any operating hours past midnight. Counts are rounded to whole days, with at least one day per enabled split. The default requires at least three complete days with two snapshots each. Incomplete days are excluded. Set a holdout fraction to zero to disable that group.

Use `--chronological` to reserve the latest whole days for testing and the preceding block for validation. Only rides with numeric waits in the training period enter the model. A ride first reporting waits in a later block will be absent from that checkpoint.

Train the model and print training and validation NLL loss, token accuracy, and the validation forecast objective after each epoch. Only training days update weights, and the attraction catalog comes from training days. With validation enabled, `CHECKPOINT` contains the weights with the best validation forecast objective. `waits.latest.pt` retains the latest completed epoch for recovery and inspection. Without validation, `CHECKPOINT` retains the final epoch. `EARLY_STOPPING_PATIENCE` stops an unproductive run after 10 epochs without improvement by default. Set it to zero to disable early stopping.

Each checkpoint is written to a `.pt.tmp` file before replacing its destination. If Windows temporarily locks either file, replacement retries for up to 10 seconds. If it still fails, training stops with recovery instructions and preserves the completed `.tmp` checkpoint alongside the previous checkpoint. Once the lock clears, move the `.tmp` file over its destination before starting another training run to keep that completed epoch. Training starts from scratch each run; it does not resume from the saved checkpoint.

Walt Disney World Railroad stations with archived standby waits are eligible for forecast training. For a Magic Kingdom cache built before the railroad was included, use **Re-fetch history** to restore those observations before training a new model.

`ml/attractions.py` excludes the Treehouse, Explorer Canoes, Monorail, Donald's Duck Pond, Frontierland Shootin' Exposition, Goofy's yard, Great Moments with Mr. Lincoln, Main Street Cinema and Vehicles, Minnie's House, Opera House and both A Magical Life listings, Pixar Short Film Spotlight, Sailing Ship Columbia, Sleeping Beauty Castle Walkthrough, Disney Gallery, and Tiki Room. These attractions never enter new models as inputs or targets and are hidden from the interactive map, including recorded waits. Raw collected data stays intact. Existing checkpoints containing these attractions require retraining with `python ml/train.py` before forecasting or testing; removing output rows alone would leave them influencing other rides.

```powershell
python ml/train.py
```

Evaluate the active published checkpoint for every park on its held-out test days:

```powershell
python ml/test.py --output published-test-results.json
```

The evaluator reads and verifies the published checkpoints from Firestore using the same project and credentials as model publication. Each park uses its local `data/<park>/waits.json.gz` dataset. The run logs parks with no published model as skipped. A checkpoint download, dataset, or evaluation error is reported for the affected park, and the command exits with a nonzero status after evaluating the other parks. The optional JSON report includes each park's status and the evaluated model's name, version, checksum, and metrics.

The terminal shows one progress bar per park, measured in completed test days. Redirected output saves one progress line per park. After the run, the evaluator prints the full results for each successful park and the overall accuracy at each horizon. Overall accuracy divides the total correct predictions by the total scored predictions across evaluated parks. The JSON report includes those pooled counts and accuracies.

Use `--park epcot` to evaluate only EPCOT's published model. Use `--park epcot --checkpoint path/to/best.pt` to evaluate a local checkpoint, such as a run you have just trained.

The evaluator uses the exact test dates saved in the checkpoint, even after the dataset grows or split settings change. It verifies that test dates overlap neither training nor validation and evaluates without updating the model. Older checkpoints without saved holdouts require retraining before testing. Missing saved test days raise an error instead of silently changing the test set.

`test.py` reports forecast accuracy and mean absolute wait-time error (MAE) separately at **5, 15 and 30 minutes and 1, 2, 4, 6, 8, and 10 hours** ahead. Displayed horizons use minutes below one hour and hours thereafter. Returned `horizons` dictionary keys remain in minutes. Each eligible five-minute observation in a test day starts a new forecast using the full observed prefix through that origin. V3 and v4 use the normal one-step head at five minutes and query that fixed prefix's recurrent state directly for longer leads, conditioned on lead time and known future calendar features. No later actual wait/status observation enters a forecast. Their evaluator and map share exact probabilities, conditional median waits, and availability hysteresis. Older architectures continue to feed their most likely predictions back autoregressively during evaluation and sample paths in `run.py`. All use the same supported output classes, outage-duration estimates, and refurbishment/unobserved-attraction locks. `BATCH_SIZE` controls how many forecast origins are scored together.

Each forecast horizon must fit inside a continuous operating session in the recorded day. Forecasts that cross scheduled breaks or extend past its final observation are excluded. Overnight hours within the same operating day remain eligible. An origin is excluded while an interpolated history tick needs an endpoint later than that origin. Short days can contribute to shorter horizons; unavailable horizons display N/A. The output includes each horizon's forecast count because longer horizons have fewer eligible origins.

Held-out tests for v3 and v4 batch independent days and future leads together on the selected device. Each group uses one causal history pass, with separate recurrent states for each day. Forecast origins from different days then share model queries. Defaults are `TEST_DAY_BATCH_SIZE = 4` and `TEST_HORIZON_BATCH_SIZE = 8` in `ml/config.py`, while `BATCH_SIZE` caps forecast origins per query. These limits bound GPU memory use rather than launching a separate model process for every day. The UI's **Evaluate test split** uses these defaults automatically. CLI overrides are `python ml/test.py --park disneyland --day-batch-size 4 --horizon-batch-size 8`. Completion progress still counts individual saved test days. Batching preserves the forecast policy, exact saved splits, session/interpolation exclusions, and transition scoring. Small GPU floating-point differences between batch shapes can move nearly tied median waits across a five-minute bucket boundary. Older autoregressive checkpoints retain their sequential evaluator.

Accuracy is exact token accuracy at the requested lead time, pooled over ride/forecast pairs with actual numeric wait, overflow, or DOWN targets. Actual CLOSED, REFURBISHMENT, UNKNOWN, and attractions absent from the training catalog are excluded. Wait-time errors require both actual and predicted tokens to be numeric waits from 0 through 300 minutes; `300+` overflow and status tokens have no exact numeric wait. Each horizon prints accuracy, MAE, mean squared error (MSE, in squared minutes), RMSE, signed mean bias (`predicted - actual`), and eligible numeric pair count out of all actual numeric waits. Error statistics include zero-error matches and use the quantized five-minute tokens. Detailed quartiles, population standard deviations, and over/underprediction statistics remain available in `evaluate()`'s returned `horizons[minutes]["wait_errors"]` dictionary; `mse_minutes_squared` holds MSE. Individual ride/time error listings are omitted. Training and validation metrics printed during training remain one-step predictions using observed history.

A closure/reopening timing summary appears only at the end of the report. A closure is an operating wait (including overflow) changing to DOWN or CLOSED; reopening is the reverse. For each eligible ride/forecast origin, the evaluator compares the next actual and predicted transition within the same observed window, up to 10 hours. It reports exact five-minute-bucket accuracy out of actual events, mean absolute timing error and signed timing bias for matched events, matched/actual counts, missed events, and false alarms. Positive bias means late; negative means early. Counts represent forecast opportunities, so the same outage can appear from multiple origins. Timing coverage ends at scheduled breaks, the end of the day, or unknown, refurbishment, or interpolated observations; these cannot establish observed event times. No event is inferred before the first observation or after closing. DOWN-to-CLOSED changes remain unavailable and do not count as reopening. These metrics are returned under `evaluate()["transitions"]["closing" or "reopening"]`. All architectures use the production availability policy. CLOSED is a supported output for newly trained checkpoints.

Select the replay day and the park-local time at which predictions begin in `ml/config.py`.

```python
PREDICT_DAY = "2026-11-11"
PREDICT_START_TIME = "12:00"
```

To print the prediction at a particular park-local time using the saved checkpoint, pass that time to the prediction script.

```powershell
python ml/run.py 18:00
```

The argument is the time to display. With `PREDICT_START_TIME = "17:00"`, `python ml/run.py 18:00` uses real observations through 16:55, generates every five-minute forecast from 17:00 through 18:00, and prints the 18:00 prediction. The requested time must be at or after the configured prediction start. It can extend beyond the configured `STEPS` horizon.

`PREDICT_DAY = None` uses the latest cached day, including an incomplete current day. For a noon start, observed data from opening through 11:55 is the history. The noon tick and every following tick are forecasts from that cutoff. Every scheduled observation from opening up to that cutoff must be present or eligible for interpolation using endpoints before the cutoff. An unresolved missing bucket or attraction observation raises an error before forecasting. Later missing observations are allowed. Published schedules distinguish scheduled breaks from missing data. Explicit UNKNOWN statuses and unavailable standby waits remain valid source observations. Later actual wait and status observations are excluded from the forecast input. Times between five-minute buckets round up to the next bucket, and the preceding start bucket must contain an observation. Clock times before opening refer to the following overnight portion of the selected operating day.

For programmatic `predict()` calls, `STEPS = None` forecasts through the final scheduled tick of that day. Set `STEPS = 24` for a two-hour forecast. When the scheduled day has ended, the fallback horizon is two hours. `PREDICT_START_TIME = None` starts immediately after the final observation. Predictions print directly in the terminal, grouped by park-local time, with each ride's median wait, p10/p90 waits, DOWN probability, or refurbishment/unknown status. Optional `HISTORY` accepts that day's observed snapshots in the archive viewer's JSON response format. This file must include `expected_timestamps` or have a matching day or published schedule in the local cache so history completeness can be checked.

`DEVICE = "auto"` uses an available NVIDIA GPU. Set it to `"cuda"` to require the GPU or `"cpu"` to use the CPU. `EPOCHS`, `BATCH_SIZE`, and the other training settings are in the same config file. Training uses 16 full operating days per batch by default. Override this with `--batch-size`. Prediction uses the model size stored in the checkpoint and always consumes the full observed day.

## Interactive map

Launch the local map from this folder, using the same Python environment as training:

```powershell
python ml/visualize.py
```

The program opens [the local visualizer](http://127.0.0.1:8766) in your browser. It reads the dataset saved by `ml/data.py` and the checkpoint saved by `ml/train.py`; no Firestore credentials or additional Python packages are required for visualization. You can browse recorded waits without a checkpoint. Run the exporter again and reload the page to include newly collected data.

The coverage card shows the actual oldest and newest cached observations, complete and partial day counts, gaps inside that range, and a clickable monthly overview. Empty collection attempts do not extend the displayed range. In **Explore & forecast**, type an operating date or expand **Browse calendar** to jump by month and year. Green dates have complete data, amber dates are partial, and uncached dates are disabled. Previous/next skips to the next cached date; **Latest available** and **Earliest available** jump to the archive endpoints. The calendar supports archives spanning multiple years.

Choose a **Start predicting at** time (or a time preset), then click **Generate forecast**. Recorded waits remain visible until you explicitly generate a forecast. Data refresh, training, model slots and job logs are under **Data & models**. The initial selection uses `PREDICT_DAY` and `PREDICT_START_TIME` from `ml/config.py`. Select **View on map** directly or drag the bottom slider in five-minute steps. Play advances the timeline automatically. The visualizer generates through the final scheduled tick once per day/start selection, so dragging the slider does not run the model again. Times between buckets round up. All controls use the selected park's local time, including the overnight portion of an operating day.

To see how a ride's forecast changed throughout the day, select the ride and click **Precompute all starts**. When it finishes, the slider switches to **Forecast start**. Drag it, step with the arrows, or press Play to move the purple start marker and update the forecast while keeping the map time fixed. Only five-minute starts with usable earlier history are included. Switch **Slider** back to **Map time** to explore a single forecast. The browser keeps all rides' forecasts until you reload the day, change parks or switch models.

Green solid pins show **recorded data** before the prediction start. Purple dashed pins show **model predictions** at and after the start, even when later actual observations exist in the cache. Amber pins identify **interpolated data**. Missing observations and scheduled breaks have explicit labels. An interpolation that needs an endpoint at or after the forecast start cannot enter prediction history. Unresolved earlier gaps produce an error; move the start to a valid history boundary or refresh the dataset.

When a recorded actual is available for the same ride and time, a badge beside the predicted wait shows the signed error (**predicted − recorded**): yellow for 0–5 minutes of absolute error, orange for 6–15, and red above 15. Wait/status token mismatches (including a numeric wait versus Closed or Down) are red; matching status or `300+` tokens show **Match**. Overflow (`300+`) comparisons never invent an exact minute error. Hover a badge or select the ride to see the recorded value. Missing, unknown, and interpolated actuals are excluded. These comparisons only affect the display and never enter prediction history.

Pan and zoom the map, search or sort the attraction list, and select a ride to see its wait history, forecast, p10/p90 interval, and chance of being down. Predicted waits are medians conditional on operating; the down probability is reported separately. The map uses [Leaflet](https://leafletjs.com/reference-1.9.4.html), public [Esri World Imagery](https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer), and an optional [OpenStreetMap](https://www.openstreetmap.org/copyright) street layer. These layers require no API key. The aerial layer covers both Anaheim and Orlando through native zoom 19, with additional zoom available for viewing markers. Imagery is a geographic backdrop and does not match the selected historical day. Internet access is needed for map tiles and the Leaflet library. Public attraction coordinates from [ThemeParks.wiki](https://api.themeparks.wiki/docs/v1/) are cached in `data/<park>/attraction_locations.json`; attractions without coordinates remain available in the list. Only public map/coordinate requests leave the machine; forecasting uses the local dataset and checkpoint.

Clicking an attraction opens a large centered detail panel with an expanded chart. The panel fits the viewport on smaller screens. When recorded waits are available during a forecast, the graph overlays them in translucent green above the dashed purple forecast. Both curves share the same time and wait scales. Recorded points match the selected attraction and exact five-minute timestamp. Missing, interpolated, overflow and unavailable waits leave gaps in the overlay.

Map zoom buttons use quarter-level steps. Mouse-wheel zoom uses Leaflet's normal sensitivity and event timing, with quarter-level snapping and animated transitions.

Optional launch settings:

```powershell
python ml/visualize.py --device auto --samples 100 --port 8766
python ml/visualize.py --park epcot --device auto
python ml/visualize.py --refresh-locations --no-browser
```

The server listens only on `127.0.0.1`. Press Ctrl+C in the terminal to stop it. Device, samples, seed, and temperature default to `ml/config.py`. Day and start selections in the browser do not change the config file.

## One-time setup

From this folder, create and activate a Python environment, then install dependencies. The CUDA 12.8 build was verified on the RTX 5080. Other builds are listed in the [PyTorch installation guide](https://pytorch.org/get-started/locally/).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install "torch>=2.7,<3" --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-model.txt
```

Activate this environment when opening a new terminal. The collector's separate `requirements.txt` keeps its deployment dependencies small.

## How it works

The cache stores complete operating days in `days` and incomplete days in `incomplete_days`. Both retain their timestamps, ride metadata, and token rows. New records also store every expected timestamp from the published operating schedule. Missing attraction observations have a distinct internal missing marker, separate from an explicit UNKNOWN status. Incomplete days retain their reason and refresh metadata.

A day enters the training group after closing when every scheduled five-minute bucket and attraction observation is present, including eligible interpolated ticks. When one to four scheduled ticks are missing through the latest observation, interior gaps are filled by linear interpolation between the known waits immediately before and after each gap. Later scheduled ticks do not count toward this limit, so in-progress days can be repaired before closing. Previously interpolated ticks count toward the daily limit across refreshes. Interpolated waits round to the nearest five minutes, with halfway values rounded up. Status and overflow categories use the nearer endpoint (the later endpoint on a tie). Missing opening or closing ticks, gaps across scheduled breaks, and missing attraction observations are not filled. Days with five or more elapsed missing ticks remain incomplete. The cache records each interpolated tick's endpoints, and forecasts reject history that would require an endpoint at or after the prediction start. Running `python ml/data.py` also repairs eligible cached incomplete days in the configured date range without refetching them.

Incomplete and in-progress days remain available to `run.py`. Sessions are grouped by local opening date and include hours past midnight. Writes are atomic, and fetch failures preserve saved data. Old rejected days are fetched again once to recover observations discarded by earlier versions of the exporter. Existing complete-day records and trained checkpoints remain usable. An attraction omitted by the source for an entire day cannot be detected from this archive.

New training runs use `ride_horizon_v4`. This keeps the v3 direct forecast model and adds the opening show schedule to both the observed history and the future lead queries. A shared GRU maintains a separate 128-unit learned state for each ride. Inputs combine 64-dimensional token and ride-ID embeddings, six next-tick clock and date features, 36 show features and five numeric features. Those five are normalized wait, a numeric-wait flag, the latest wait change, a valid-change flag, and log-scaled token persistence. Two additional state channels retain the last token and its capped run length, so streaming and full-day encoding produce the same results. A masked mean of the park's current ride embeddings enters each ride's GRU input, letting it remember earlier conditions at other rides. Two attention blocks with four heads then compare the recurrent ride states at the same tick. Future ride observations never enter these operations.

### Opening show schedules

V4 counts scheduled starts for parades, cavalcades, fireworks, headline shows, projections and other shows. The headline group includes Fantasmic! at Disneyland and shows such as Festival of the Lion King at Animal Kingdom and WaterWorld at Universal Studios Hollywood. Each group contributes a daily total and five counts relative to the forecast time. The windows span 90 to 30 minutes before a start, the final 30 minutes before it, and 0–20, 20–45 and 45–90 minutes afterward. Each window includes its lower boundary. The new weights start at zero.

The [collector](wait-time-collector.md) records the schedule in the opening wait snapshot. A cached day or history JSON may carry the same `event_schedule` object. For older data, v4 can read a local `event-calendar.json` beside `waits.json.gz`. It must use version 1, the matching `park_id`, policy `frozen_before_first_observation` and a `days` map keyed by local opening date. An embedded schedule takes priority. Late schedule updates are ignored. Missing or empty programs give 36 zeros, and `ml.run.predict` reports `event_schedule_used`. Older models keep their original inputs.

The [Disneyland v4 evaluation](reports/disneyland-v4.md) includes the choices behind this version and commands for a paired comparison.

### Adding schedules to an existing park model

New history imports replay the last show listing available at the first wait tick, using the local opening date even when the park stays open after midnight. The collector uses the same title classification for live listings. Both paths discard stale showtimes and deduplicate starts within a group. Schedule changes after opening are ignored for the rest of that operating day.

For parks with local `themeparks-history` files, `--cache-shows` fills missing calendar dates without network calls or changes to the wait data. The [multi-park results](reports/parks-v4.md) show how many dates had usable listings and how the models performed.

To adapt a v3 checkpoint, set `$v3` to that park’s saved best model and `$v4` to a fresh destination. Run the commands in order from this directory.

```powershell
python -m ml.backfill --park epcot --cache-shows
python -m ml.fit_events --park epcot --baseline $v3 --checkpoint $v4 --device cpu --batch-size 6
python -m ml.compare_waits $v3 $v4 --park epcot --device cpu --primary-only --output data/epcot/paired.json
```

`ml.fit_events` imports the original rides, frozen model weights and exact train, validation and test dates. It trains only the new show columns in both projections. It selects the best validation objective over at most eight epochs by default, stopping after three epochs without improvement. Missing schedules have no learned effect. This produces an ordinary v4 checkpoint that works with existing forecast tools. For full training from scratch, use `ml.train`. Neither command activates or publishes the new model.

Paired reports include daily error totals. By default the comparison requires identical train, validation and test dates. Use `--common-holdout` to compare different splits on their test intersection, or `--future-dataset path/to/waits.json.gz` to check a separate cache containing only dates after both checkpoints. Both options still require the same park and ordered ride catalog.

Run `python -m ml.verify_waits` with one paired report per park, including regressions and ties. It groups daily errors by ISO calendar week, reports a one-sided 99% upper bound for the MAE change in minutes, and adjusts one-sided paired randomization p-values across parks with Holm’s method. Negative changes favor the candidate. Keep later dates separate as a check on whether the direction holds up.

### Forecasts and training targets

The output separates operating/DOWN/CLOSED probabilities from the wait distribution conditional on operating. That wait distribution mixes a learned local change distribution (-60 through +60 minutes in five-minute steps) with a global distribution over all wait buckets. A learned gate selects the balance; unavailable, unknown, and overflow inputs use the global head. Local changes accumulate probability at the zero and overflow boundaries. This provides a useful persistence and small-change prior while still allowing large changes and reopening at a different wait. `HIDDEN_SIZE`, `ATTENTION_BLOCKS`, `ATTENTION_HEADS`, and `DROPOUT` remain configurable; hidden size must be divisible by the head count.

For longer forecasts, a lead-conditioned MLP combines the observed origin's GRU state, token and ride-ID embeddings, future calendar, and three continuous lead features (linear, log, and inverse square root). Cross-ride attention and the structured output head produce each lead's distribution directly. This avoids the accumulation of errors from recursively feeding guessed waits back as observations. `HORIZON_STEPS` supervises five minutes through twelve hours by default; each lead draws `HORIZON_ORIGINS` random origins per training day and fixed, evenly spaced origins per validation day. Targets and calendar features are gathered at origin + lead, while the recurrent encoding stops at the origin. Entire windows must be continuous and unpadded. `HORIZON_WEIGHT` controls this loss alongside the ordinary next-tick loss. This follows the direct/recursive distinction in the [forecasting literature](https://proceedings.mlr.press/v32/taieb14.html).

The objective also includes an ordered numeric-wait loss. `ORDINAL_WEIGHT` controls a ranked probability score over the exact numeric wait buckets: a distant wrong wait costs more than an adjacent one. Statuses and overflow have no numeric distance and contribute only to NLL. This uses the ordering principle also discussed in [CORN](https://arxiv.org/abs/2111.08851); the implementation here uses a cumulative-distribution score rather than CORN's conditional classifiers.

Optional generated-input training is available for autoregressive models (`ROLLOUT_WEIGHT`, zero by default). For each day, `ROLLOUT_ORIGINS` observed prefixes branch into forecasts up to `ROLLOUT_STEPS` ticks long. After the first prediction, the model consumes its own sampled tokens and known future calendar features; actual future tokens are used only as loss targets. Recurrent gradients continue through the generated sequence. Windows crossing scheduled breaks or padding are excluded. Sampling uses the same supported statuses, refurbishment/unknown locks, and outage-duration policy as production. The weight ramps up over `ROLLOUT_WARMUP_EPOCHS`. Validation uses fixed origins, deterministic production decoding, and full loss weights from the start. The combined validation objective selects the best checkpoint without consulting test days. Choose `ride_transition_v2` or `ride_gru_attention_v1` and set `ORDINAL_WEIGHT` and `ROLLOUT_WEIGHT` to zero for a one-step NLL ablation.

The model predicts all rides together with one categorical output per ride. Tokens cover five-minute waits from 0 through 300, overflow, DOWN, CLOSED, REFURBISHMENT, and UNKNOWN. Wait, DOWN, and CLOSED targets contribute to new training runs' loss. Unknown statuses and missing standby waits remain UNKNOWN. Observed refurbishment flags stay locked throughout each forecast. In v3 and v4, `forecast()` samples availability and conditional waits with shared quantiles across future leads, preserving each lead's marginal probabilities while avoiding independent five-minute noise. The paths express correlated uncertainty across leads. The map and terminal use `forecast_probabilities()` directly. V1 and v2 retain autoregressive sampling.

Checkpoints save the architecture, attention settings, training objective, and selection metrics, so inference reconstructs the trained model independently of current config settings through `build_model()`. V1, v2, and older checkpoints without an architecture field remain supported. Changing config alone does not upgrade existing weights. Training saves to `CHECKPOINT`, so select a different path first if you want to keep old weights for comparison.

The earlier v3 checkpoint was selected at epoch 137 using 21 training and five validation days, then evaluated on the same four held-out days (November 14–17, 2026) as the previous 200-epoch v1 checkpoint. One/two/four-hour wait MAE changed from 6.17/7.22/8.79 to 5.22/5.59/6.21 minutes; four-hour exact token accuracy rose from 25.2% to 32.4%. Numeric-wait coverage fell from 99.3% to 96.0% at four hours. On the identical 14,414 ride/origin pairs where both models predict numeric waits, four-hour MAE still improves from 8.41 to 6.25 minutes (25.7%). Fifteen-minute accuracy is essentially unchanged. The local full results, shared-pair comparison, training log, and old weights are retained under `data/improvement-*.json`, `data/horizon-training.log`, and `data/waits-before-horizon-v3.pt`.

Availability remains a tradeoff: closing-event matches rise from 37 to 1,302 of 5,605 opportunities, but false alarms rise from 6 to 178. Reopening matches rise from 1,030 to 1,753 of 1,902, while matched-event timing MAE rises from 18.73 to 23.40 minutes and false alarms from 72 to 125. These timing MAEs use different matched cohorts. Four held-out days cannot establish general performance across seasons; additional operating days are needed to assess that.

Training uses only the training partition of complete days in `days`; `PREDICT_DAY` selects a replay and does not affect the split. Each day is a full sequence, with each next-tick prediction conditioned on all earlier observations from that day. Shorter days are padded in a batch and padded targets are excluded from loss. Interpolated ticks are masked to UNKNOWN in training inputs and targets, preventing future interpolation endpoints from entering a prefix and excluding invented targets. History carries across scheduled breaks, while transitions across those breaks are excluded from the five-minute prediction loss. Each epoch reports one-step NLL and accuracy separately from the combined forecast objective. Test days are scored only by `test.py`. `run.py` loads the selected checkpoint to generate predictions. Forecasts can extend past park closing.

Run the regression checks from this folder.

```powershell
python -m unittest discover -s tests -v
node --test tests/test_visualizer_errors.cjs
```
