"""Local park management jobs. Network/data work runs outside the HTTP threads."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from ml import config
from ml.parks import PARKS, get_park, settings_for
from ml.model_library import ModelLibrary, best_model_id, model_name, split_preview


class ParkLab:
    def __init__(self, device="auto", samples=100, refresh_locations=False):
        self.device, self.samples = device, samples
        self.refresh_locations = refresh_locations
        self.apps, self.tasks = {}, {}
        self.lock = threading.RLock()
        self.library = ModelLibrary()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="park-data-model")

    def app(self, slug):
        from ml.visualize import Visualizer, load_locations

        park = get_park(slug)
        with self.lock:
            if park.slug not in self.apps:
                settings = settings_for(park, DEVICE=self.device, SAMPLES=self.samples)
                locations, warning = load_locations(settings.LOCATIONS, self.refresh_locations, park)
                self.apps[park.slug] = Visualizer(settings, locations, warning)
                self.library.restore_active(self.apps[park.slug])
            return self.apps[park.slug]

    def status(self, slug):
        park = get_park(slug)
        with self.lock:
            task = self.tasks.get(park.slug)
            result = {"state": "idle", "log": []}
            if task:
                result.update({key: list(value) if key == "log" else value
                               for key, value in task.items() if key != "future" and not key.startswith("_")})
                result["elapsed_seconds"] = max(
                    0, int(task.get("finished_at", time.time()) - task.get("started_at", time.time()))
                )
                if task["action"] == "train" and task["state"] == "running":
                    checkpoint = task.get("_checkpoint")
                    result["can_keep"] = checkpoint is not None and checkpoint.is_file()
            bulk = self.tasks.get("live-all")
            if bulk:
                result["live_all"] = {key: bulk[key] for key in ("id", "state", "current", "total", "error")}
            return result

    def catalog(self, slug, percentages=None):
        with self.lock:
            return self.library.catalog(self.app(slug), percentages)

    def ios_models(self):
        from ml.forecast_store import published_models

        rows = []
        with self.lock:
            for park in PARKS.values():
                app = self.apps.get(park.slug)
                if app is None:
                    app = SimpleNamespace(park=park, settings=settings_for(park, migrate=False))
                    self.library.restore_active(app)
                models = self.ios_local_models(app)
                task = self.tasks.get(park.slug)
                rows.append({"slug": park.slug, "name": park.name, "models": models,
                             "busy": bool(task and task["state"] in ("queued", "running", "cancelling"))})
        cloud = published_models(PARKS)
        activations = cloud.pop("parks")
        for row in rows:
            row["published"] = activations.get(row["slug"])
        return {"parks": rows, "cloud": cloud}

    def ios_local_models(self, app):
        active = app.settings.CHECKPOINT.resolve()
        paths = self.library.paths(app)
        models = {}
        for identifier, path in paths.items():
            if not path.is_file():
                continue
            origin = self.library.publication_origin(app, identifier, paths)
            if origin not in models:
                best = paths[origin]
                has_best = best.is_file() and not best.name.lower().endswith(".latest.pt")
                try:
                    summary = self.library.summary(app, origin, best if has_best else path)
                    model = {key: summary[key] for key in ("name", "epoch", "modified_at", "selection")}
                    model["ready"] = has_best and summary["ready"] and summary["publishable"]
                    if model["ready"]:
                        with best.open("rb") as stream:
                            model["sha256"] = file_digest(stream, "sha256").hexdigest()
                    elif not has_best or summary["ready"]:
                        model["error"] = "This run has no publishable best checkpoint."
                    else:
                        model["error"] = summary["error"]
                except OSError:
                    model = {"ready": False, "error": "The local checkpoint could not be read."}
                models[origin] = {"id": origin, **model}
            if path.resolve() == active:
                models[origin]["lab_active"] = "latest" if identifier != best_model_id(identifier) else "selected"
        return sorted(models.values(), key=lambda model: (
            bool(model.get("lab_active")), model.get("modified_at", 0)), reverse=True)

    def report(self, slug, identifier):
        app = self.app(slug)
        path = self.library.resolve(app, identifier)
        return {"report": self.library.report(path)}

    def log(self, slug):
        with self.lock:
            task = self.tasks.get(get_park(slug).slug)
            path = task.get("_log_path") if task else None
        return path.read_bytes() if path and path.exists() else b"No job log yet."

    def _finish_cancel(self, task, app):
        keep_model = task.get("stop_mode") == "keep"
        if keep_model:
            if task["_checkpoint"].with_suffix(".latest.pt").is_file():
                task["model_id"] = task["model_id"].removesuffix("-best") + "-latest"
            message = "Training stopped. The saved checkpoints are available in the model library."
        else:
            try:
                self.library.discard_training_run(app, task["model_id"], task["_checkpoint"])
            except Exception as error:
                task.update(state="failed", error=f"Training stopped, but its unfinished model files could not be discarded: {error}",
                            finished_at=time.time(), discarded=False)
                raise
            message = "Training stopped. The unfinished model was discarded; the previously selected model is unchanged."
        task.update(state="cancelled", error="", message=message, discarded=not keep_model, finished_at=time.time())
        task["log"].append(message)
        task["_log_path"].parent.mkdir(parents=True, exist_ok=True)
        with task["_log_path"].open("a", encoding="utf-8") as log:
            log.write(message + "\n")

    @staticmethod
    def _stop_process(process):
        if process is not None and process.poll() is None:
            try:
                process.kill()
            except OSError:
                if process.poll() is None:
                    raise

    def cancel_training(self, app, job_id, *, keep_model=False):
        if not isinstance(keep_model, bool):
            raise ValueError("Choose whether to keep the saved model")
        with self.lock:
            task = self.tasks.get(app.park.slug)
            if not task or not isinstance(job_id, str) or task["id"] != job_id:
                raise ValueError("This training job is no longer current. Refresh the job status.")
            if task["action"] != "train" or task["state"] not in ("queued", "running", "cancelling"):
                raise ValueError("Only queued or running training can be stopped")
            if task["state"] != "cancelling":
                if keep_model and (task["state"] != "running" or not task["_checkpoint"].is_file()):
                    raise ValueError("Wait for the first checkpoint to be saved before stopping and keeping the model")
                task["stop_mode"] = "keep" if keep_model else "discard"
                task["message"] = ("Stopping training and keeping its saved checkpoints." if keep_model
                                   else "Stopping training and discarding its unfinished model.")
                task["_cancel"].set()
                task["state"] = "cancelling"
            if task["future"].cancel():
                self._finish_cancel(task, app)
            else:
                self._stop_process(task.get("_process"))
            return {"state": task["state"], "message": task["message"]}

    def refresh_all_live(self):
        with self.lock:
            existing = self.tasks.get("live-all")
            if existing and existing["state"] in ("queued", "running"):
                return {"state": existing["state"]}
            job_id = uuid4().hex
            task = {"id": job_id, "state": "queued", "action": "live-all",
                    "log": deque(maxlen=4000), "error": "", "current": 0, "total": len(PARKS),
                    "_log_path": config.ROOT / "data" / "jobs" / f"{job_id}.log"}
            command = [sys.executable, "-u", "-m", "ml.data", "--live-only", "--all-parks"]
            self.tasks["live-all"] = task
            task["future"] = self.worker.submit(self.run, command, task, None)
            return {"state": "queued"}

    def action(self, payload):
        action = payload.get("action")
        if action == "live-all":
            return self.refresh_all_live()
        park = get_park(payload.get("park", config.PARK))
        if action not in ("refresh", "rebuild", "live", "train", "test", "load", "save", "cancel", "delete", "restore", "publish"):
            raise ValueError("Choose a supported data or model action")
        app = self.app(park.slug)
        if action == "cancel":
            return self.cancel_training(app, payload.get("job_id"), keep_model=payload.get("keep_model", False))
        with self.lock:
            old = self.tasks.get(park.slug)
            if old and old["state"] in ("queued", "running", "cancelling"):
                raise ValueError("This park already has a data/model job in progress")
            if action in ("delete", "restore"):
                with app.lock:
                    if any(not future.done() for _, future in app.jobs.values()):
                        raise ValueError("Wait for this park's forecasts to finish before deleting or restoring models")
                    if action == "delete":
                        deleted = self.library.soft_delete(app, payload.get("model"))
                        message = f"Moved {deleted['name']} to Deleted. Restore it below whenever needed."
                        if deleted["was_active"]:
                            message += " No model is running; select a saved model and choose Use for forecasts."
                        result = {"state": "complete", "deleted_id": deleted["id"], "message": message}
                    else:
                        identifier = self.library.restore_deleted(app, payload.get("deleted_id"))
                        result = {"state": "complete", "model_id": identifier,
                                  "message": "Restored the model and its test reports. Choose Use for forecasts to activate it."}
                    app.jobs.clear()
                    app.checkpoint_cache = None
                    return result
            if action == "publish":
                from ml.forecast_admin import publish_model
                from ml.forecast_store import ForecastStore

                identifier = payload.get("model", "best")
                if not isinstance(identifier, str):
                    raise ValueError("Select a saved run to publish.")
                identifier = self.library.publication_origin(app, identifier)
                path = self.library.paths(app).get(identifier)
                if path is None or not path.is_file() or path.name.lower().endswith(".latest.pt"):
                    raise ValueError("This run has no best checkpoint to publish.")
                summary = self.library.summary(app, identifier, path)
                if not (summary["ready"] and summary["publishable"]):
                    raise ValueError("This run has no publishable best checkpoint.")
                try:
                    published = publish_model(ForecastStore(), park, path, samples=self.samples, model_id=identifier)
                except ImportError as error:
                    raise ValueError("Install requirements-model.txt in the Python environment running the lab, then restart it.") from error
                except Exception as error:
                    from google.api_core.exceptions import GoogleAPIError
                    from google.auth.exceptions import GoogleAuthError

                    if isinstance(error, (GoogleAPIError, GoogleAuthError)):
                        raise ValueError("Model publication failed. Check Firestore write access and the cloud credentials.") from error
                    raise
                return {"state": "complete", "model_id": identifier,
                        "message": f"Published {published['name']} to iOS ({published['version'][:12]})."}
            if action in ("load", "save"):
                if action == "save" and "name" in payload:
                    identifier = self.library.save_copy(app, payload.get("model", "best"), payload["name"])
                    return {"state": "complete", "model_id": identifier, "message": "Saved a new named copy. Select Use for forecasts to run it."}
                self.checkpoint_action(app, action, payload.get("model", "best"))
                return {"state": "complete", "model_id": payload.get("model", "best"),
                        "message": "This model now powers this park's forecasts." if action == "load" else "Saved a model copy."}
            module = "ml.train" if action == "train" else "ml.test" if action == "test" else "ml.data"
            command = [sys.executable, "-u", "-m", module, "--park", park.slug]
            identifier, checkpoint_path, name = None, None, action
            if action == "train":
                epochs = payload.get("epochs", config.EPOCHS)
                if type(epochs) is not int or not 1 <= epochs <= 10000:
                    raise ValueError("Epochs must be an integer between 1 and 10000")
                name = model_name(payload.get("name", f"{park.name} model"))
                preview = split_preview(app, payload.get("split"))
                if not preview["ready"]:
                    raise ValueError(preview["error"])
                if type(payload.get("use_after_train", True)) is not bool:
                    raise ValueError("Choose whether to use this model after training")
                identifier, checkpoint_path = self.library.create(app)
                command += ["--device", self.device, "--epochs", str(epochs), "--seed", str(app.settings.SEED), "--checkpoint", str(checkpoint_path),
                            "--dataset", str(app.settings.DATASET), "--run-name", name]
                for flag, value in zip(("--train-split", "--val-split", "--test-split"), preview["percentages"]):
                    command += [flag, str(value / 100)]
            elif action == "test":
                identifier = payload.get("model", "best")
                checkpoint_path = self.library.resolve(app, identifier)
                summary = self.library.summary(app, identifier, checkpoint_path)
                if not summary["test_ready"]:
                    raise ValueError(summary["error"])
                name = summary["name"]
                command += ["--device", self.device, "--checkpoint", str(checkpoint_path),
                            "--dataset", str(app.settings.DATASET), "--output", str(checkpoint_path.with_suffix(".test.json")),
                            "--log-progress"]
            elif action == "rebuild":
                command += ["--refresh"]
            elif action == "live":
                command += ["--live-only"]
            log_path = app.settings.DATASET.parent / "jobs" / f"{uuid4().hex}.log"
            task = {"id": uuid4().hex, "state": "queued", "action": action, "name": name,
                    "model_id": identifier, "log": deque(maxlen=4000), "error": "", "current": 0,
                    "total": payload.get("epochs", config.EPOCHS) if action == "train" else 0,
                    "_checkpoint": checkpoint_path, "_use_after_train": payload.get("use_after_train", True),
                    "_log_path": log_path, "_cancel": threading.Event()}
            self.tasks[park.slug] = task
            task["future"] = self.worker.submit(self.run, command, task, app)
            return {"state": "queued", "model_id": identifier}

    def run(self, command, task, app):
        with self.lock:
            if task.get("_cancel") and task["_cancel"].is_set():
                self._finish_cancel(task, app)
                return
            task["state"] = "running"
            task["started_at"] = time.time()
        try:
            options = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
            task["_log_path"].parent.mkdir(parents=True, exist_ok=True)
            with task["_log_path"].open("w", encoding="utf-8") as log, subprocess.Popen(command, cwd=config.ROOT, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                                  env={**os.environ, "PYTHONIOENCODING": "utf-8"}, **options) as process:
                with self.lock:
                    task["_process"] = process
                    if task.get("_cancel") and task["_cancel"].is_set():
                        self._stop_process(process)
                for line in process.stdout:
                    if task["action"] == "test" and (progress := re.fullmatch(r"Test progress (\d+)/(\d+)\s*", line)):
                        with self.lock:
                            task.update(current=int(progress[1]), total=int(progress[2]))
                        continue
                    log.write(line)
                    log.flush()
                    with self.lock:
                        task["log"].append(line.rstrip())
                        epoch = re.search(r"^Epoch\s+(\d+):", line)
                        if epoch:
                            task["current"] = int(epoch[1])
                        if task["action"] == "live-all":
                            progress = re.search(r"Live refresh progress: (\d+)/(\d+)", line)
                            if progress:
                                task.update(current=int(progress[1]), total=int(progress[2]))
                code = process.wait()
            with self.lock:
                task.pop("_process", None)
                if task.get("_cancel") and task["_cancel"].is_set():
                    self._finish_cancel(task, app)
                    return
                if code == 0 and task["action"] == "train":
                    if not task["_checkpoint"].exists():
                        raise RuntimeError("Training did not save a model. See the log.")
                    if task["_use_after_train"]:
                        self.library.activate(app, task["model_id"])
                task["state"] = "complete" if code == 0 else "failed"
                task["finished_at"] = time.time()
                task["error"] = "" if code == 0 else f"Job exited with code {code}. See the log; saved progress is preserved."
                if code != 0 and task["action"] == "live-all" and task["log"]:
                    task["error"] = task["log"][-1]
        except Exception as error:
            with self.lock:
                task.pop("_process", None)
                task.update(state="failed", error=task.get("error") or str(error), finished_at=time.time())

    def checkpoint_action(self, app, action, model):
        import torch
        from ml.attractions import validate_checkpoint_rides
        from ml.model import build_model
        from ml.data import TOKEN_LABELS

        folder = settings_for(app.park, migrate=False).CHECKPOINT.parent
        path = self.library.resolve(app, model)
        source = app.settings.CHECKPOINT if action == "save" else path
        if not source.exists():
            raise ValueError("This park has no checkpoint in that slot. Train or select another model.")
        checkpoint = torch.load(source, map_location="cpu", weights_only=True)
        if checkpoint.get("version") != 1 or checkpoint.get("token_labels") != TOKEN_LABELS:
            raise ValueError("Unsupported checkpoint or token vocabulary")
        if checkpoint.get("park_id") != app.park.id:
            raise ValueError("Checkpoint belongs to a different park")
        validate_checkpoint_rides(checkpoint["rides"])
        build_model(**checkpoint["model_config"]).load_state_dict(checkpoint["model_state"])
        if action == "save":
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / "waits.saved.pt"
            if source != path:
                temporary = path.with_suffix(".pt.tmp")
                shutil.copy2(source, temporary)
                temporary.replace(path)
        else:
            self.library.activate(app, model)

    def close(self):
        self.worker.shutdown(wait=True, cancel_futures=True)
        for app in self.apps.values():
            app.close()
