"""Import a local model folder, Hugging Face repository or exported-model ZIP."""
import copy
import hashlib
import heapq
import json
import logging
import re
import shutil
import stat
import threading
import time
import urllib.request
import urllib.error
import zipfile
from pathlib import Path, PurePosixPath
from urllib.parse import quote, unquote, urlparse
from .catalog import inspect_export
from .diffusion_settings import export_provenance, qwen_sample_sigmas
from .export_activity import ExportStalled
from .local_model_source import LocalModelSource
from .storage import new_id
from .worker import Cancelled
from . import conversion, gguf, __version__

TERMINAL = {"completed", "failed", "cancelled", "interrupted"}
HISTORY_PAGE_SIZE = 20
SUMMARY_FIELDS = ("id", "destination", "created", "finished_at", "phase_started_at", "status",
                  "bytes", "total_bytes", "file", "files_done", "files_total", "profile", "precision",
                  "converted", "ratio", "model_id", "error", "error_code", "registration_error",
                  "cleanup_error", "retry", "compression_pass_finished", "last_log_at", "converter_activity")


def _history_order(job):
    return (job.get("finished_at") or job["created"], job["id"])


def _source_reference(source):
    """Keep fetch-only URL credentials out of import history and exported metadata."""
    url = source.strip().strip('"')
    if not url.lower().startswith(("http://", "https://")):
        return source
    try:
        parsed = urlparse(url)
    except ValueError:
        return "(invalid source URL)"
    return parsed._replace(netloc=parsed.netloc.rsplit("@", 1)[-1], query="", fragment="").geturl()


def _provenance(job, root, checkpoint, report, source_index, documents):
    # The latest transfer and the origin of the weights can be different.
    prior = {} if job["converted"] else export_provenance(root)
    source = prior.get("source")
    has_origin = isinstance(source, str) and bool(source.strip())
    origin = {"source": _source_reference(source) if has_origin else job["source"],
              "revision": None if has_origin else job.get("revision"),
              "converted": job["converted"] or prior.get("converted") is True,
              "precision": job["precision"] if job["converted"] else "original",
              "runtime_profile": report["runtime_profile"],
              "import": {"job_id": job["id"], "source": job["source"], "revision": job.get("revision")}}
    if isinstance(prior.get("revision"), str):
        origin["revision"] = prior["revision"]
    if prior.get("precision") in ("int4", "int8", "fp16", "original"):
        origin["precision"] = prior["precision"]
    ratio = job.get("ratio") if job["converted"] else prior.get("ratio")
    if type(ratio) in (int, float) and 0 < ratio <= 1 and origin["precision"] in ("int4", "original"):
        origin["ratio"] = ratio
    if report.get("architecture") == "Flux2KleinPipeline":
        distilled = source_index.get("is_distilled") if job["converted"] else prior.get("source_is_distilled")
        if type(distilled) is bool:
            origin["source_is_distilled"] = distilled
    if report["runtime_profile"] == "qwen-image-21":
        sigmas = qwen_sample_sigmas(checkpoint)
        if sigmas:
            origin["source_sample_sigmas"] = sigmas
    if report.get("format") == "gguf":
        origin.update(format="gguf", gguf_file=job.get("gguf_file", Path(report["path"]).name),
                      gguf_sha256=job.get("gguf_sha256", {}), converted=False, precision="original")
    if documents:
        origin["source_documents"] = documents
    return origin

def source_document(name):
    """Recognize common upstream notices and model cards; do not infer a license."""
    path = PurePosixPath(name)
    if path.suffix.lower() not in {"", ".txt", ".md", ".markdown", ".rst"}:
        return False
    if any(part.startswith(".") for part in path.parts):
        return False
    legal_dirs = {"license", "licenses", "licence", "licences", "legal"}
    return (any(part.lower() in legal_dirs for part in path.parts[:-1]) or
            bool(re.fullmatch(r"(?:licen[cs]e|notice|copying|copyright|authors|readme|"
                              r"model[_-]?card|use[_-]?policy|acceptable[_-]?use[_-]?policy)"
                              r"(?:[._-].*)?", path.name, flags=re.I)))

def hf_documents(manifest, prefix):
    """Keep documents in the selected subtree and its ancestor directories."""
    ancestors = {PurePosixPath(".")}
    root = PurePosixPath(prefix)
    ancestors.update(root.parents)
    documents = []
    for file in manifest["siblings"]:
        name = file["rfilename"]
        path = safe_member(name)
        if not source_document(name):
            continue
        legal_parent = next((parent.parent for parent in path.parents
                             if parent.name.lower() in {"license", "licenses", "licence", "licences", "legal"}), None)
        if name.startswith(prefix) or path.parent in ancestors or legal_parent in ancestors:
            documents.append(file)
    return documents

def _hf_manifest(spec, opener):
    repo = spec["repo"]
    if not re.fullmatch(r"[\w][\w.-]*/[\w][\w.-]*", repo, re.ASCII):
        raise ValueError("Use a Hugging Face organization/model repository URL.")
    endpoint = f"https://huggingface.co/api/models/{repo}/revision/{quote(spec['revision'], safe='')}?blobs=true"
    request = urllib.request.Request(endpoint, headers={"User-Agent": "LazyRig/" + __version__})
    with opener(request) as response:
        return json.load(response)


def _gguf_index(manifest, subfolder):
    prefix = subfolder.strip("/") + "/" if subfolder else ""
    result = {}
    for row in manifest["siblings"]:
        path = row["rfilename"]
        if not path.startswith(prefix) or not gguf.is_gguf(path):
            continue
        name = path[len(prefix):]
        if name in result or safe_member(name).as_posix() != name or "\0" in name:
            raise ValueError("Invalid or repeated GGUF filename in the repository.")
        result[name] = row
    return result


def _gguf_parts(name):
    match = gguf.SHARD.fullmatch(name)
    return gguf.part_names(name, int(match[3])) if match else [name]


def list_gguf(spec):
    """Resolve on explicit request only. Bind the selection to the revision the user saw."""
    if spec["kind"] != "huggingface":
        raise ValueError("Use a Hugging Face model URL to list native GGUF files.")
    def open_metadata(request):
        try:
            return urllib.request.urlopen(request, timeout=15)
        except OSError as exc:
            raise ValueError(f"Could not list Hugging Face GGUF files. Check access and revision. {exc}") from exc

    manifest = _hf_manifest(spec, open_metadata)
    files = _gguf_index(manifest, spec["subfolder"])
    choices, seen = [], set()
    for name in sorted(files, key=str.casefold):
        if name in seen:
            continue
        names = _gguf_parts(name)
        seen.update(names)
        missing = next((n for n in names if n not in files), None)
        size = sum(files[n].get("size") or files[n].get("lfs", {}).get("size", 0) for n in names if n in files)
        choices.append({"file": names[0], "parts": len(names), "size_bytes": size, "missing": missing})
    return {"revision": manifest["sha"], "files": choices}


def _gguf_selection(manifest, spec):
    files = _gguf_index(manifest, spec["subfolder"])
    name = spec["gguf_file"]
    if name not in files:
        raise ValueError("Selected GGUF file not found at this revision. List files and choose again.")
    names = _gguf_parts(name)
    for part in names:
        if part not in files:
            raise ValueError(f"Missing GGUF shard {part} in this repository.")
    first = files[names[0]]["rfilename"]
    return [files[n] for n in names], first[:first.rfind("/") + 1], True


def hf_files(manifest, subfolder):
    """Return a single export root, or source weights. Avoid duplicate formats."""
    prefix = subfolder.strip("/") + "/" if subfolder else ""
    siblings = [f for f in manifest["siblings"] if f["rfilename"].startswith(prefix)]
    names = {f["rfilename"][len(prefix):] for f in siblings}
    markers = {"openvino_model.xml", "openvino_language_model.xml", "transformer/openvino_model.xml", "unet/openvino_model.xml"}
    exported = bool(names & markers)
    if not exported:
        ir_folders = {PurePosixPath(n).parent for n in names
                      if n.endswith(("/openvino_model.xml", "/openvino_language_model.xml"))}
        # A diffusion pipeline stores a separate IR in each component directory.
        # Its model index identifies which components belong to the same export.
        image_roots = {p.parent for p in ir_folders if p.name in {"transformer", "unet"}
                       and (p.parent / "model_index.json").as_posix() in names}
        roots = image_roots | {p for p in ir_folders if not any(root in image_roots for root in p.parents)}
        if len(roots) == 1:
            prefix += next(iter(roots)).as_posix() + "/"
            siblings = [f for f in siblings if f["rfilename"].startswith(prefix)]
            exported = True
    extensions = {".xml", ".bin", ".json", ".jinja", ".txt", ".model", ".tiktoken", ".vocab", ".merges"}
    if not exported:
        extensions = (extensions - {".bin", ".xml"}) | {".safetensors"}
    files = []
    for f in siblings:
        relative = f["rfilename"][len(prefix):]
        safe_member(relative)
        p = PurePosixPath(relative)
        if p.name in {"all_results.json", "eval_results.json", "train_results.json", "trainer_state.json"} or "onnx" in p.parts:
            continue
        if p.suffix.lower() not in extensions or any(x.startswith(".") for x in p.parts):
            continue
        if exported and p.name.startswith(("pytorch_model", "diffusion_pytorch_model")):
            continue
        if not exported and (p.name.startswith(("optimizer", "training_args")) or p.name.endswith((".fp16.safetensors", ".bf16.safetensors"))):
            continue
        files.append(f)
    if not exported and not any(f["rfilename"].endswith(".safetensors") for f in files):
        if any(gguf.is_gguf(name) for name in names):
            raise ValueError("No Safetensors weights for conversion. Choose a GGUF file in Imports or register a local .gguf directly.")
        raise ValueError("No supported source weights found. Choose a Safetensors HF model or an OpenVINO export (pickle-only checkpoints are not converted).")
    return files, prefix, exported

def safe_member(name):
    p = PurePosixPath(name)
    if not name or "\\" in name or ":" in name or p.is_absolute() or ".." in p.parts:
        raise ValueError("Unsafe archive path: " + name)
    return p

def validate_source_shards(folder):
    """Check the standard weight indices before starting the offline exporter."""
    for index in folder.rglob("*.safetensors.index.json"):
        if index.name not in {"model.safetensors.index.json", "diffusion_pytorch_model.safetensors.index.json"}:
            continue
        data = json.loads(index.read_text(encoding="utf-8"))
        weights = data.get("weight_map") if isinstance(data, dict) else None
        if not isinstance(weights, dict) or not weights or not all(isinstance(v, str) for v in weights.values()):
            raise ValueError(f"Invalid weight map in {index.relative_to(folder)}")
        for shard in set(weights.values()):
            path = safe_member(shard)
            if path.suffix != ".safetensors" or not (index.parent / path).is_file():
                raise ValueError(f"Missing Safetensors shard {shard} listed in {index.relative_to(folder)}")

def source_spec(url, revision="main", subfolder=""):
    if not isinstance(url, str) or not url.strip():
        raise ValueError("Enter a model URL or a folder path on the server")
    url = url.strip()
    if len(url) >= 2 and url[0] == url[-1] == '"':
        url = url[1:-1]
    if not isinstance(subfolder, str):
        raise ValueError("Model subfolder must be a relative folder name")
    if not url.lower().startswith(("http://", "https://")):
        path = Path(url).expanduser()
        if not path.is_absolute():
            raise ValueError("Enter an HTTP(S) URL or an absolute model folder path on the server")
        if gguf.is_gguf(path) and not path.is_dir():
            if subfolder:
                raise ValueError("A local GGUF file does not take a subfolder.")
            return {"kind": "local", "path": gguf.local_path(path), "subfolder": ""}
        if not path.is_dir():
            raise ValueError("Source folder does not exist on the server. Choose the downloaded model folder.")
        subfolder = subfolder.replace("\\", "/")
        if subfolder:
            safe_member(subfolder)
        return {"kind": "local", "path": path.resolve(), "subfolder": subfolder.rstrip("/")}
    u = urlparse(url)
    if u.scheme not in {"https", "http"} or not u.hostname or u.username or u.password:
        raise ValueError("Provide an HTTP(S) URL without embedded credentials")
    if u.hostname.lower() == "huggingface.co":
        parts = [unquote(s) for s in u.path.strip("/").split("/")]
        if len(parts) < 2:
            raise ValueError("Use a Hugging Face model repository URL")
        if len(parts) >= 5 and parts[2] in {"blob", "resolve"} and gguf.is_gguf(parts[-1]):
            name = "/".join(parts[4:])
            safe_member(name)
            return {"kind": "huggingface", "url": url, "repo": "/".join(parts[:2]),
                    "revision": parts[3], "subfolder": "", "gguf_file": name}
        if len(parts) > 2:
            if parts[2] != "tree" or len(parts) < 4:
                raise ValueError("Use a repository URL or /tree/revision/subfolder URL")
            revision = parts[3]
            subfolder = "/".join(parts[4:])
        if subfolder:
            safe_member(subfolder)
        return {"kind": "huggingface", "url": url, "repo": "/".join(parts[:2]), "revision": revision, "subfolder": subfolder.strip("/")}
    return {"kind": "zip", "url": url}

def extract_zip(archive, destination, max_bytes, cancel=None):
    with zipfile.ZipFile(archive) as z:
        entries = z.infolist()
        if len(entries) > 30000 or sum(i.file_size for i in entries) > max_bytes:
            raise ValueError("Archive exceeds configured extraction limits")
        for i in entries:
            safe_member(i.filename)
            if stat.S_ISLNK(i.external_attr >> 16):
                raise ValueError("Archive symlinks are not supported")
        for i in entries:
            if cancel and cancel.is_set():
                raise Cancelled()
            target = destination / i.filename
            if i.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(i) as src, target.open("wb") as out:
                    while chunk := src.read(1024 * 1024):
                        if cancel and cancel.is_set():
                            raise Cancelled()
                        out.write(chunk)

class DownloadManager:
    def __init__(self, service):
        self.service = service
        self.lock = threading.RLock()
        self.jobs, self.running = {}, {}
        self._storage_errors = {}
        self._active_ids = set()
        self._recent_ids = None
        self.path = service.store.directory / "downloads.json"
        if self.path.exists():
            self.jobs = json.loads(self.path.read_text(encoding="utf-8"))
            changed = []
            for job in self.jobs.values():
                source = job.get("source")
                reference = _source_reference(source) if isinstance(source, str) else source
                if job["status"] not in TERMINAL:
                    self._recover(job)
                elif reference == source:
                    continue
                if reference != source:
                    job["source"] = reference
                changed.append(job)
            if changed:
                try:
                    self._write_history(self.jobs)
                except OSError as exc:
                    for job in changed:
                        self._record_write_error(job, exc)

    def _recover(self, job):
        # Only a marker published in the same rename as this export proves ownership.
        dest = Path(job["destination"])
        marker_file = dest / "lazyrig-export.json"
        marker = {} if dest.is_symlink() or marker_file.is_symlink() else export_provenance(dest).get("import", {})
        if isinstance(marker, dict) and marker.get("job_id") == job["id"]:
            try:
                report = inspect_export(dest)
            except (ValueError, OSError, TypeError, AttributeError) as exc:
                job.update(status="interrupted", error=f"Published export could not be validated after restart: {exc}")
            else:
                job.update(status="completed", inspection=report, file="", error=None)
                registration = job.get("registration")
                if registration:
                    alias = registration["id"]
                    if any(m["id"] == alias and Path(m["path"]) == Path(report["path"]) for m in self.service.config["models"]):
                        job["model_id"] = alias
                    else:
                        job["registration_error"] = "Model saved before restart. Use Register saved model to finish registration."
        else:
            job.update(status="interrupted", error="Server restarted before publication could be verified. Check the destination before retrying.")
        job["finished_at"] = time.time()

    def _write_history(self, jobs):
        temp = self.path.with_suffix(".tmp")
        temp.write_text(json.dumps(jobs, indent=2), encoding="utf-8")
        temp.replace(self.path)
        self._storage_errors.clear()

    def _record_write_error(self, job, exc):
        message = f"Could not save import history: {exc}"
        self._storage_errors[job["id"]] = message
        logging.getLogger(__name__).warning("Import %s: %s", job["id"], message)

    def _publish_row(self, row):
        jid = row["id"]
        previous = self.jobs.get(jid)
        if row["status"] in TERMINAL:
            self._active_ids.discard(jid)
            if not previous or previous["status"] not in TERMINAL or _history_order(previous) != _history_order(row):
                self._recent_ids = None
        else:
            self._active_ids.add(jid)
            if previous and previous["status"] in TERMINAL:
                self._recent_ids = None
        self.jobs[jid] = row

    def save(self, job):
        with self.lock:
            row = copy.deepcopy(job)
            self._write_history({**self.jobs, row["id"]: row})
            self._publish_row(row)

    def _finish(self, job):
        with self.lock:
            try:
                self.save(job)
            except OSError as exc:
                self._publish_row(copy.deepcopy(job))
                self._record_write_error(job, exc)
            finally:
                self.running.pop(job["id"], None)

    def _view(self, job, compact, now):
        if compact:
            row = {key: copy.deepcopy(job[key]) for key in SUMMARY_FIELDS if key in job}
            row["has_log"] = bool(job.get("log"))
        else:
            row = copy.deepcopy(job)
        if job["id"] in self._storage_errors:
            row["storage_error"] = self._storage_errors[job["id"]]
        if job["status"] not in TERMINAL:
            row["status_as_of"] = now
        return row

    def snapshot(self):
        with self.lock:
            now = time.time()
            return [self._view(j, False, now) for j in sorted(self.jobs.values(), key=lambda j: j["created"], reverse=True)]

    def history(self, before=None, *, include_active=False):
        with self.lock:
            if before is not None and (before not in self.jobs or self.jobs[before]["status"] not in TERMINAL):
                raise ValueError("Unknown import history cursor")
            boundary = _history_order(self.jobs[before]) if before is not None else None
            if boundary is None and self._recent_ids is not None:
                rows = [self.jobs[jid] for jid in self._recent_ids]
            else:
                completed = (j for j in self.jobs.values() if j["status"] in TERMINAL
                             and (boundary is None or _history_order(j) < boundary))
                rows = heapq.nlargest(HISTORY_PAGE_SIZE + 1, completed, key=_history_order)
                if boundary is None:
                    self._recent_ids = [j["id"] for j in rows]
            cursor = rows[HISTORY_PAGE_SIZE - 1]["id"] if len(rows) > HISTORY_PAGE_SIZE else None
            active = sorted((self.jobs[jid] for jid in self._active_ids),
                            key=lambda j: (j["created"], j["id"]), reverse=True) if include_active else []
            now = time.time()
            return {"downloads": [self._view(j, True, now) for j in active + rows[:HISTORY_PAGE_SIZE]],
                    "download_history_cursor": cursor}

    def log_tail(self, jid):
        with self.lock:
            if jid not in self.jobs:
                raise KeyError("Download not found")
            return {"id": jid, "status": self.jobs[jid]["status"], "log": list(self.jobs[jid].get("log", [])[-120:])}

    def start(self, body):
        spec = source_spec(body.get("url"), body.get("revision", "main"), body.get("subfolder", ""))
        selected = body.get("gguf_file")
        if selected:
            if (spec["kind"] != "huggingface" or not isinstance(selected, str) or not gguf.is_gguf(selected)
                    or selected != spec.get("gguf_file", selected) or safe_member(selected).as_posix() != selected):
                raise ValueError("Choose one relative Hugging Face GGUF filename.")
            spec["gguf_file"] = selected
            if body.get("gguf_revision"):
                revision = body["gguf_revision"]
                if not isinstance(revision, str) or not re.fullmatch("[0-9a-f]{40}", revision):
                    raise ValueError("Invalid GGUF revision. List files again.")
                spec["revision"] = revision
        if not body.get("destination"):
            raise ValueError("Choose a destination directory on the server")
        dest = Path(body["destination"]).expanduser().resolve()
        if spec["kind"] == "local":
            folder = spec["path"]
            if gguf.is_gguf(folder) and not folder.is_dir():
                raise ValueError("Register this local GGUF in place using Add model. No import or conversion is needed.")
            if dest.is_relative_to(folder) or folder.is_relative_to(dest):
                raise ValueError("Choose a separate output folder outside the source model folder.")
        precision = body.get("precision", "fp16").lower()
        if precision not in {"fp16", "int8", "int4"}:
            raise ValueError("Precision must be fp16, int8 or int4")
        if body.get("conversion", "auto") not in {"auto", "never"}:
            raise ValueError("Conversion must be auto or never")
        ratio = body.get("ratio")
        conversion.validate_ratio(ratio, precision, body.get("conversion", "auto"))
        if body.get("profile", "auto") not in {"auto", *conversion.PROFILES}:
            raise ValueError("Unknown conversion profile")
        conversion.conversion_task({}, {}, None, body.get("task", "auto"))
        register = body.get("register", False)
        if not isinstance(register, bool):
            raise ValueError("register must be true or false")
        if register:
            if body.get("device") not in {d["id"] for d in self.service.config["devices"]}:
                raise ValueError("Select a detected device for this model")
            alias = body.get("id") or re.sub(r"[^A-Za-z0-9_.-]", "-", dest.name)[:80].lstrip("-_.")
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", alias):
                raise ValueError("Enter an API model alias")
            if any(m["id"] == alias for m in self.service.config["models"]):
                raise ValueError("That model alias is already registered")
            from .memory import device_reservation
            reservation = float(body['memory_gib']) if 'memory_gib' in body else device_reservation(self.service.config['devices'], body['device'])
            if not 0 < reservation < 10000:
                raise ValueError("Invalid memory reservation")
            registration = {"id": alias, "device": body["device"], "memory_gib": reservation}
        else:
            registration = None
        with self.lock:
            if len(self.running) >= 2:
                raise ValueError("Two downloads are already running")
            if any(Path(j["destination"]) == dest for j in self.jobs.values() if j["status"] not in TERMINAL):
                raise ValueError("This destination is already being downloaded")
            if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
                raise ValueError("Choose a new or empty directory; existing files are never overwritten")
            source = str(spec["path"]) if spec["kind"] == "local" else _source_reference(spec["url"])
            job = {"id": new_id(), "source": source, "source_kind": spec["kind"],
                   "destination": str(dest), "created": time.time(),
                   "status": "queued", "bytes": 0, "total_bytes": None, "file": "", "error": None,
                   "precision": precision, "conversion": body.get("conversion", "auto"),
                   "requested_profile": body.get("profile", "auto"), "requested_task": body.get("task", "auto"),
                   "registration": registration, "log": [], "converted": False}
            if spec.get("gguf_file"):
                job.update(gguf_file=spec["gguf_file"], source_format="gguf", precision="original",
                           conversion="never", task="text-generation", gguf_sha256={})
            elif ratio is not None:
                job["ratio"] = ratio
            cancel = threading.Event()
            thread = threading.Thread(target=self._run, args=(job, spec, cancel), daemon=True)
            try:
                self.save(job)
            except OSError as exc:
                raise OSError(f"Could not queue import because its history could not be saved: {exc}") from exc
            queued = dict(job)
            self.running[job["id"]] = (cancel, thread)
            try:
                thread.start()
            except Exception as exc:
                job.update(status="failed", error=f"Could not start import worker: {exc}", finished_at=time.time())
                self._finish(job)
                raise
            return queued

    def cancel(self, jid):
        with self.lock:
            if jid not in self.jobs:
                raise KeyError("Download not found")
            if jid in self.running:
                self.running[jid][0].set()
        return {"ok": True}

    def _run(self, job, spec, cancel):
        dest = Path(job["destination"])
        stage = dest.parent / (".lazyrig-download-" + job["id"])
        maximum = int(self.service.config.get("download_max_gib", 100) * 1024**3)
        last_save = [0.0]
        logfile = self.service.store.directory / "conversion-logs" / (job["id"] + ".log")
        def report_log(text):
            with self.lock:
                lines = text.splitlines()
                job["log"] = (job["log"] + lines)[-120:]
                if lines:
                    job["last_log_at"] = time.time()
                if job["status"] == "converting" and any(
                    "applying weight compression" in line.lower() and "100%" in line for line in lines
                ):
                    job["compression_pass_finished"] = True
            self.save(job)
        def observe(sample):
            # Heartbeats only update live state. Phase and log writes persist it.
            with self.lock:
                job["converter_activity"] = sample
                self.jobs[job["id"]]["converter_activity"] = sample
        def phase(status):
            if job["status"] != status:
                job["phase_started_at"] = time.time()
                job["status"] = status
            if status != "downloading":
                job["file"] = ""
            self.save(job)
        def open_url(request):
            for attempt in range(4):
                if cancel.is_set():
                    raise Cancelled()
                try:
                    return urllib.request.urlopen(request, timeout=30)
                except urllib.error.HTTPError as exc:
                    if spec["kind"] == "huggingface" and exc.code in (401, 403):
                        raise ValueError(f"Hugging Face denied access (HTTP {exc.code}). Download the complete "
                                         "checkpoint with an authorized account, then choose its folder in Imports.") from exc
                    if exc.code not in {429, 502, 503, 504} or attempt == 3:
                        raise
                    retry_after = exc.headers.get("Retry-After")
                    delay = 5 * (2 ** attempt)
                    if retry_after:
                        try:
                            delay = max(delay, float(retry_after))
                        except ValueError:
                            from email.utils import parsedate_to_datetime
                            delay = max(delay, parsedate_to_datetime(retry_after).timestamp() - time.time())
                    if delay > 120:
                        raise ValueError(f"Remote server asks to retry after {int(delay)} seconds; retry this download later") from exc
                    job["retry"] = f"HTTP {exc.code}; waiting {int(delay)} seconds before retry"
                    self.save(job)
                    if cancel.wait(delay):
                        raise Cancelled()
                except TimeoutError:
                    if attempt == 3:
                        raise
                    if cancel.wait(5 * (2 ** attempt)):
                        raise Cancelled()
        def fetch(url, target, expected=None, *, native=False, expected_sha=None):
            target.parent.mkdir(parents=True, exist_ok=True)
            job["file"] = target.name
            report_log("Downloading " + target.name)
            for attempt in range(3):
                if cancel.is_set():
                    raise Cancelled()
                received = 0
                digest = hashlib.sha256() if native else None
                request = urllib.request.Request(url, headers={"User-Agent": "LazyRig/" + __version__})
                with open_url(request) as response, target.open("wb") as out:
                    advertised = response.headers.get("Content-Length")
                    size = expected if expected is not None else (int(advertised) if advertised else None)
                    while chunk := response.read(1024 * 1024):
                        if cancel.is_set():
                            raise Cancelled()
                        received += len(chunk)
                        job["bytes"] += len(chunk)
                        if job["bytes"] > maximum:
                            raise ValueError("Download exceeds configured size limit")
                        out.write(chunk)
                        if digest:
                            digest.update(chunk)
                        if time.monotonic() - last_save[0] > .3:
                            self.save(job); last_save[0] = time.monotonic()
                if size is None or received == size:
                    if digest:
                        actual = digest.hexdigest()
                        if expected_sha and actual != expected_sha:
                            raise ValueError(f"GGUF SHA-256 mismatch for {target.name}. No model was registered.")
                        job["gguf_sha256"][target.name] = actual
                    job.pop("retry", None)
                    return
                job["bytes"] -= received
                if attempt == 2:
                    raise ValueError(f"Incomplete download for {target.name}: expected {size} bytes, received {received}")
                job["retry"] = f"Incomplete transfer for {target.name}; retrying"
                self.save(job)
                if cancel.wait(5 * (attempt + 1)):
                    raise Cancelled()
        try:
            stage.mkdir(parents=True)
            documents_dir = stage / "source-documents"
            local = LocalModelSource(spec["path"]) if spec["kind"] == "local" else None
            transfer_phase = "reading-local" if local else "downloading"
            phase(transfer_phase)
            content = stage / "content"; content.mkdir()
            metadata = {}
            if spec["kind"] == "zip":
                archive = stage / "download.zip"
                fetch(spec["url"], archive)
                job["status"] = "validating"; self.save(job)
                extract_zip(archive, content, maximum, cancel)
            else:
                if local:
                    report_log("Reading model files from " + str(local.root))
                    manifest = local.manifest(spec["subfolder"], cancel)
                    if local.revision:
                        job["revision"] = local.revision
                else:
                    repo = spec["repo"]
                    manifest = _hf_manifest(spec, open_url)
                    if (spec.get("gguf_file") and re.fullmatch("[0-9a-f]{40}", spec["revision"])
                            and spec["revision"] != manifest["sha"]):
                        raise ValueError("The selected GGUF revision changed. List files again.")
                    job["revision"] = manifest["sha"]
                    base_url = f"https://huggingface.co/{repo}/resolve/{job['revision']}/"
                native = bool(spec.get("gguf_file"))
                files, prefix, exported = (_gguf_selection(manifest, spec) if native
                                           else hf_files(manifest, spec["subfolder"]))
                documents = hf_documents(manifest, prefix)
                document_names = {f["rfilename"] for f in documents}
                files = [f for f in files if f["rfilename"] not in document_names]
                transfers = files + documents
                job["source_format"] = "gguf" if native else "openvino" if exported else "huggingface"
                if not exported and job["conversion"] == "never":
                    raise ValueError("This is a source model. Enable automatic conversion, or choose an OpenVINO export.")
                if not local:
                    job["total_bytes"] = sum(f.get("size", f.get("lfs", {}).get("size", 0)) for f in transfers) or None
                    if job["total_bytes"] and job["total_bytes"] > maximum:
                        raise ValueError("Model exceeds configured download limit")
                    required_space = (job["total_bytes"] or 0) * (1 if exported else 3)
                    if required_space > shutil.disk_usage(stage).free:
                        raise ValueError("Insufficient disk space for source weights and conversion output")

                def receive(entry, target, *, metadata_file=False):
                    name = entry["rfilename"]
                    if local:
                        local.stage_file(name, target, link_weights=not exported, cancel=cancel)
                    else:
                        suffix = "" if metadata_file else "?download=true"
                        size = entry.get("size", entry.get("lfs", {}).get("size"))
                        fetch(base_url + quote(name, safe="/") + suffix, target, size,
                              native=native and name not in document_names, expected_sha=entry.get("lfs", {}).get("sha256"))
                # Download architecture metadata first so the correct environment is ready
                # before transferring tens of gigabytes of source weights.
                for filename in ("config.json", "model_index.json"):
                    entry = next((f for f in files if f["rfilename"] == prefix + filename), None)
                    if entry:
                        receive(entry, content / filename, metadata_file=True)
                        metadata[filename] = json.loads((content / filename).read_text(encoding="utf-8"))
                job["profile"] = ("Native GGUF" if native else
                                  conversion.select_profile(metadata.get("model_index.json", {}), job["requested_profile"]))
                if not exported:
                    job["task"] = conversion.conversion_task(metadata.get("config.json", {}), metadata.get("model_index.json", {}), manifest.get("pipeline_tag"), job["requested_task"])
                if not exported and not local:
                    phase("preparing-runtime")
                    conversion.ensure_profile(job["profile"], cancel, report_log, logfile)
                phase(transfer_phase)
                for i, file in enumerate(transfers):
                    name = file["rfilename"]
                    job["files_done"], job["files_total"] = i, len(transfers)
                    if name in document_names:
                        receive(file, documents_dir / name)
                        continue
                    relative = name[len(prefix):]
                    safe_member(relative)
                    if relative not in metadata:
                        receive(file, content / relative)
                job["files_done"] = len(transfers)
                if not exported:
                    validate_source_shards(content)
                    output = stage / "converted"
                    conversion.convert(content, output, job["profile"], job["task"], job["precision"], cancel,
                                       report_log, logfile, phase, observe, ratio=job.get("ratio"))
                    content = output
                    job["converted"] = True
            if cancel.is_set():
                raise Cancelled()
            phase("validating")
            if not job["converted"] and "ratio" in job:
                report_log("Using the existing OpenVINO weights. The requested INT4 ratio was not applied.\n")
            root = content
            if spec["kind"] == "zip":
                markers = ("model_index.json", "openvino_model.xml", "openvino_language_model.xml")
                if not any((content / marker).is_file() for marker in markers):
                    candidates = [child for child in content.iterdir() if child.is_dir()
                                  and any((child / marker).is_file() for marker in markers)]
                    if len(candidates) > 1:
                        raise ValueError("The ZIP contains multiple model exports. Choose an archive with one exported model.")
                    if candidates:
                        root = candidates[0]
            report = inspect_export(root)
            if spec.get("gguf_file") and (report.get("format") != "gguf" or report["gguf_parts"] != len(files)):
                raise ValueError("The downloaded content does not match the selected GGUF variant.")
            # ZIPs may have legal documents outside the enclosing export folder.
            # Preserve original paths so different notices never overwrite each other.
            if spec["kind"] == "zip":
                for path in content.rglob("*"):
                    relative = path.relative_to(content)
                    if path.is_file() and source_document(relative.as_posix()):
                        target = documents_dir / relative
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(path, target)
            document_paths = []
            if documents_dir.exists():
                target = root / "lazyrig-source-documents"
                suffix = 2
                while target.exists():
                    target = root / f"lazyrig-source-documents-{suffix}"
                    suffix += 1
                shutil.copytree(documents_dir, target)
                document_paths = sorted(p.relative_to(root).as_posix() for p in target.rglob("*") if p.is_file())
            provenance = _provenance(job, root, stage / "content" if job["converted"] else root,
                                     report, metadata.get("model_index.json", {}), document_paths)
            (root / "lazyrig-export.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
            if cancel.is_set():
                raise Cancelled()
            if dest.exists():
                dest.rmdir()  # succeeds only for an empty directory
            root.rename(dest)
            report["path"] = str(dest / Path(report["path"]).relative_to(root))
            job.update(inspection=report, file="")
            if job["registration"]:
                try:
                    model = self.service.register({**job["registration"], "path": report["path"]}, from_download=True)
                    job["model_id"] = model["id"]
                except Exception as exc:
                    job["registration_error"] = str(exc) + ". Model saved; use Register to retry."
            job["status"] = "completed"
        except Cancelled:
            job.update(status="cancelled", error="Download/conversion cancelled")
        except ExportStalled as exc:
            job.update(status="failed", error=str(exc), error_code="converter_stalled")
        except Exception as exc:
            job.update(status="failed", error=str(exc))
        finally:
            job["finished_at"] = time.time()
            try:
                for attempt in range(3):
                    try:
                        shutil.rmtree(stage)
                        break
                    except FileNotFoundError:
                        break
                    except OSError as exc:
                        if attempt == 2:
                            job["cleanup_error"] = f"Some temporary files could not be removed from {stage}. {exc}"
                        else:
                            time.sleep(.25 * (attempt + 1))
            finally:
                self._finish(job)

    def close(self):
        with self.lock:
            work = list(self.running.values())
            for cancel, _ in work:
                cancel.set()
        for _, thread in work:
            thread.join(35)
