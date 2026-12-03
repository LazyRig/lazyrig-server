"""Observe one exporter process tree and the IR files in its private staging area."""
import os
import time
from pathlib import Path

try:
    import psutil
except (ImportError, OSError):  # Older installations still report files and log output.
    psutil = None


class ExportStalled(TimeoutError):
    pass


def _process_counters(pid):
    if psutil is None:
        return None
    try:
        parent = psutil.Process(pid)
        counters = {}
        for process in [parent, *parent.children(recursive=True)]:
            try:
                with process.oneshot():
                    cpu = process.cpu_times()
                    io = process.io_counters()
                    counters[process.pid] = (cpu.user + cpu.system, io.read_bytes, io.write_bytes)
            except psutil.NoSuchProcess:
                continue
        return counters or None
    except (psutil.Error, OSError, AttributeError, NotImplementedError):
        return None


def _export_files(output):
    files = {}
    for root, _, names in os.walk(output):
        for name in names:
            if name.endswith((".xml", ".bin")):
                path = Path(root, name)
                try:
                    stat = path.stat()
                except OSError:
                    continue  # Optimum can replace an intermediate IR between samples.
                files[path.relative_to(output).as_posix()] = (stat.st_size, stat.st_mtime_ns)
    return files


class ExportActivity:
    def __init__(self, output, notify, *, interval=4, idle_limit=600, exit_grace=30):
        self.output = Path(output)
        self.work_dir = self.output.parent / "converter-work"
        self.receipt = self.output.parent / ".lazyrig-export-finished"
        self.notify = notify
        self.interval = interval
        self.idle_limit = idle_limit
        self.exit_grace = exit_grace
        self.last_sample = None
        self.counters = None
        self.files = {}
        self.last_file = ""
        self.idle = 0
        self.received_log = False
        self.finished_since = None

    def poll(self, pid, received_log):
        """Return True only if a successfully finished exporter lingers during shutdown."""
        self.received_log |= received_log
        now = time.monotonic()
        gap = now - self.last_sample if self.last_sample is not None else 0
        if self.last_sample is not None and gap < self.interval:
            return False
        counters = _process_counters(pid)
        files = _export_files(self.output)
        files.update({"intermediate/" + key: value for key, value in _export_files(self.work_dir).items()})
        files_changed = files != self.files
        changed = [name for name, value in files.items() if self.files.get(name) != value]
        if changed:
            self.last_file = max(changed, key=lambda name: files[name][1])
            if self.last_file.startswith("intermediate/"):
                # Hide Optimum's random temporary folder name from the dashboard.
                parts = self.last_file.split("/")
                self.last_file = "/".join(parts[2:]) or parts[-1]
        comparable = counters is not None and self.counters is not None and counters.keys() == self.counters.keys()
        signal = "quiet" if comparable else "sampling"
        if files_changed:
            signal = "files"
        elif comparable and any(v[0] > self.counters[p][0] for p, v in counters.items()):
            signal = "cpu"
        elif comparable and any(v[1:] != self.counters[p][1:] for p, v in counters.items()):
            signal = "io"
        elif self.received_log:
            signal = "log"
        elif counters is None:
            signal = "unavailable"
        # Only continuously observed idle time counts. Machine sleep, lost access
        # to a child, or a delayed sample must never kill a busy, silent export.
        self.idle = self.idle + gap if signal == "quiet" and gap <= max(30, self.interval * 3) else 0
        self.last_sample, self.counters, self.files = now, counters, files
        self.received_log = False
        if self.receipt.is_file():
            if self.finished_since is None or files_changed:
                self.finished_since = now
            signal = "finishing"
        if self.notify:
            self.notify({"checked_at": time.time(), "signal": signal, "idle_seconds": int(self.idle),
                         "idle_limit_seconds": self.idle_limit, "output_bytes": sum(s[0] for s in files.values()),
                         "output_files": len(files), "last_file": self.last_file})
        if self.finished_since is not None:
            return now - self.finished_since >= self.exit_grace
        if self.idle >= self.idle_limit:
            raise ExportStalled(f"Conversion stopped after {self.idle_limit:g} seconds without converter CPU or I/O "
                                "activity, new log output, or changes to its OpenVINO files.")
        return False
