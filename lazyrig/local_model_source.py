"""Read local model files and Hugging Face cache snapshots for an import."""
import os
from pathlib import Path
import re
import stat

from .worker import Cancelled


class LocalModelSource:
    def __init__(self, folder):
        self.root = folder.resolve()
        if self.root.name.startswith("models--") and (self.root / "snapshots").is_dir():
            snapshots = self.root / "snapshots"
            available = {p.name: p for p in snapshots.iterdir() if re.fullmatch("[0-9a-f]{40,64}", p.name)
                         and p.is_dir() and p.resolve() == p}
            ref = self.root / "refs" / "main"
            current = ref.read_text(encoding="utf-8").strip() if ref.is_file() and ref.resolve() == ref else ""
            if current in available:
                self.root = available[current]
            elif len(available) == 1:
                self.root = next(iter(available.values()))
            else:
                raise ValueError("Choose the downloaded revision folder under snapshots.")
        snapshot = next((p for p in (self.root, *self.root.parents)
                         if p.parent.name == "snapshots" and p.parent.parent.name.startswith("models--")), None)
        self.blobs = snapshot.parent.parent / "blobs" if snapshot else None
        self.revision = snapshot.name if snapshot else None

    def manifest(self, subfolder, cancel):
        def raise_walk_error(error):
            raise error

        selected = self.root / subfolder
        if not selected.is_dir() or selected.resolve() != selected:
            raise ValueError("Choose an existing model subfolder inside the selected folder.")
        markers = ("config.json", "model_index.json", "openvino_model.xml", "openvino_language_model.xml")
        if not any((selected / name).is_file() for name in markers):
            raise ValueError("Choose the model folder containing config.json or model_index.json, "
                             "or the root of an OpenVINO export.")
        files = set()
        roots = [selected]
        parent = selected
        while parent != self.root:
            parent = parent.parent
            for path in parent.iterdir():
                if path.name.startswith("."):
                    continue
                if path.is_file():
                    files.add(path.relative_to(self.root).as_posix())
                elif path.name.lower() in {"license", "licenses", "licence", "licences", "legal"} and path.resolve() == path:
                    roots.append(path)
        for root in roots:
            for directory, folders, names in os.walk(root, onerror=raise_walk_error):
                if cancel.is_set():
                    raise Cancelled()
                parent = Path(directory)
                # Skip cache metadata, directory symlinks and Windows junctions.
                folders[:] = [name for name in folders if not name.startswith(".")
                              and (parent / name).resolve() == parent / name]
                files.update((parent / name).relative_to(self.root).as_posix()
                             for name in names if not name.startswith("."))
        return {"siblings": [{"rfilename": name} for name in sorted(files)]}

    def stage_file(self, name, target, *, link_weights, cancel):
        if cancel.is_set():
            raise Cancelled()
        source = (self.root / name).resolve()
        if not source.is_relative_to(self.root) and source.parent != self.blobs:
            raise ValueError(f"Model file points outside the selected folder or its snapshot blobs: {name}")
        if not source.is_file():
            raise ValueError(f"Model file is missing or unreadable: {name}")
        if name.endswith((".safetensors", ".bin")) and source.stat().st_size <= 1024:
            if source.read_bytes().startswith(b"version https://git-lfs.github.com/spec/"):
                raise ValueError(f"{name} is a Git LFS pointer. Download the actual weights first.")
        target.parent.mkdir(parents=True, exist_ok=True)
        # Only the converter's temporary input can share weights with the source.
        # A saved OpenVINO export always gets independent files.
        # Windows prevents removing a read-only hard link during cleanup. A copy
        # keeps its independent writable attributes without modifying the source.
        readonly = getattr(source.stat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_READONLY
        if link_weights and name.endswith(".safetensors") and not readonly:
            try:
                os.link(source, target)
                return
            except OSError:
                try:
                    target.symlink_to(source)
                    return
                except OSError:
                    pass  # Cross-volume imports also work without symlink privileges.
        with source.open("rb") as reader, target.open("xb") as writer:
            while chunk := reader.read(1024 * 1024):
                if cancel.is_set():
                    raise Cancelled()
                writer.write(chunk)
