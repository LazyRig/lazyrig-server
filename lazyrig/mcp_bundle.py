"""Safe, non-executing import of MCP Bundle (.mcpb) archives.

An import stages bytes, reviews a manifest, and installs a disconnected stdio
configuration. No installer, runtime probe or bundle command is executed here.
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import sys
import time
import unicodedata
import uuid
import zlib
from zipfile import ZipFile, BadZipFile, ZIP_STORED, ZIP_DEFLATED

from .mcp_host import MCPHostError, _atomic, _id

MAX_UPLOAD_BYTES = 64 * 1024 * 1024
MAX_EXPANDED_BYTES = 256 * 1024 * 1024
MAX_FILE_BYTES = 64 * 1024 * 1024
MAX_MANIFEST_BYTES = 1024 * 1024
MAX_FILES = 20000
STAGE_TTL = 24 * 60 * 60
MAX_STAGED_BUNDLES = 8
VERSIONS = {"0.1", "0.2", "0.3", "0.4"}
PLATFORMS = {"linux", "darwin", "win32"}
VARIABLE = re.compile(r"\$\{([^{}]+)\}")
RESERVED = re.compile(r"(?:CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])(?:\..*)?\Z", re.I)
ROOT = Path(__file__).resolve().parents[1]


def _fail(message, code="invalid_mcp_bundle", status=400):
    raise MCPHostError(message, code, status)


def _text(value, label, limit=8192, *, empty=False):
    if not isinstance(value, str) or "\x00" in value or len(value) > limit or (not empty and not value.strip()):
        _fail("Invalid bundle " + label)
    try:
        value.encode("utf-8")
    except UnicodeError:
        _fail("Bundle " + label + " contains invalid Unicode")
    return value


def _safe_path(name, *, directory=False):
    if not isinstance(name, str) or not name or "\\" in name or name.startswith("/") or "\x00" in name:
        _fail("Bundle contains an unsafe archive path")
    stripped = name[:-1] if directory and name.endswith("/") else name
    parts = stripped.split("/")
    if len(parts) > 40 or len(stripped) > 1024 or any(not p or p in {".", ".."} for p in parts):
        _fail("Bundle contains an unsafe or excessively nested archive path")
    for part in parts:
        if (len(part) > 240 or part.endswith((" ", ".")) or RESERVED.fullmatch(part) or
                any(ord(c) < 32 or ord(c) == 127 or c in '<>:"|?*' for c in part)):
            _fail("Bundle contains a path that is unsafe on Windows")
    return PurePosixPath(*parts).as_posix()


def _member_path(info):
    if info.orig_filename != info.filename:
        _fail("Bundle contains a member name altered by the ZIP reader")
    return _safe_path(info.orig_filename, directory=info.is_dir())


def _unique_json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                _fail("Bundle JSON contains duplicate object keys")
            result[key] = value
        return result
    try:
        return json.loads(raw, object_pairs_hook=pairs,
                          parse_constant=lambda value: _fail("Bundle JSON contains non-finite numbers"))
    except (ValueError, UnicodeError, RecursionError) as exc:
        if isinstance(exc, MCPHostError):
            raise
        _fail("Bundle manifest is not valid UTF-8 JSON")


def _archive(payload, extract_to=None):
    """Validate every member and CRC before any installation is published."""
    if not isinstance(payload, bytes) or not 1 <= len(payload) <= MAX_UPLOAD_BYTES:
        _fail("MCP bundle upload must be 1 byte–64 MiB", "bundle_upload_limit", 413)
    try:
        zipped = ZipFile(io.BytesIO(payload))
    except (BadZipFile, OSError):
        _fail("The selected file is not a valid MCP ZIP bundle")
    with zipped:
        members = zipped.infolist()
        if not members or len(members) > MAX_FILES:
            _fail("Bundle must contain 1–20,000 archive entries", "bundle_file_limit", 413)
        names, files, expanded = set(), set(), 0
        normalized = []
        for info in members:
            name = _member_path(info)
            key = unicodedata.normalize("NFC", name).casefold()
            if key in names:
                _fail("Bundle contains duplicate or case-colliding archive paths")
            names.add(key)
            mode = (info.external_attr >> 16) & 0xffff
            kind = stat.S_IFMT(mode)
            if kind not in {0, stat.S_IFREG, stat.S_IFDIR} or (info.external_attr & 0x400):
                _fail("Bundle links and special files are not supported")
            if (kind == stat.S_IFDIR) != info.is_dir() and kind != 0:
                _fail("Bundle contains conflicting file/directory metadata")
            if info.flag_bits & 1 or info.compress_type not in {ZIP_STORED, ZIP_DEFLATED}:
                _fail("Encrypted or unsupported-compression bundle entries are not supported")
            if info.file_size > MAX_FILE_BYTES:
                _fail("A bundle file exceeds 64 MiB", "bundle_expansion_limit", 413)
            expanded += info.file_size
            if expanded > MAX_EXPANDED_BYTES:
                _fail("Expanded bundle exceeds 256 MiB", "bundle_expansion_limit", 413)
            if info.file_size > 1024 * 1024 and info.file_size > max(1, info.compress_size) * 1000:
                _fail("Bundle compression ratio exceeds the safe import limit", "bundle_expansion_limit", 413)
            if not info.is_dir():
                files.add(key)
            normalized.append((info, name, mode))
        for _, name, _ in normalized:
            for parent in PurePosixPath(name).parents:
                if str(parent) == ".":
                    continue
                if unicodedata.normalize("NFC", str(parent)).casefold() in files:
                    _fail("Bundle has a file/directory path conflict")
        manifest = None
        actual_total = 0
        for info, name, mode in normalized:
            if info.is_dir():
                if info.file_size:
                    _fail("Bundle directory entry unexpectedly contains data")
                if extract_to is not None:
                    (extract_to / name).mkdir(parents=True, exist_ok=True, mode=0o700)
                continue
            target = None
            chunks = [] if name == "manifest.json" else None
            if name == "manifest.json" and info.file_size > MAX_MANIFEST_BYTES:
                _fail("Bundle manifest exceeds 1 MiB", "bundle_manifest_limit", 413)
            if extract_to is not None:
                destination = extract_to / name
                destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                target = destination.open("xb")
            count = 0
            try:
                with zipped.open(info) as source:
                    while True:
                        chunk = source.read(64 * 1024)
                        if not chunk:
                            break
                        count += len(chunk)
                        actual_total += len(chunk)
                        if count > MAX_FILE_BYTES or actual_total > MAX_EXPANDED_BYTES:
                            _fail("Bundle decompression exceeds its safe limit", "bundle_expansion_limit", 413)
                        if chunks is not None:
                            chunks.append(chunk)
                        if target is not None:
                            target.write(chunk)
                if count != info.file_size:
                    _fail("Bundle contains an inconsistent entry size")
            except (BadZipFile, RuntimeError, EOFError, OSError, zlib.error):
                _fail("Bundle could not be read completely or failed its ZIP integrity check")
            finally:
                if target is not None:
                    target.close()
            if extract_to is not None:
                # Ordinary owner execute permission is useful for bundled
                # binaries; never preserve setuid/setgid or world-write bits.
                os.chmod(extract_to / name, 0o700 if mode & 0o111 else 0o600)
            if chunks is not None:
                manifest = _unique_json(b"".join(chunks))
        if manifest is None:
            _fail("Bundle must contain manifest.json at its archive root")
        return manifest, {"files": len(files), "unpacked_bytes": actual_total,
                          "members": {name for _, name, _ in normalized},
                          "file_names": {name for info, name, _ in normalized if not info.is_dir()}}


def _manifest(raw):
    if not isinstance(raw, dict):
        _fail("Bundle manifest must be a JSON object")
    manifest = copy.deepcopy(raw)
    version = raw.get("manifest_version", raw.get("dxt_version"))
    if not isinstance(version, str) or version not in VERSIONS or (raw.get("dxt_version") and raw.get("manifest_version") and raw["dxt_version"] != raw["manifest_version"]):
        _fail("Supported MCP bundle manifest versions are 0.1, 0.2, 0.3 and 0.4", "unsupported_bundle_version")
    manifest["manifest_version"] = version
    for field, limit in (("name", 200), ("version", 100), ("description", 16000)):
        _text(raw.get(field), field, limit)
    if "display_name" in raw:
        _text(raw["display_name"], "display name", 200)
    if not isinstance(raw.get("author"), dict):
        _fail("Bundle author must be an object")
    _text(raw["author"].get("name"), "author name", 500)
    server = raw.get("server")
    if not isinstance(server, dict) or not isinstance(server.get("type"), str) or server.get("type") not in {"node", "python", "binary", "uv"}:
        _fail("Bundle server must use node, python, binary or uv")
    if server["type"] == "uv" and version != "0.4":
        _fail("The uv bundle runtime requires manifest version 0.4")
    entry = _safe_path(_text(server.get("entry_point"), "entry point", 1024))
    manifest["server"]["entry_point"] = entry
    config = server.get("mcp_config")
    if config is None and server["type"] == "uv":
        manifest["server"]["mcp_config"] = {"command": "uv", "args": ["run", "--directory", "${__dirname}", entry]}
        manifest["server"]["managed"] = True
    else:
        if not isinstance(config, dict):
            _fail("Bundle server must define an mcp_config command")
        _config_shape(config, complete=True)
        overrides = config.get("platform_overrides", {})
        if not isinstance(overrides, dict):
            _fail("Bundle platform_overrides must be an object")
        for platform, override in overrides.items():
            if platform not in PLATFORMS or not isinstance(override, dict):
                _fail("Bundle has an unsupported platform override")
            _config_shape(override, complete=False)
    compatibility = raw.get("compatibility", {})
    if not isinstance(compatibility, dict):
        _fail("Bundle compatibility must be an object")
    platforms = compatibility.get("platforms", sorted(PLATFORMS))
    if not isinstance(platforms, list) or any(not isinstance(p, str) or p not in PLATFORMS for p in platforms):
        _fail("Bundle compatibility.platforms is invalid")
    runtimes = compatibility.get("runtimes", {})
    if not isinstance(runtimes, dict):
        _fail("Bundle runtime requirements must be an object")
    for key, value in runtimes.items():
        _text(value, "runtime requirement", 500)
    options = raw.get("user_config", {})
    if not isinstance(options, dict) or len(options) > 64:
        _fail("Bundle user_config must contain at most 64 fields")
    for key, option in options.items():
        if (not isinstance(key, str) or not key or len(key) > 120 or
                any(ord(c) < 32 or c in "{}" for c in key) or not isinstance(option, dict)):
            _fail("Bundle contains an invalid user configuration field")
        if not isinstance(option.get("type"), str) or option.get("type") not in {"string", "number", "boolean", "file", "directory"}:
            _fail("Bundle user configuration has an unsupported type")
        _text(option.get("title"), "configuration title", 500)
        _text(option.get("description", ""), "configuration description", 4000, empty=True)
        for flag in ("required", "multiple", "sensitive"):
            if flag in option and not isinstance(option[flag], bool):
                _fail("Bundle configuration flags must be boolean")
        if option.get("multiple") and option["type"] not in {"string", "file", "directory"}:
            _fail("Multiple bundle values are supported for string, file and directory fields")
        for bound in ("min", "max"):
            if bound in option and (isinstance(option[bound], bool) or not isinstance(option[bound], (int, float)) or not math.isfinite(option[bound])):
                _fail("Bundle numeric limits must be finite numbers")
        if "min" in option and "max" in option and option["min"] > option["max"]:
            _fail("Bundle configuration minimum exceeds its maximum")
    return manifest


def _config_shape(config, *, complete):
    if complete or "command" in config:
        _text(config.get("command"), "command", 4096)
    if "args" in config and (not isinstance(config["args"], list) or len(config["args"]) > 128 or
                              any(not isinstance(v, str) or "\x00" in v or len(v) > 16384 for v in config["args"])):
        _fail("Bundle args must be an array of strings")
    for value in config.get("args", []):
        _text(value, "argument", 16384, empty=True)
    if "env" in config and (not isinstance(config["env"], dict) or len(config["env"]) > 64 or
                             any(not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k) or not isinstance(v, str) or "\x00" in v or len(v) > 16384 for k, v in config["env"].items())):
        _fail("Bundle env must be a string map")
    for value in config.get("env", {}).values():
        _text(value, "environment value", 16384, empty=True)
    if "cwd" in config:
        _fail("Bundle mcp_config.cwd is not part of MCPB; the bundle root is used as working directory")


def _effective(manifest):
    base = manifest["server"]["mcp_config"]
    result = {"command": base["command"], "args": list(base.get("args", [])), "env": dict(base.get("env", {}))}
    override = base.get("platform_overrides", {}).get(sys.platform, {})
    for key in ("command", "args"):
        if key in override:
            result[key] = copy.deepcopy(override[key])
    result["env"].update(override.get("env", {}))
    return result


def _system_variables(root):
    home = str(Path.home())
    return {"__dirname": str(root), "HOME": home, "DESKTOP": str(Path(home) / "Desktop"),
            "DOCUMENTS": str(Path(home) / "Documents"), "DOWNLOADS": str(Path(home) / "Downloads"),
            "pathSeparator": os.sep, "/": os.sep}


def _replace(text, variables, field):
    if "${" in VARIABLE.sub("", text):
        _fail("Bundle contains a malformed variable in " + field)
    def replacement(match):
        key = match[1]
        if key not in variables:
            _fail("Bundle uses an unknown or unset variable in " + field)
        value = variables[key]
        if isinstance(value, list):
            _fail("Multiple bundle values must occupy a whole argument in " + field)
        return value
    return VARIABLE.sub(replacement, text)


def _value(key, option, value):
    multiple = option.get("multiple", False)
    if multiple:
        if not isinstance(value, list) or len(value) > 128:
            _fail("Bundle field " + key + " requires an array with at most 128 entries")
        if any(not isinstance(v, str) or "\x00" in v or len(v) > 8192 for v in value):
            _fail("Bundle field " + key + " requires string values")
        for item in value:
            _text(item, "field " + key, 8192, empty=True)
        if option.get("required") and (not value or any(not v.strip() for v in value)):
            _fail("Required bundle field is empty: " + key)
        return value
    kind = option["type"]
    if kind == "boolean":
        if not isinstance(value, bool):
            _fail("Bundle field " + key + " requires a boolean")
    elif kind == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            _fail("Bundle field " + key + " requires a finite number")
        if ("min" in option and value < option["min"]) or ("max" in option and value > option["max"]):
            _fail("Bundle field " + key + " is outside its numeric range")
    else:
        if not isinstance(value, str) or "\x00" in value or len(value) > 8192:
            _fail("Bundle field " + key + " requires a text value")
        _text(value, "field " + key, 8192, empty=True)
        if option.get("required") and not value.strip():
            _fail("Required bundle field is empty: " + key)
    return value


def _string_value(value):
    if isinstance(value, list):
        return [_string_value(v) for v in value]
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _launch(manifest, root, supplied):
    if not isinstance(supplied, dict):
        _fail("Bundle user_config values must be an object")
    options = manifest.get("user_config", {})
    if any(key not in options for key in supplied):
        _fail("Unknown bundle configuration field")
    variables = _system_variables(root)
    secrets, sensitive = [], set()
    for key, option in options.items():
        if key in supplied:
            value = supplied[key]
        elif "default" in option:
            value = option["default"]
            if isinstance(value, str):
                value = _replace(value, variables, "default for " + key)
            elif isinstance(value, list):
                value = [_replace(v, variables, "default for " + key) if isinstance(v, str) else v for v in value]
        elif option.get("required"):
            _fail("Required bundle field is missing: " + key, "bundle_config_required")
        else:
            value = [] if option.get("multiple") else False if option["type"] == "boolean" else 0 if option["type"] == "number" else ""
        value = _value(key, option, value)
        encoded = _string_value(value)
        variables["user_config." + key] = encoded
        if option.get("sensitive"):
            sensitive.add("user_config." + key)
            secrets.extend(v for v in (encoded if isinstance(encoded, list) else [encoded]) if v)
    effective = _effective(manifest)
    secret_fields = {"args": []}
    command_template = effective["command"]
    command = _replace(command_template, variables, "command")
    if any(key in sensitive for key in VARIABLE.findall(command_template)):
        secret_fields["command"] = True
    args = []
    for template in effective["args"]:
        exact = VARIABLE.fullmatch(template)
        values = variables.get(exact[1]) if exact else None
        secret = any(key in sensitive for key in VARIABLE.findall(template))
        if isinstance(values, list):
            if secret:
                secret_fields["args"].extend(range(len(args), len(args) + len(values)))
            args.extend(values)
        else:
            if secret:
                secret_fields["args"].append(len(args))
            args.append(_replace(template, variables, "args"))
    env = {key: _replace(value, variables, "env." + key) for key, value in effective["env"].items()}
    # Relative bundled executable paths must resolve independently of PATH.
    if not os.path.isabs(command) and ("/" in command or "\\" in command or manifest["server"]["type"] == "binary"):
        relative = _safe_path(command.removeprefix("./").replace("\\", "/"))
        candidate = root / relative
        if candidate.is_file() or manifest["server"]["type"] == "binary":
            command = str(candidate)
    return {"name": manifest.get("display_name", manifest["name"]), "transport": "stdio", "command": command,
            "args": args, "cwd": str(root), "env": env, "timeout": 60, "approval": "ask"}, secrets, secret_fields


def _runtime_command(command, server_type, *, members=None, root=None):
    """Find executable bytes without running a process, version check or installer."""
    if "${" in command:
        return command, None
    path = Path(command)
    if path.is_absolute():
        if root is not None:
            try:
                relative = path.relative_to(root).as_posix()
            except ValueError:
                relative = None
            if (sys.platform == "win32" and server_type == "binary" and relative is not None and
                    not command.lower().endswith(".exe") and members is not None and relative + ".exe" in members):
                return command + ".exe", True
            if relative is not None and members is not None and relative in members:
                return str(path), True
        return command, path.is_file()
    if "/" in command or "\\" in command:
        relative = command.removeprefix("./").replace("\\", "/")
        if (sys.platform == "win32" and server_type == "binary" and not command.lower().endswith(".exe") and
                members is not None and relative + ".exe" in members and root is not None):
            return str(root / (relative + ".exe")), True
        if members is not None and relative in members and root is not None:
            return str(root / relative), True
        return command, False
    if (sys.platform == "win32" and server_type == "binary" and not command.lower().endswith(".exe") and
            root is not None and members is not None and command + ".exe" in members):
        return str(root / (command + ".exe")), True
    found = shutil.which(command)
    if found:
        return found, True
    if command.lower() in {"python", "python3", "python.exe", "python3.exe"} and server_type == "python":
        return sys.executable, True
    if command.lower() in {"uv", "uv.exe"}:
        executable = "uv.exe" if os.name == "nt" else "uv"
        for candidate in sorted((ROOT / ".runtime").glob("uv-*/" + executable), reverse=True):
            if candidate.is_file():
                return str(candidate), True
    if server_type == "binary" and root is not None and members is not None and command in members:
        return str(root / command), True
    if sys.platform == "win32" and server_type == "binary" and root is not None and members is not None and command + ".exe" in members:
        return str(root / (command + ".exe")), True
    return command, False


def _bundle_fs_path(path):
    """Use Win32 extended paths for internal bundle filesystem operations."""
    if os.name != "nt":
        return path
    value = os.path.abspath(path)
    slash = chr(92)
    unc = slash * 2
    prefix = unc + "?" + slash
    if value.startswith(prefix):
        return Path(value)
    if value.startswith(unc):
        return Path(prefix + "UNC" + slash + value[2:])
    return Path(prefix + value)


class BundleManager:
    def __init__(self, data_dir):
        self.data_dir = Path(data_dir).resolve()
        self.directory = self.data_dir / "mcp-bundles"
        self.staging = self.directory / "staging"
        self.installed = self.directory / "installed"

    def _check_roots(self):
        for path in (self.directory, self.staging, self.installed):
            if path.is_symlink() or (path.exists() and not path.is_dir()):
                _fail("Unsafe MCP bundle storage path", "unsafe_bundle_storage", 409)

    def _stage(self, bundle_id):
        self._check_roots()
        return self.staging / _id(bundle_id)

    def _read_stage(self, bundle_id):
        stage = self._stage(bundle_id)
        if stage.is_symlink() or (stage / "stage.json").is_symlink() or (stage / "bundle.mcpb").is_symlink():
            _fail("Unsafe bundle staging path", "unsafe_bundle_storage", 409)
        try:
            record = json.loads((stage / "stage.json").read_text(encoding="utf-8"))
            if (not isinstance(record, dict) or record.get("id") != bundle_id or
                    isinstance(record.get("created"), bool) or not isinstance(record.get("created"), (int, float)) or
                    not math.isfinite(record["created"])):
                raise ValueError()
        except (OSError, ValueError):
            _fail("Bundle preview expired or was discarded; select the file again", "bundle_not_found", 404)
        if time.time() - record.get("created", 0) > STAGE_TTL:
            _fail("Bundle preview expired; select the file again", "bundle_expired", 410)
        return stage, record

    def _preview(self, bundle_id, manifest, stats, digest):
        root = self.installed / bundle_id
        effective = _effective(manifest)
        variables = _system_variables(root)
        command = VARIABLE.sub(lambda match: variables.get(match[1], match[0]), effective["command"])
        command, available = _runtime_command(command, manifest["server"]["type"], members=stats["file_names"], root=root)
        supported = manifest.get("compatibility", {}).get("platforms", sorted(PLATFORMS))
        compatible = sys.platform in supported
        warnings = ["Publisher signature has not been verified.", "Import saves files and a disconnected connection; Connect explicitly runs its command."]
        requirements = manifest.get("compatibility", {}).get("runtimes", {})
        if requirements:
            warnings.append("Runtime version requirements are shown but have not been checked. Use a compatible installed runtime.")
        if manifest["server"]["type"] == "uv":
            warnings.append("Connecting a uv bundle may download Python or dependencies. Import does not run uv.")
        if not compatible:
            warnings.append("This bundle does not declare support for the current server platform.")
        if available is False:
            warnings.append("The required executable is not available. Install its runtime, then inspect the bundle again.")
        options = {}
        for key, option in manifest.get("user_config", {}).items():
            options[key] = {field: copy.deepcopy(option[field]) for field in ("type", "title", "description", "required", "multiple", "sensitive", "min", "max") if field in option}
            options[key]["has_default"] = "default" in option
            if "default" in option and not option.get("sensitive"):
                default = copy.deepcopy(option["default"])
                if isinstance(default, str):
                    default = _replace(default, variables, "default for " + key)
                elif isinstance(default, list):
                    default = [_replace(v, variables, "default for " + key) if isinstance(v, str) else v for v in default]
                options[key]["default"] = default
        author = {field: manifest["author"][field] for field in ("name", "url", "email") if isinstance(manifest["author"].get(field), str)}
        return {"bundle_id": bundle_id, "name": manifest["name"], "display_name": manifest.get("display_name", manifest["name"]),
                "version": manifest["version"], "description": manifest["description"], "author": author,
                "manifest_version": manifest["manifest_version"], "server_type": manifest["server"]["type"],
                "entry_point": manifest["server"]["entry_point"], "platform": {"current": sys.platform, "supported": supported, "compatible": compatible},
                "runtime": {"type": manifest["server"]["type"], "command": command, "available": available,
                            "requirements": requirements, "managed": bool(manifest["server"].get("managed"))},
                "user_config": options, "files": stats["files"], "unpacked_bytes": stats["unpacked_bytes"],
                "sha256": digest, "signature": "not_verified", "warnings": warnings,
                "can_install": compatible and available is not False}

    def inspect(self, payload, filename="bundle.mcpb"):
        self._check_roots()
        _text(filename, "filename", 250)
        if not filename.lower().endswith(".mcpb") or "/" in filename or "\\" in filename:
            _fail("Select an .mcpb bundle file")
        raw, stats = _archive(payload)
        manifest = _manifest(raw)
        entry = manifest["server"]["entry_point"]
        windows_binary_entry = sys.platform == "win32" and manifest["server"]["type"] == "binary" and entry + ".exe" in stats["file_names"]
        if entry not in stats["file_names"] and not windows_binary_entry:
            _fail("Bundle entry_point is absent from the archive")
        if manifest["server"]["type"] == "uv":
            if "pyproject.toml" not in stats["file_names"]:
                _fail("A uv bundle requires pyproject.toml at its archive root")
            if any(name.startswith(("server/lib/", "server/venv/", "server/.venv/", ".venv/", "venv/")) for name in stats["members"]):
                _fail("A uv bundle must not include server/lib or a prebuilt virtual environment")
        if self.staging.is_dir():
            for path in self.staging.iterdir():
                if path.is_symlink() or not path.is_dir() or not re.fullmatch(r"[a-f0-9]{32}", path.name):
                    continue
                try:
                    created = path.stat().st_mtime
                    metadata = path / "stage.json"
                    if not metadata.is_symlink() and metadata.is_file() and metadata.stat().st_size <= 65536:
                        staged = json.loads(metadata.read_text(encoding="utf-8"))
                        if isinstance(staged, dict) and isinstance(staged.get("created"), (int, float)):
                            created = min(created, staged["created"])
                    expired = time.time() - created > STAGE_TTL
                except (OSError, ValueError, TypeError):
                    continue
                if expired:
                    shutil.rmtree(path)
            if len(list(self.staging.iterdir())) >= MAX_STAGED_BUNDLES:
                _fail("Too many bundle previews are pending. Install or discard an earlier preview first", "bundle_stage_limit", 429)
        bundle_id, digest = uuid.uuid4().hex, hashlib.sha256(payload).hexdigest()
        preview = self._preview(bundle_id, manifest, stats, digest)
        stage = self._stage(bundle_id)
        stage.mkdir(parents=True, exist_ok=False, mode=0o700)
        try:
            descriptor = os.open(stage / "bundle.mcpb", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            _atomic(stage / "stage.json", {"id": bundle_id, "created": time.time(), "sha256": digest, "filename": filename})
        except BaseException:
            shutil.rmtree(stage, ignore_errors=True)
            raise
        return preview

    def prepare_install(self, bundle_id, supplied):
        self._check_roots()
        stage, record = self._read_stage(bundle_id)
        payload = (stage / "bundle.mcpb").read_bytes()
        if hashlib.sha256(payload).hexdigest() != record["sha256"]:
            _fail("Staged bundle changed after inspection; select the original file again", "bundle_changed", 409)
        raw, stats = _archive(payload)
        manifest = _manifest(raw)
        preview = self._preview(bundle_id, manifest, stats, record["sha256"])
        if not preview["can_install"]:
            _fail("Bundle cannot be installed on this platform with the currently available runtime", "bundle_incompatible", 409)
        destination = self.installed / bundle_id
        config, secrets, secret_fields = _launch(manifest, destination, supplied)
        command, available = _runtime_command(config["command"], manifest["server"]["type"], members=stats["file_names"], root=destination)
        if not available:
            _fail("Configured bundle executable is unavailable; install the required runtime before importing", "bundle_runtime_missing", 409)
        config["command"] = command
        inputs_digest = hashlib.sha256(json.dumps(supplied, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()
        metadata = {"id": bundle_id, "name": manifest["name"], "version": manifest["version"],
                    "type": manifest["server"]["type"], "sha256": record["sha256"], "inputs_digest": inputs_digest}
        self.installed.mkdir(parents=True, exist_ok=True, mode=0o700)
        temporary = _bundle_fs_path(self.installed / (".install-" + uuid.uuid4().hex))
        destination_fs = _bundle_fs_path(destination)
        temporary.mkdir(mode=0o700)
        try:
            _archive(payload, temporary)
            if destination_fs.exists():
                # Caller checks registered bundle ownership first. This is an
                # uncommitted install left by a prior interrupted attempt.
                self.remove_files(bundle_id, discard_stage=False)
            os.replace(temporary, destination_fs)
        except BaseException:
            shutil.rmtree(temporary, ignore_errors=True)
            raise
        return {"config": config, "metadata": metadata, "secret_values": secrets,
                "secret_fields": secret_fields, "warnings": preview["warnings"], "directory": destination}

    def discard(self, bundle_id):
        stage = self._stage(bundle_id)
        if stage.is_symlink():
            _fail("Unsafe bundle staging directory")
        # Missing previews are already discarded. Report other filesystem
        # failures so the dashboard does not claim that a staged file is gone.
        if stage.exists():
            shutil.rmtree(stage)
        return {"ok": True, "bundle_id": bundle_id}

    def remove_files(self, bundle_id, *, discard_stage=True):
        _id(bundle_id)
        self._check_roots()
        destination = _bundle_fs_path(self.installed / bundle_id)
        if destination.is_symlink():
            # Unlink the owned link itself, never traverse its target.
            destination.unlink()
        elif destination.exists():
            shutil.rmtree(destination)
        if discard_stage:
            self.discard(bundle_id)
