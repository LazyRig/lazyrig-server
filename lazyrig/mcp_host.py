"""MCP client host for external tools in LazyRig Chat.

Configuration never starts a process. Explicit connections own their transports
on one asyncio thread; durable tool-call identities are committed before RPC.
A lost connection or process restart never automatically replays an operation.
"""
from __future__ import annotations

import asyncio
import base64
import binascii
import copy
from contextlib import asynccontextmanager, AsyncExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import re
import threading
import time
from urllib.parse import urlsplit, urlunsplit
import uuid
from . import __version__
from .mcp_runtime import dependency_error

SERVER_LIMIT = 16
TOOLS_PER_SERVER = 256
CATALOG_BYTES = 2 * 1024 * 1024
ARGUMENT_BYTES = 1024 * 1024
RESULT_BYTES = 16 * 1024 * 1024
IMAGE_BYTES = 10 * 1024 * 1024
IMAGE_TYPES = {"image/png", "image/jpeg", "image/webp", "image/gif"}
ACTIVE_CALL_LIMIT = 32
TERMINAL = {"completed", "failed", "cancelled", "interrupted"}
ID_RE = re.compile(r"[a-f0-9]{32}\Z")


class MCPHostError(ValueError):
    def __init__(self, message, code="invalid_mcp_request", status=400):
        super().__init__(message)
        self.code, self.status = code, status


def _json_bytes(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")


def _unwrap_toolset_image(payload):
    """Promote a typed image in a toolset JSON return; never forward its base64 as text."""
    if not isinstance(payload, dict) or not isinstance(nested := payload.get("returnValue"), dict):
        return payload, None
    wrapped = nested.get("image")
    if not isinstance(wrapped, dict) or not {"mimeType", "data"} <= wrapped.keys():
        return payload, None
    mime, data = wrapped["mimeType"], wrapped["data"]
    message, image = "Image omitted: unsupported or invalid embedded raster image.", None
    if isinstance(mime, str) and mime in IMAGE_TYPES and isinstance(data, str):
        if len(data) > 4 * ((IMAGE_BYTES + 2) // 3):
            message = "Image omitted: embedded image exceeds the 10 MiB limit."
        else:
            try:
                decoded = base64.b64decode(data, validate=True)
            except (ValueError, binascii.Error):
                decoded = b""
            if len(decoded) > IMAGE_BYTES:
                message = "Image omitted: embedded image exceeds the 10 MiB limit."
            elif (
                mime == "image/png" and decoded.startswith(b"\x89PNG\r\n\x1a\n")
                or mime == "image/jpeg" and decoded.startswith(b"\xff\xd8\xff")
                or mime == "image/webp" and decoded.startswith(b"RIFF") and decoded[8:12] == b"WEBP"
                or mime == "image/gif" and decoded[:6] in {b"GIF87a", b"GIF89a"}
            ):
                image = {"type": "image", "mimeType": mime, "data": data}
                message = "Image attached as an MCP image block."
    return {**payload, "returnValue": {**nested, "image": message}}, image


def _atomic(path, value):
    """Replace a private JSON file only after all bytes reach the filesystem."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(_json_bytes(value))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        os.chmod(path, 0o600)
        if os.name != "nt":
            directory_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    finally:
        temporary.unlink(missing_ok=True)


def _id(value):
    if not isinstance(value, str) or not ID_RE.fullmatch(value):
        raise MCPHostError("ID must be 32 lowercase hexadecimal characters")
    return value


def _string(value, field, maximum=4096, empty=False):
    if not isinstance(value, str) or "\x00" in value or len(value) > maximum or (not empty and not value.strip()):
        raise MCPHostError(f"Invalid {field}")
    return value


def _error_result(message):
    return {"content": [{"type": "text", "text": message}], "isError": True}


def _exception_message(exc):
    if isinstance(exc, BaseExceptionGroup):
        return "; ".join(_exception_message(child) for child in exc.exceptions[:3])
    return str(exc) or type(exc).__name__


def _validate_arguments(arguments, schema):
    from jsonschema import Draft202012Validator
    from jsonschema.validators import validator_for
    from referencing import Registry
    from referencing.exceptions import NoSuchResource
    def no_external_resource(uri):
        raise NoSuchResource(ref=uri)
    try:
        validator = validator_for(schema, default=Draft202012Validator)
        validator.check_schema(schema)
        validator(schema, registry=Registry(retrieve=no_external_resource)).validate(arguments)
    except Exception as exc:
        # Validation messages can contain argument secrets. Describe the
        # location, never echo argument values or fetch remote schema refs.
        path = ".".join(str(part) for part in getattr(exc, "absolute_path", ()))
        suffix = " at " + path if path else ""
        raise MCPHostError("MCP arguments do not match the discovered tool schema" + suffix,
                           "invalid_tool_arguments", 400) from exc


def _function_name(server_id, name):
    prefix = "mcp_" + server_id[:8] + "_"
    digest = hashlib.sha256((server_id + ":" + name).encode()).hexdigest()[:12]
    slug = re.sub(r"[^A-Za-z0-9_]", "_", name).strip("_") or "tool"
    # Keep the whole readable name when it fits the 64-character function limit.
    return prefix + slug[:64 - len(prefix) - len(digest) - 1] + "_" + digest


class MCPHost:
    def __init__(self, data_dir):
        self.directory = Path(data_dir)
        self.config_path = self.directory / "mcp-servers.json"
        self.calls_path = self.directory / "mcp-calls"
        self._lock = threading.RLock()
        self._configs, self._states, self._records = {}, {}, {}
        self._saved_ids = set()
        self._live, self._runners, self._call_tasks = {}, {}, {}
        self._loop = None
        self._thread = None
        self._closed = False
        self.load_error = None
        self.dependency_error = dependency_error()
        self.available = self.dependency_error is None
        from .mcp_bundle import BundleManager
        self.bundles = BundleManager(self.directory)
        self._load()

    def _load(self):
        try:
            if self.config_path.exists():
                if self.config_path.stat().st_size > 2 * 1024 * 1024:
                    raise ValueError("MCP configuration is too large")
                body = json.loads(self.config_path.read_text(encoding="utf-8"))
                if not isinstance(body, dict):
                    raise ValueError("Invalid MCP configuration document")
                rows = body.get("servers", [])
                if not isinstance(rows, list) or len(rows) > SERVER_LIMIT:
                    raise ValueError("Invalid MCP server configuration")
                for row in rows:
                    config = self._validate_config(row, None)
                    for key in ("_bundle", "_secret_values", "_secret_fields"):
                        if key in row:
                            config[key] = copy.deepcopy(row[key])
                    self._configs[config["id"]] = config
                    self._states[config["id"]] = {"status": "disconnected", "tools": [], "error": None}
        except (OSError, ValueError, TypeError, KeyError):
            self._configs.clear()
            self._states.clear()
            self.load_error = "MCP configuration could not be read; restore or repair mcp-servers.json before saving connections."
        # Index filenames only. A long tool session can produce many large
        # screenshot receipts. Load a completed result only when requested.
        self._saved_ids.update(path.stem for path in self.calls_path.glob("*.json") if ID_RE.fullmatch(path.stem))

    def _call_record(self, call_id):
        """Resolve an active or durable call. The caller holds _lock."""
        if call_id in self._records:
            return self._records[call_id]
        path = self.calls_path / (call_id + ".json")
        try:
            size = path.stat().st_size
        except FileNotFoundError:
            if call_id not in self._saved_ids:
                return None
            size = None
        except OSError:
            size = None
        self._saved_ids.add(call_id)
        try:
            if size is None or size > RESULT_BYTES + ARGUMENT_BYTES + 65536:
                raise ValueError("Missing or oversized MCP receipt")
            record = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(record, dict) or record.get("id") != call_id or not isinstance(record.get("identity"), str):
                raise ValueError("Invalid MCP call document")
            if record.get("status") not in TERMINAL:
                # A nonterminal receipt without an in-process owner came from
                # an interrupted host. Retrieving it must never resubmit it.
                record.update(status="interrupted", updated=time.time(), execution_unknown=bool(record.get("dispatched")),
                              error_code="mcp_call_interrupted", result_source="host",
                              error="LazyRig restarted before this call had a saved result. Its remote effects may already exist; it was not replayed.",
                              result=_error_result("MCP call interrupted by restart. Inspect the remote application before deciding to run a new operation."))
                self._persist_call(record)
            return record
        except (OSError, ValueError, TypeError, RecursionError):
            return {"id": call_id, "identity": "unreadable", "status": "interrupted",
                    "error": "Saved MCP call is unreadable. This ID is reserved; inspect the remote application.",
                    "result": _error_result("Saved call is unreadable and will not be replayed."),
                    "execution_unknown": True, "durable": False}

    def _redact(self, value, config=None):
        configs = [config] if config is not None else list(self._configs.values())
        secrets = set()
        for row in configs:
            secrets.update(v for field in ("env", "headers") for v in row.get(field, {}).values() if v)
            secrets.update(v for v in row.get("_secret_values", []) if isinstance(v, str) and v)
            url = row.get("url", "")
            if urlsplit(url).query:
                secrets.add(url)
                secrets.add(urlsplit(url).query)
        if isinstance(value, str):
            if not secrets:
                return value
            # One pass avoids recursively replacing characters inside the
            # replacement marker when ordinary env values are short strings.
            pattern = r"\[redacted\]|" + "|".join(re.escape(secret) for secret in sorted(secrets, key=len, reverse=True))
            return re.sub(pattern, "[redacted]", value)
        if isinstance(value, dict):
            if value.get("type") == "image" and "data" in value:
                return {key: item if key == "data" else self._redact(item, config) for key, item in value.items()}
            return {key: self._redact(item, config) for key, item in value.items()}
        if isinstance(value, list):
            return [self._redact(item, config) for item in value]
        return value

    def _public_config(self, row):
        result = copy.deepcopy(row)
        for key in list(result):
            if key.startswith("_"):
                result.pop(key)
        if row.get("_bundle"):
            result["bundle"] = {key: value for key, value in row["_bundle"].items() if key in {"id", "name", "version", "type", "sha256"}}
        fields = row.get("_secret_fields", {})
        values = [v for v in row.get("_secret_values", []) if isinstance(v, str) and v]
        for field in ("command", "cwd"):
            value = result.get(field, "")
            if fields.get(field) or any(secret in value for secret in values):
                result[field] = "[configured]"
        result["args"] = ["[configured]" if index in fields.get("args", []) or any(secret in value for secret in values) else value
                          for index, value in enumerate(result.get("args", []))]
        result["env"] = {key: None for key in row.get("env", {})}
        result["headers"] = {key: None for key in row.get("headers", {})}
        parts = urlsplit(row.get("url", ""))
        result["url_redacted"] = bool(parts.query)
        if parts.query:
            result["url"] = urlunsplit((parts.scheme, parts.netloc, parts.path, "[configured]", ""))
        state = self._states.get(row["id"], {})
        result.update(status=state.get("status", "disconnected"), tool_count=len(state.get("tools", [])), error=state.get("error"))
        return result

    def snapshot(self):
        with self._lock:
            return {"available": self.available, "dependency_error": self.dependency_error,
                    "error": self.load_error, "servers": [self._public_config(row) for row in self._configs.values()],
                    "limits": {"servers": SERVER_LIMIT, "tools_per_server": TOOLS_PER_SERVER,
                               "arguments_bytes": ARGUMENT_BYTES, "result_bytes": RESULT_BYTES,
                               "image_bytes": IMAGE_BYTES, "active_calls": ACTIVE_CALL_LIMIT}}

    def has_active_calls(self):
        """Runtime maintenance must not restart during external side effects."""
        with self._lock:
            return any(row.get("status") not in TERMINAL for row in self._records.values())

    def _validate_config(self, body, previous):
        if not isinstance(body, dict):
            raise MCPHostError("Server configuration must be an object")
        result = copy.deepcopy(previous or {"id": uuid.uuid4().hex, "name": "MCP server", "transport": "stdio",
                                           "command": "", "args": [], "cwd": "", "env": {}, "url": "", "headers": {},
                                           "timeout": 60, "approval": "ask"})
        if "id" in body:
            result["id"] = _id(body["id"])
        for key in ("name", "transport", "command", "args", "cwd", "url", "timeout", "approval"):
            if key in body:
                result[key] = body[key]
        if previous and (previous.get("_secret_values") or previous.get("_secret_fields")):
            public = self._public_config(previous)
            secrets = list(previous.get("_secret_values", []))
            fields = copy.deepcopy(previous.get("_secret_fields", {"args": []}))
            for field in ("command", "cwd"):
                if field in body and public.get(field) == "[configured]":
                    if body[field] == "[configured]":
                        result[field] = previous[field]
                    elif isinstance(body[field], str) and body[field]:
                        fields[field] = True
                        secrets.append(body[field])
            if "args" in body and isinstance(body["args"], list):
                updated = []
                for index, value in enumerate(body["args"]):
                    old_masked = index < len(public.get("args", [])) and public["args"][index] == "[configured]"
                    if value == "[configured]":
                        if not old_masked:
                            raise MCPHostError("A saved secret argument must stay in its original position, or be replaced with its full new value")
                        value = previous["args"][index]
                    elif old_masked and isinstance(value, str) and value:
                        fields.setdefault("args", []).append(index)
                        secrets.append(value)
                    updated.append(value)
                result["args"] = updated
            result["_secret_fields"] = fields
            result["_secret_values"] = list(dict.fromkeys(secrets))
        result["name"] = _string(result["name"], "name", 120)
        if result["transport"] not in {"stdio", "streamable-http", "sse"}:
            raise MCPHostError("Transport must be stdio, streamable-http or sse")
        if result["approval"] not in {"ask", "auto"}:
            raise MCPHostError("Approval must be ask or auto")
        timeout = result["timeout"]
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or not 1 <= timeout <= 600:
            raise MCPHostError("MCP timeout must be 1–600 seconds")
        for field in ("env", "headers"):
            if field not in body:
                continue
            values = body[field]
            if not isinstance(values, dict) or len(values) > 64:
                raise MCPHostError(f"{field} must be an object with at most 64 entries")
            updated = {}
            for key, value in values.items():
                if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*" if field == "env" else r"[!#$%&'*+.^_`|~0-9A-Za-z-]+", key):
                    raise MCPHostError(f"Invalid {field} key")
                if field == "headers" and key.lower() in {"host", "content-length", "transfer-encoding", "connection"}:
                    raise MCPHostError("Transport-managed HTTP headers cannot be overridden")
                if value is None:
                    if previous is None or key not in previous.get(field, {}):
                        raise MCPHostError(f"No saved value exists for {field}.{key}")
                    value = previous[field][key]
                value = _string(value, field + " value", 16384, empty=True)
                if field == "headers" and any(ord(c) < 32 or ord(c) > 126 for c in value):
                    raise MCPHostError("Header values must be printable ASCII")
                updated[key] = value
            result[field] = updated
        result["command"] = _string(result["command"], "command", 4096, empty=True)
        result["cwd"] = _string(result["cwd"], "working directory", 4096, empty=True)
        if not isinstance(result["args"], list) or len(result["args"]) > 128:
            raise MCPHostError("Arguments must be an array with at most 128 entries")
        result["args"] = [_string(arg, "argument", 16384, empty=True) for arg in result["args"]]
        result["url"] = _string(result["url"], "URL", 8192, empty=True)
        if previous and result["url"] == self._public_config(previous)["url"]:
            result["url"] = previous["url"]
        if result["transport"] == "stdio":
            if not result["command"].strip():
                raise MCPHostError("A stdio server needs an executable command")
        else:
            parts = urlsplit(result["url"])
            try:
                port = parts.port
            except ValueError as exc:
                raise MCPHostError("Invalid MCP URL port") from exc
            if (parts.scheme not in {"http", "https"} or not parts.hostname or parts.username is not None or
                    parts.password is not None or parts.fragment or any(ord(c) < 33 for c in result["url"]) or
                    (port is not None and not 1 <= port <= 65535)):
                raise MCPHostError("Use an HTTP(S) endpoint without URL credentials or fragment; configure authentication in headers")
        return result

    def save_server(self, body):
        with self._lock:
            if self._closed:
                raise MCPHostError("MCP host is shutting down", "host_closed", 503)
            if self.load_error:
                raise MCPHostError(self.load_error, "configuration_unreadable", 503)
            previous = self._configs.get(body.get("id"))
            if body.get("id") and previous is None:
                raise MCPHostError("MCP server not found", "server_not_found", 404)
            if previous and self._states[previous["id"]]["status"] in {"connected", "connecting", "disconnecting"}:
                raise MCPHostError("Disconnect this server before editing its configuration", "server_connected", 409)
            if previous is None and len(self._configs) >= SERVER_LIMIT:
                raise MCPHostError("Maximum MCP server count reached", "server_limit", 409)
            config = self._validate_config(body, previous)
            saved = {**self._configs, config["id"]: config}
            payload = {"version": 1, "servers": list(saved.values())}
            if len(_json_bytes(payload)) > 2 * 1024 * 1024:
                raise MCPHostError("Combined MCP server configuration exceeds 2 MiB", "configuration_too_large", 413)
            _atomic(self.config_path, payload)
            self._configs = saved
            self._states[config["id"]] = {"status": "disconnected", "tools": [], "error": None}
            return self._public_config(config)

    def inspect_bundle(self, payload, filename="bundle.mcpb"):
        with self._lock:
            if self._closed:
                raise MCPHostError("MCP host is shutting down", "host_closed", 503)
            return self.bundles.inspect(payload, filename)

    def install_bundle(self, body):
        if not isinstance(body, dict):
            raise MCPHostError("Bundle installation settings must be an object")
        bundle_id = _id(body.get("bundle_id"))
        supplied = body.get("user_config", {})
        request = {"user_config": supplied, "name": body.get("name"), "approval": body.get("approval", "ask")}
        try:
            encoded = json.dumps(request, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
        except (ValueError, TypeError, UnicodeError):
            raise MCPHostError("Invalid bundle installation settings")
        if len(encoded) > ARGUMENT_BYTES:
            raise MCPHostError("Bundle settings exceed 1 MiB", "bundle_settings_limit", 413)
        identity = hashlib.sha256(encoded).hexdigest()
        with self._lock:
            for config in self._configs.values():
                if config.get("_bundle", {}).get("id") == bundle_id:
                    if config["_bundle"].get("install_identity") != identity:
                        raise MCPHostError("This bundle preview was already installed with different settings", "bundle_install_conflict", 409)
                    return {"server": self._public_config(config), "bundle": self._public_config(config)["bundle"], "warnings": []}
            if self._closed or self.load_error:
                raise MCPHostError(self.load_error or "MCP host is shutting down", "host_unavailable", 503)
            if len(self._configs) >= SERVER_LIMIT:
                raise MCPHostError("Maximum MCP server count reached", "server_limit", 409)
            prepared = self.bundles.prepare_install(bundle_id, supplied)
            committed = False
            preserve_files = False
            try:
                config_body = prepared["config"]
                if body.get("name") is not None:
                    config_body["name"] = body["name"]
                config_body["approval"] = body.get("approval", "ask")
                config = self._validate_config(config_body, None)
                config["_bundle"] = {**prepared["metadata"], "install_identity": identity}
                config["_secret_values"] = prepared["secret_values"]
                config["_secret_fields"] = prepared["secret_fields"]
                saved = {**self._configs, config["id"]: config}
                payload = {"version": 1, "servers": list(saved.values())}
                if len(_json_bytes(payload)) > 2 * 1024 * 1024:
                    raise MCPHostError("Combined MCP server configuration exceeds 2 MiB", "configuration_too_large", 413)
                persistence_warning = None
                try:
                    _atomic(self.config_path, payload)
                except OSError as exc:
                    # An atomic writer can fail after os.replace (chmod or
                    # directory fsync). Never delete files a committed record
                    # already references. Reconcile exact bytes when readable;
                    # otherwise retain the install for same-preview recovery.
                    try:
                        disk = json.loads(self.config_path.read_text(encoding="utf-8"))
                    except FileNotFoundError:
                        raise exc
                    except (OSError, ValueError):
                        preserve_files = True
                        raise MCPHostError("Could not confirm the bundle registration. Its files were retained; retry this same preview before creating another import.", "bundle_commit_unknown", 503) from exc
                    if disk != payload:
                        rows = disk.get("servers", []) if isinstance(disk, dict) else []
                        preserve_files = any(isinstance(row, dict) and row.get("_bundle", {}).get("id") == bundle_id for row in rows)
                        raise exc
                    preserve_files = True
                    persistence_warning = "The connection was written, but a filesystem durability check failed. Bundle files were retained; retrying this preview returns the same connection."
                self._configs = saved
                self._states[config["id"]] = {"status": "disconnected", "tools": [], "error": None}
                committed = True
                public = self._public_config(config)
                warnings = list(prepared["warnings"])
                if persistence_warning:
                    warnings.append(persistence_warning)
                try:
                    self.bundles.discard(bundle_id)
                except OSError:
                    warnings.append("Installed successfully, but the staged upload could not be removed.")
                return {"server": public, "bundle": public["bundle"], "warnings": warnings}
            finally:
                if not committed and not preserve_files:
                    self.bundles.remove_files(bundle_id, discard_stage=False)

    def discard_bundle(self, bundle_id):
        with self._lock:
            return self.bundles.discard(bundle_id)

    def _ensure_loop(self):
        with self._lock:
            if self._closed:
                raise MCPHostError("MCP host is shutting down", "host_closed", 503)
            if self._loop is not None:
                return self._loop
            loop = asyncio.new_event_loop()
            started = threading.Event()
            def run():
                asyncio.set_event_loop(loop)
                started.set()
                loop.run_forever()
                pending = asyncio.all_tasks(loop)
                for task in pending:
                    task.cancel()
                if pending:
                    loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                loop.close()
            self._loop = loop
            self._thread = threading.Thread(target=run, name="LazyRig-MCP", daemon=True)
            self._thread.start()
            started.wait(2)
            return loop

    def connect(self, server_id):
        server_id = _id(server_id)
        with self._lock:
            if not self.available:
                raise MCPHostError(self.dependency_error, "mcp_not_installed", 503)
            if server_id not in self._configs:
                raise MCPHostError("MCP server not found", "server_not_found", 404)
            state = self._states[server_id]
            if state["status"] in {"connecting", "connected"}:
                return self._public_config(self._configs[server_id])
            if state["status"] == "disconnecting":
                raise MCPHostError("Wait for the previous connection to close", "server_disconnecting", 409)
            loop = self._ensure_loop()
            state.update(status="connecting", tools=[], error=None)
            future = asyncio.run_coroutine_threadsafe(self._connection(server_id, copy.deepcopy(self._configs[server_id])), loop)
            self._runners[server_id] = future
            def ended(done):
                with self._lock:
                    if self._runners.get(server_id) is not done:
                        return
                    del self._runners[server_id]
                    state = self._states.get(server_id)
                    if state and state["status"] == "disconnecting" and server_id not in self._live:
                        state.update(status="disconnected", tools=[], error=None)
                    elif state and state["status"] == "connecting" and server_id not in self._live:
                        try:
                            failure = done.exception()
                            message = _exception_message(failure) if failure else "MCP connection ended before initialization"
                        except BaseException:
                            message = "MCP connection was cancelled before initialization"
                        state.update(status="error", tools=[], error=self._redact(message)[:2000])
            future.add_done_callback(ended)
            return self._public_config(self._configs[server_id])

    @asynccontextmanager
    async def _transport(self, config):
        from mcp.client.stdio import StdioServerParameters, stdio_client
        from mcp.client.streamable_http import streamable_http_client
        from mcp.client.sse import sse_client
        import httpx2
        async with AsyncExitStack() as stack:
            if config["transport"] == "stdio":
                # Do not expose raw server stderr (which may contain tokens) in
                # the public server log. The MCP handshake reports safe errors.
                errlog = stack.enter_context(open(os.devnull, "w"))
                params = StdioServerParameters(command=config["command"], args=config["args"],
                                               cwd=config["cwd"] or None, env=config["env"])
                streams = await stack.enter_async_context(stdio_client(params, errlog=errlog))
            elif config["transport"] == "streamable-http":
                http = await stack.enter_async_context(httpx2.AsyncClient(headers=config["headers"],
                      timeout=httpx2.Timeout(min(config["timeout"], 30), read=max(config["timeout"], 300)),
                      follow_redirects=False, trust_env=False))
                streams = await stack.enter_async_context(streamable_http_client(config["url"], http_client=http,
                                                                                 max_sse_event_size=RESULT_BYTES))
            else:
                def factory(**kwargs):
                    return httpx2.AsyncClient(**kwargs, follow_redirects=False, trust_env=False)
                streams = await stack.enter_async_context(sse_client(config["url"], headers=config["headers"],
                          timeout=min(config["timeout"], 30), sse_read_timeout=max(config["timeout"], 300),
                          httpx_client_factory=factory))
            yield streams

    async def _connection(self, server_id, config):
        from mcp import Client
        from mcp.types import Implementation
        stop = asyncio.Event()
        live = {"stop": stop, "client": None, "lock": asyncio.Lock(), "tasks": set(), "config": config}
        self._live[server_id] = live
        task = asyncio.current_task()
        watchdog = asyncio.get_running_loop().call_later(config["timeout"], task.cancel)
        requested = False
        try:
            async with Client(self._transport(config), read_timeout_seconds=config["timeout"],
                              client_info=Implementation(name="LazyRig", version=__version__), cache=None) as client:
                live["client"] = client
                tools, seen, cursor, encoded_size = [], set(), None, 0
                for _ in range(64):
                    page = await client.list_tools(cursor=cursor)
                    for tool in page.tools:
                        row = tool.model_dump(mode="json", by_alias=True, exclude_none=True)
                        encoded_size += len(_json_bytes(row))
                        if encoded_size > CATALOG_BYTES or len(tools) >= TOOLS_PER_SERVER:
                            raise MCPHostError("MCP server tool catalog exceeds the configured limit", "catalog_too_large")
                        if not isinstance(row.get("name"), str) or not row["name"] or len(row["name"]) > 256:
                            raise MCPHostError("MCP server supplied an invalid tool name", "invalid_tool")
                        if any(t["name"] == row["name"] for t in tools):
                            raise MCPHostError("MCP server supplied duplicate tool names", "invalid_tool")
                        schema = row.get("inputSchema", {"type": "object", "properties": {}})
                        if not isinstance(schema, dict) or schema.get("type", "object") != "object":
                            raise MCPHostError("MCP tool input schema must be an object", "invalid_schema")
                        tools.append(row)
                    cursor = page.next_cursor
                    if cursor is None:
                        break
                    if cursor in seen:
                        raise MCPHostError("MCP tool pagination repeated a cursor", "invalid_pagination")
                    seen.add(cursor)
                else:
                    raise MCPHostError("MCP tool pagination exceeded 64 pages", "invalid_pagination")
                watchdog.cancel()
                with self._lock:
                    if self._states[server_id]["status"] == "disconnecting" or self._closed:
                        stop.set()
                    else:
                        self._states[server_id].update(status="connected", tools=tools, error=None)
                await stop.wait()
                requested = True
                for call_task in list(live["tasks"]):
                    call_task.cancel()
                if live["tasks"]:
                    await asyncio.gather(*list(live["tasks"]), return_exceptions=True)
        except asyncio.CancelledError:
            with self._lock:
                requested = self._closed or self._states.get(server_id, {}).get("status") == "disconnecting"
                if not requested:
                    self._states[server_id]["error"] = "MCP connection timed out or closed unexpectedly. Check the command, endpoint and server."
        except BaseException as exc:
            with self._lock:
                requested = self._closed or self._states.get(server_id, {}).get("status") == "disconnecting"
                if not requested:
                    self._states[server_id]["error"] = self._redact(_exception_message(exc), config)[:2000]
        finally:
            watchdog.cancel()
            for call_task in list(live["tasks"]):
                call_task.cancel()
            if live["tasks"]:
                await asyncio.gather(*list(live["tasks"]), return_exceptions=True)
            self._live.pop(server_id, None)
            with self._lock:
                state = self._states.get(server_id)
                if state is not None:
                    state.update(status="disconnected" if requested else "error", tools=[])
                    if not requested and not state.get("error"):
                        state["error"] = "MCP connection closed. Reconnect explicitly to use its tools."

    def disconnect(self, server_id):
        server_id = _id(server_id)
        with self._lock:
            if server_id not in self._configs:
                raise MCPHostError("MCP server not found", "server_not_found", 404)
            state = self._states[server_id]
            old_status = state["status"]
            if old_status in {"disconnected", "error"}:
                state.update(status="disconnected", error=None, tools=[])
                return self._public_config(self._configs[server_id])
            state.update(status="disconnecting", tools=[])
            if self._loop:
                def stop():
                    if server_id in self._live:
                        self._live[server_id]["stop"].set()
                    if old_status == "connecting" and server_id in self._runners:
                        self._runners[server_id].cancel()
                self._loop.call_soon_threadsafe(stop)
            return self._public_config(self._configs[server_id])

    def remove(self, server_id):
        server_id = _id(server_id)
        with self._lock:
            if server_id not in self._configs:
                raise MCPHostError("MCP server not found", "server_not_found", 404)
            if self._states[server_id]["status"] not in {"disconnected", "error"}:
                raise MCPHostError("Disconnect before removing this server", "server_connected", 409)
            bundle = self._configs[server_id].get("_bundle")
            saved = {key: row for key, row in self._configs.items() if key != server_id}
            _atomic(self.config_path, {"version": 1, "servers": list(saved.values())})
            self._configs = saved
            self._states.pop(server_id, None)
            result = {"ok": True, "id": server_id}
            if bundle:
                try:
                    self.bundles.remove_files(bundle["id"])
                except (OSError, MCPHostError):
                    result["warning"] = "Connection removed, but its installed bundle files could not be deleted."
            return result

    @staticmethod
    def _retired_preset(config):
        # A private preview saved an in-package launcher as an ordinary stdio
        # connection. Recognize just that argv, without probing or executing it.
        args = config.get("args", [])
        return (config["transport"] == "stdio" and len(args) >= 8
                and args[:3] == ["-I", "-B", "-u"] and args[4] == "--project"
                and args[3].replace("\\", "/").endswith("/lazyrig/project_3d.py"))

    def tools(self, server_ids=None):
        with self._lock:
            selected = set(self._configs) if server_ids is None else {_id(v) for v in server_ids}
            tools, bindings = [], {}
            for server_id, config in self._configs.items():
                state = self._states[server_id]
                if server_id not in selected or state["status"] != "connected":
                    continue
                for row in state["tools"]:
                    name = _function_name(server_id, row["name"])
                    tools.append({"type": "function", "function": {"name": name,
                                  "description": (config["name"] + ": " + row.get("description", row["name"]))[:12000],
                                  "parameters": copy.deepcopy(row.get("inputSchema", {"type": "object", "properties": {}}))}})
                    bindings[name] = {"server_id": server_id, "tool_name": row["name"], "server_name": config["name"],
                                      "approval": config["approval"]}
            catalog = {"tools": tools, "bindings": bindings}
            if server_ids is not None and not self.load_error:
                # Only an absent ID or a retired, inactive preset is stale.
                # An ordinary disconnected server still requires user action.
                stale = selected.difference(self._configs)
                stale.update(key for key in selected.intersection(self._configs)
                             if self._states[key]["status"] in {"disconnected", "error"}
                             and self._retired_preset(self._configs[key]))
                if stale:
                    catalog["stale_servers"] = sorted(stale)
            return catalog

    def _public_call(self, row):
        result = {key: copy.deepcopy(value) for key, value in row.items() if key not in {"identity", "arguments"}}
        # Env values can be short ordinary values ("1", "auto", "png"). Never
        # rewrite identities, lifecycle states, MIME types or routing metadata.
        for key in ("error", "storage_warning"):
            if key in result:
                result[key] = self._redact(result[key])
        if result.get("result"):
            result["result"] = self._redact_result(result["result"])
        return result

    def _redact_result(self, value, config=None):
        result = copy.deepcopy(value)
        for block in result.get("content", []):
            if block.get("type") == "text":
                block["text"] = self._redact(block.get("text", ""), config)
        if "structuredContent" in result:
            result["structuredContent"] = self._redact(result["structuredContent"], config)
        return result

    def _persist_call(self, row):
        _atomic(self.calls_path / (row["id"] + ".json"), row)

    def submit_call(self, body):
        if not isinstance(body, dict):
            raise MCPHostError("Tool call must be an object")
        call_id, server_id = _id(body.get("id")), _id(body.get("server_id"))
        tool_name = _string(body.get("tool_name"), "tool name", 256)
        arguments = body.get("arguments", {})
        if not isinstance(arguments, dict):
            raise MCPHostError("Tool arguments must be an object")
        raw = _json_bytes(arguments)
        if len(raw) > ARGUMENT_BYTES:
            raise MCPHostError("MCP tool arguments exceed 1 MiB", "arguments_too_large", 413)
        identity = hashlib.sha256(_json_bytes({"server_id": server_id, "tool_name": tool_name,
                    "arguments": json.loads(json.dumps(arguments, sort_keys=True, allow_nan=False))})).hexdigest()
        with self._lock:
            previous = self._call_record(call_id)
            if previous:
                if previous["identity"] != identity:
                    raise MCPHostError("This call ID belongs to different arguments or a different tool", "call_conflict", 409)
                return self._public_call(previous)
            if self._closed:
                raise MCPHostError("MCP host is shutting down", "host_closed", 503)
            config = self._configs.get(server_id)
            state = self._states.get(server_id, {})
            if config is None:
                raise MCPHostError("MCP server not found", "server_not_found", 404)
            if state.get("status") != "connected":
                raise MCPHostError("Connect this MCP server before calling its tools", "server_disconnected", 409)
            tool = next((row for row in state["tools"] if row["name"] == tool_name), None)
            if tool is None:
                raise MCPHostError("Tool is absent from this connection's discovered catalog", "tool_not_found", 404)
            _validate_arguments(arguments, tool.get("inputSchema", {"type": "object"}))
            if config["approval"] == "ask" and body.get("approved") is not True:
                raise MCPHostError("This MCP server requires explicit approval for this tool call", "approval_required", 403)
            if sum(row.get("status") not in TERMINAL for row in self._records.values()) >= ACTIVE_CALL_LIMIT:
                raise MCPHostError("MCP call queue is full", "call_queue_full", 429)
            now = time.time()
            row = {"id": call_id, "identity": identity, "server_id": server_id, "server_name": config["name"],
                   "tool_name": tool_name, "arguments": copy.deepcopy(arguments), "status": "queued", "created": now,
                   "updated": now, "result": None, "error": None, "dispatched": False, "execution_unknown": False,
                   "started": None, "elapsed_seconds": None, "timeout_seconds": config["timeout"],
                   "error_code": None, "result_source": None, "timeout_source": None,
                   "cancel_requested": False, "durable": True, "status_url": "/api/mcp/calls/" + call_id}
            self._persist_call(row)  # Commit identity before scheduling any RPC.
            self._records[call_id] = row
            self._loop.call_soon_threadsafe(self._schedule_call, call_id)
            return self._public_call(row)

    def _schedule_call(self, call_id):
        row = self._records[call_id]
        server_id = row["server_id"]
        live = self._live.get(server_id)
        task = asyncio.create_task(self._run_call(call_id, live))
        self._call_tasks[call_id] = task
        if live:
            live["tasks"].add(task)
        def finished(_):
            self._call_tasks.pop(call_id, None)
            if live:
                live["tasks"].discard(task)
            if task.cancelled() and row["status"] not in TERMINAL:
                self._finish(call_id, status="cancelled" if row.get("cancel_requested") else "interrupted",
                             error_code="mcp_call_cancelled" if row.get("cancel_requested") else "mcp_call_interrupted",
                             result_source="host", elapsed_seconds=0,
                             error="MCP call stopped before dispatch", result=_error_result("MCP call stopped before dispatch."))
        task.add_done_callback(finished)

    def _finish(self, call_id, **updates):
        with self._lock:
            row = self._records[call_id]
            row.update(updates, updated=time.time())
            try:
                self._persist_call(row)
            except OSError:
                row["durable"] = False
                row["storage_warning"] = "Final MCP call result could not be saved to disk. Do not repeat the operation; retain this response and inspect the remote application."
            else:
                self._saved_ids.add(call_id)
                del self._records[call_id]

    def _result(self, value, config):
        raw = value.model_dump(mode="json", by_alias=True, exclude_none=True)
        if len(_json_bytes(raw)) > RESULT_BYTES:
            raise MCPHostError("MCP result exceeds 16 MiB; the operation may already have completed. Do not retry it automatically", "result_too_large")
        blocks = []
        content = raw.get("content", [])
        # If both forms are present, keep the server's native block and don't add
        # a duplicate copy. Ordinary text and ordinary native images stay intact.
        seen_images = {(block.get("mimeType"), block.get("data")) for block in content
                       if block.get("type") == "image"}
        def add_unwrapped(image):
            if image is not None:
                key = image["mimeType"], image["data"]
                if key not in seen_images:
                    seen_images.add(key)
                    blocks.append(image)
        for block in content:
            kind = block.get("type")
            if kind == "text":
                text = block.get("text", "")
                image = None
                if text.lstrip().startswith("{") and all(key in text for key in ('"returnValue"', '"image"', '"mimeType"', '"data"')):
                    try:
                        payload = json.loads(text)
                        normalized, image = _unwrap_toolset_image(payload)
                        if normalized is not payload:
                            text = json.dumps(normalized, ensure_ascii=False, separators=(",", ":"))
                    except (ValueError, RecursionError):
                        pass  # Not an image envelope; preserve the original result.
                blocks.append({"type": "text", "text": text})
                add_unwrapped(image)
            elif kind == "image":
                data, mime = block.get("data", ""), block.get("mimeType", "")
                if mime not in IMAGE_TYPES:
                    blocks.append({"type": "text", "text": "[MCP returned an unsupported image type]"})
                    continue
                try:
                    decoded = base64.b64decode(data, validate=True)
                except (ValueError, binascii.Error) as exc:
                    raise MCPHostError("MCP server returned invalid image data", "invalid_result") from exc
                if not decoded:
                    raise MCPHostError("MCP server returned empty image data", "invalid_result")
                if len(decoded) > IMAGE_BYTES:
                    raise MCPHostError("MCP image exceeds 10 MiB; the operation was not repeated", "result_too_large")
                blocks.append({"type": "image", "mimeType": mime, "data": data})
            elif kind == "resource" and isinstance(block.get("resource", {}).get("text"), str):
                resource = block["resource"]
                blocks.append({"type": "text", "text": resource["text"]})
            else:
                # Links are metadata only. The host never follows arbitrary
                # resource URIs or invokes resources/read on behalf of a model.
                blocks.append({"type": "text", "text": "[MCP content: " + json.dumps({k: v for k, v in block.items() if k not in {"data", "blob", "resource"}}, ensure_ascii=False)[:4000] + "]"})
        result = {"content": blocks, "isError": bool(raw.get("isError", False))}
        if "structuredContent" in raw:
            result["structuredContent"], image = _unwrap_toolset_image(raw["structuredContent"])
            add_unwrapped(image)
        result = self._redact_result(result, config)
        if len(_json_bytes(result)) > RESULT_BYTES:
            raise MCPHostError("Redacted MCP result exceeds 16 MiB; the operation was not repeated", "result_too_large")
        return result

    async def _run_call(self, call_id, live):
        row = self._records[call_id]
        started = None
        deadline = None

        def finish(**updates):
            # Queue time is not tool execution time. Monotonic timing avoids
            # changing the reported duration when the system clock changes.
            self._finish(call_id, elapsed_seconds=round(time.monotonic() - started, 3) if started is not None else 0,
                         **updates)

        if live is None:
            finish(status="interrupted", error_code="mcp_call_interrupted", result_source="host",
                   error="MCP connection closed before dispatch", result=_error_result("Connection closed before tool dispatch; no automatic retry."))
            return
        from mcp.shared.exceptions import MCPError
        from mcp.types import REQUEST_TIMEOUT
        try:
            async with live["lock"]:
                with self._lock:
                    if row["cancel_requested"] or live["stop"].is_set():
                        finish(status="cancelled", error_code="mcp_call_cancelled", result_source="host",
                               result=_error_result("MCP call cancelled before dispatch."))
                        return
                    row.update(status="running", updated=time.time())
                    self._persist_call(row)  # Failure here prevents dispatch.
                    started = time.monotonic()
                    row.update(dispatched=True, started=time.time())
                    self._persist_call(row)
                async with asyncio.timeout(live["config"]["timeout"]) as deadline:
                    # Use the session primitive: no automatic tool re-dispatch,
                    # sampling/elicitation loops, or application-level retries.
                    value = await live["client"].session.call_tool(row["tool_name"], row["arguments"],
                                                   read_timeout_seconds=live["config"]["timeout"])
                result = self._result(value, live["config"])
                # A returned isError is an authoritative server result, unlike
                # an abandoned request whose eventual remote effects are unknown.
                finish(status="completed", result=result, error=None, execution_unknown=False,
                       error_code="mcp_tool_error" if result["isError"] else None, result_source="server")
        except asyncio.CancelledError:
            message = ("MCP call cancelled or disconnected. Remote effects may already exist; cancellation does not undo them. Do not automatically retry."
                       if row.get("dispatched") else "MCP call stopped before dispatch; no tool operation was started.")
            finish(status="cancelled" if row.get("cancel_requested") else "interrupted", error=message,
                   error_code="mcp_call_cancelled" if row.get("cancel_requested") else "mcp_call_interrupted",
                   result_source="host", result=_error_result(message), execution_unknown=bool(row.get("dispatched")))
        except BaseException as exc:
            if deadline is not None and deadline.expired():
                timeout_source = "host_deadline"
                message = f"MCP tool did not return a result within {live['config']['timeout']:g} seconds."
            elif isinstance(exc, MCPError) and exc.code == REQUEST_TIMEOUT:
                # The SDK uses the same code as an upstream JSON-RPC timeout;
                # do not claim that LazyRig's own deadline necessarily expired.
                timeout_source = "mcp_request"
                message = "MCP request reported a timeout before returning a tool result."
            elif isinstance(exc, TimeoutError):
                timeout_source = "transport"
                message = "MCP transport timed out before returning a tool result."
            else:
                timeout_source = None
                message = self._redact(_exception_message(exc), live["config"])[:4000]
            if timeout_source:
                message += " Remote effects may already exist; inspect the application before starting another operation."
                error_code = "mcp_tool_timeout"
            else:
                error_code = exc.code if isinstance(exc, MCPHostError) else ("mcp_protocol_error" if isinstance(exc, MCPError) else "mcp_call_failed")
            finish(status="failed", error=message, error_code=error_code, result_source="host", timeout_source=timeout_source,
                   result=_error_result(message), execution_unknown=bool(row.get("dispatched")))

    def call(self, call_id):
        call_id = _id(call_id)
        with self._lock:
            row = self._call_record(call_id)
            if row is None:
                raise MCPHostError("MCP call not found", "call_not_found", 404)
            return self._public_call(row)

    def cancel_call(self, call_id):
        call_id = _id(call_id)
        with self._lock:
            row = self._call_record(call_id)
            if row is None:
                raise MCPHostError("MCP call not found", "call_not_found", 404)
            if row["status"] in TERMINAL:
                return self._public_call(row)
            row["cancel_requested"] = True
            row["updated"] = time.time()
            self._persist_call(row)
            def cancel():
                task = self._call_tasks.get(call_id)
                if task:
                    task.cancel()
            self._loop.call_soon_threadsafe(cancel)
            return self._public_call(row)

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            loop, thread = self._loop, self._thread
            runners = self._runners.copy()
        if loop is None:
            return
        for server_id in runners:
            try:
                self.disconnect(server_id)
            except MCPHostError:
                pass
        finish = time.monotonic() + 10
        for future in runners.values():
            try:
                future.result(timeout=max(.01, finish - time.monotonic()))
            except BaseException:
                future.cancel()
        # A concurrent Future becomes cancelled before the coroutine has
        # unwound its async transport context. Give that owner task its cleanup
        # window before stopping the loop (important for Windows child reaping).
        while self._live and time.monotonic() < finish:
            time.sleep(.02)
        loop.call_soon_threadsafe(loop.stop)
        thread.join(10)
