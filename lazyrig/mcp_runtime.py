"""Check bundled dashboard dependencies and upgrade older launcher environments."""
from importlib import metadata
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def dependency_error():
    """Return an actionable error for a missing or unusable client SDK."""
    repair = "Start LazyRig with its normal launcher to repair Chat tools."
    try:
        version = metadata.version("mcp")
    except metadata.PackageNotFoundError:
        return f"The MCP client is missing. {repair}"
    if version.partition(".")[0] != "2":
        return f"The installed MCP client is incompatible. {repair}"
    # Import the exact SDK interfaces the transports use; a discoverable module can still be broken.
    try:
        from mcp import Client  # noqa: F401
        from mcp.client.stdio import StdioServerParameters, stdio_client  # noqa: F401
        from mcp.client.streamable_http import streamable_http_client  # noqa: F401
        from mcp.client.sse import sse_client  # noqa: F401
        from mcp.shared.exceptions import MCPError  # noqa: F401
        from mcp.types import Implementation, REQUEST_TIMEOUT  # noqa: F401
    except (ImportError, OSError):
        return f"The MCP client installation is incomplete. {repair}"
    return None


def launcher_error():
    error = dependency_error()
    if error:
        return error
    try:
        import psutil  # noqa: F401
    except (ImportError, OSError):
        return "Converter activity monitoring is unavailable. Start LazyRig with its normal launcher to repair it."
    from .attachments import decoders
    if not all(decoders().values()):
        return "Local PDF or MP4 support is missing. Start LazyRig normally to install the dashboard dependencies."
    return None


def ensure_client(check_only=False):
    error = launcher_error()
    if error is None:
        return 0
    if check_only:
        print(error, file=sys.stderr)
        return 1

    from .runtime_update import environment_lock, managed_environment
    if not managed_environment(ROOT):
        print(error, file=sys.stderr)
        return 1

    requirements = str(ROOT / "requirements-dashboard.txt")
    uv = ROOT / ".runtime" / "uv-0.12.19" / "uv.exe"
    if os.name == "nt" and uv.is_file():
        command = [str(uv), "pip", "install", "--python", sys.executable, "--only-binary", ":all:",
                   "--default-index", "https://pypi.org/simple", "--no-config", "-r", requirements]
    else:
        command = [sys.executable, "-m", "pip", "--disable-pip-version-check", "--no-input",
                   "install", "--only-binary=:all:", "--retries", "1", "-r", requirements]
    try:
        with environment_lock(exclusive=True):
            if launcher_error() is None:
                return 0
            print("Installing dashboard dependencies for chat tools, local attachments and converter monitoring...", flush=True)
            subprocess.run(command, check=True)
            # A repair can replace modules already imported by the check above.
            subprocess.run([sys.executable, "-m", "lazyrig.mcp_runtime", "--check"], check=True, cwd=ROOT)
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"Dashboard dependency installation could not finish. {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(ensure_client(check_only="--check" in sys.argv[1:]))
