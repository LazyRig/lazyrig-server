"""Entry point executed only in the conversion environment."""
import argparse
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--precision", choices=["fp16", "int8", "int4"], required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--ratio", type=float)
    parser.add_argument("--completion-file")
    parser.add_argument("--windows-job")
    args = parser.parse_args()
    if args.ratio is not None and (args.precision != "int4" or not 0 < args.ratio <= 1):
        parser.error("--ratio requires INT4 weights and a value greater than 0 and up to 1")
    if args.windows_job:
        from .windows_job import join_worker_job
        try:
            join_worker_job(args.windows_job)
        except OSError:
            print("Using process-tree cancellation for this Windows exporter.", flush=True)
    # Use the supported Optimum CLI, with local weights and no remote-code flag.
    sys.argv = ["optimum-cli", "export", "openvino", "--model", args.source,
                "--task", args.task, "--weight-format", args.precision]
    if args.task == "text-to-image":
        sys.argv += ["--library", "diffusers"]
    if args.ratio is not None:
        sys.argv += ["--ratio", str(args.ratio)]
    if args.profile == "qwen-image-21" and args.precision == "int4":
        sys.argv += ["--group-size-fallback", "ignore"]
    sys.argv.append(args.output)
    from optimum.commands.optimum_cli import main as optimum_main
    try:
        result = optimum_main()
    except SystemExit as exc:
        result = exc.code
    if result not in (0, None):
        raise SystemExit(result)
    if args.completion_file:
        Path(args.completion_file).touch(exist_ok=False)
    print("OpenVINO export finished writing files.", flush=True)


if __name__ == "__main__":
    main()
