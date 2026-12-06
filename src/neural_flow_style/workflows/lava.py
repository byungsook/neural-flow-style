"""Source chocolate palette stylization with a known-camera mesh-free display."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

from neural_flow_style.paths import RESOURCE_ROOT, ROOT, worker_environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--style-file", type=Path, default=RESOURCE_ROOT / "styles/lava-v1.png")
    parser.add_argument("--renderer", choices=("torch", "mitsuba"), default="torch")
    parser.add_argument("--refine-steps", type=int, default=0)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--frame", type=int, default=79)
    selection.add_argument(
        "--sequence", action="store_true", help="Optimize and render every source frame, carrying color by stable ID"
    )
    parser.add_argument("--frame-start", type=int, default=0)
    parser.add_argument("--frame-stop", type=int)
    parser.add_argument("--temporal-weight", type=float, default=0.25)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--film-side", type=int, default=256)
    parser.add_argument("--spp", type=int, default=64)
    parser.add_argument("--calibration-spp", type=int, default=1024)
    parser.add_argument("--final-side", type=int, default=512)
    parser.add_argument("--final-spp", type=int, default=2048)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--mitsuba-python", type=Path, default=ROOT / "work/runtimes/mitsuba/bin/python")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget-seconds", type=float, default=7200)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    output = args.output.resolve()
    if (
        not output.is_relative_to(ROOT / "outputs")
        or output == ROOT / "outputs"
        or args.frame < 0
        or args.frame_start < 0
        or args.frame_stop is not None
        and args.frame_stop <= args.frame_start
        or not math.isfinite(args.temporal_weight)
        or args.temporal_weight < 0
        or not 1 <= args.steps <= 10000
        or not 0 <= args.refine_steps <= 10000
        or not math.isfinite(args.lr)
        or not 0 < args.lr <= 1
        or not math.isfinite(args.budget_seconds)
        or args.budget_seconds <= 0
        or any(not 16 <= n <= 2048 for n in (args.film_side, args.final_side))
        or any(not 1 <= n <= 65536 for n in (args.spp, args.calibration_spp, args.final_spp))
    ):
        parser.error("Fresh ignored output, valid frame/steps/rate/film/samples/runtime required")
    if args.renderer == "mitsuba" and args.refine_steps:
        parser.error("Refinement follows the Torch stage")
    if not args.sequence and (args.frame_start or args.frame_stop is not None):
        parser.error("Frame ranges apply to --sequence")
    if not args.worker:
        from neural_flow_style.diagnostics.examples import admit_owner
        from neural_flow_style.runtime.linux import GIB, run_job

        if not args.mitsuba_python.is_file():
            parser.error("Prepare the optional Mitsuba runtime for camera calibration and final rendering")
        output.mkdir(parents=True, exist_ok=False)
        environment = worker_environment()
        worker = [
            "/usr/bin/env",
            "PYTHONPATH=" + environment["PYTHONPATH"],
            "NFS_WORKSPACE=" + str(ROOT),
            str(args.mitsuba_python.absolute()),
            "-m",
            "neural_flow_style.workflows.lava",
            *sys.argv[1:],
            "--worker",
        ]
        owner = run_job(worker, output / "run.log", args.budget_seconds, None, 8 * GIB, ROOT, cpu_cores=8)
        (output / "owner.json").write_text(json.dumps(owner, indent=2) + "\n")
        admit_owner(owner, True)
        return
    import torch

    torch.set_num_threads(8)
    try:
        if args.sequence:
            from neural_flow_style.optimization.lava_sequence import execute
        else:
            from neural_flow_style.optimization.lava import execute

        report = execute(args, output)
    except Exception as error:
        import traceback

        (output / "traceback.txt").write_text(traceback.format_exc())
        report = dict(complete=False, passed=False, error=repr(error))
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: report[k] for k in ("complete", "passed", "error") if k in report}), flush=True)
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
