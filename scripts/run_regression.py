"""Run project suites in isolated interpreters, preserving logs and exit codes."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

PROJECTS = (
    "transformer", "PowerPredict_project", "english2franch",
    "Single-Cell Microbial Infection Status Prediction Project",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--extra-site", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, MPLBACKEND="Agg", OMP_NUM_THREADS="2",
               MKL_NUM_THREADS="2", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    # Appending an optional dependency directory preserves the existing NumPy /
    # Torch installation instead of shadowing it with pip --target dependencies.
    bootstrap = "import site,sys; "
    if args.extra_site:
        bootstrap += f"site.addsitedir({str(args.extra_site.resolve())!r}); "
    bootstrap += "import pytest; sys.exit(pytest.main(sys.argv[1:]))"
    reports = []
    for index, project in enumerate(PROJECTS):
        start = time.perf_counter()
        result = subprocess.run(
            [sys.executable, "-c", bootstrap, "tests", "-q",
             "--basetemp", str(output / f"tmp-{index}"),
             "-o", f"cache_dir={output / f'cache-{index}'}"],
            cwd=root / project, env=env, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=300,
        )
        log = result.stdout + result.stderr
        (output / f"suite-{index}.txt").write_text(log, encoding="utf-8")
        summary = {"project": project, "exit_code": result.returncode,
                   "seconds": round(time.perf_counter() - start, 3),
                   "summary": next((line for line in reversed(log.splitlines())
                                    if "passed" in line or "error" in line), "See log")}
        reports.append(summary)
        print(json.dumps(summary, ensure_ascii=False), flush=True)
    (output / "summary.json").write_text(
        json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")
    return int(any(report["exit_code"] for report in reports))


if __name__ == "__main__":
    raise SystemExit(main())
