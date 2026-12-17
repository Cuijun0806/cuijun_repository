"""Prepare unpublished source-only project layouts; never rewrite Git history."""
from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
EXTENSIONS = {".py", ".jl", ".md", ".toml", ".json", ".yml", ".yaml", ".txt"}
PRIVATE = [re.compile(r"(?<![\w.])20\d{10}(?![\w.])"), re.compile(r"(?:sk-|ghp_)[A-Za-z0-9._-]{16,}"),
           re.compile(r"[A-Za-z]:[\\/]+(?:Users|VS\.py)[^\s]*", re.I)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError("Use a fresh output directory; existing contents are never overwritten")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    paths = subprocess.check_output(["git", "ls-tree", "-rz", "--name-only", revision], cwd=ROOT).decode().split("\0")
    mapping = json.loads((ROOT / "configs/project-split.json").read_text(encoding="utf-8"))
    report = {"source_revision": revision, "published": False, "history_rewritten": False, "projects": {}}
    for name, sources in mapping.items():
        destination = output / name
        destination.mkdir(parents=True)
        written, excluded = [], []
        for path in filter(None, paths):
            parts = PurePosixPath(path).parts
            if parts[0] not in sources:
                continue
            rel = PurePosixPath(*parts[1:]) if len(sources) == 1 else PurePosixPath(path)
            suffix = PurePosixPath(path).suffix.lower()
            generated_result = "results" in parts and suffix in {".csv", ".png"}
            if len(parts) < 2 or (suffix not in EXTENSIONS and not generated_result):
                continue
            if any(p in {"data", "model", "__pycache__", ".vscode", ".idea", "log", "logs"} for p in parts):
                continue
            blob = subprocess.check_output(["git", "show", f"{revision}:{path}"], cwd=ROOT)
            if generated_result and suffix == ".png":
                target = destination.joinpath(*rel.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(blob); written.append(str(rel)); continue
            try:
                text = blob.decode("utf-8")
            except UnicodeDecodeError:
                excluded.append({"path": path, "reason": "non-UTF-8 source needs manual review"}); continue
            if any(pattern.search(text) for pattern in PRIVATE):
                excluded.append({"path": path, "reason": "potential identifier/token/local path; inspect privately"}); continue
            if len(sources) == 1 and suffix == ".md":
                text = text.replace(sources[0] + "/", "")
                blob = text.encode("utf-8")
            target = destination.joinpath(*rel.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(blob); written.append(str(rel))
        if name == "AI-Learning-Notes":
            (destination / "README.md").write_bytes((ROOT / "docs/AI_LEARNING_NOTES_README.md").read_bytes())
        (destination / "SOURCE_HISTORY.md").write_text(
            f"# Unpublished staging layout\n\nSource: Cuijun0806/cuijun_repository at `{revision}`.\n"
            f"Source directories: {', '.join(sources)}.\n\n"
            "This is a reviewed source export, not a new public repository or a history rewrite.\n"
            "Original history remains in the upstream repository. Choose a history-preserving\n"
            "migration strategy only after privacy review and explicit approval.\n"
            "Raw data, model weights, binary reports and personal-path files are excluded.\n"
            "Obtain appropriately licensed data before running full experiments.\n", encoding="utf-8")
        report["projects"][name] = {"source_files": len(written), "excluded_for_review": excluded}
    (output / "staging-manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__": main()
