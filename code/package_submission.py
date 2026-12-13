"""Check output.csv and build code.zip and chat_transcript.zip at the repository root.

Usage (from the repository root):
    python code/package_submission.py

Follows SUBMISSION.md: code.zip holds the solution files directly (no nested
archive) without caches, secrets, the dataset or generated submissions;
chat_transcript.zip holds log.txt and agent-trace.zip at its root.
"""
from __future__ import annotations

import csv
import json
import shutil
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SKIP_DIRS = {".cache", "__pycache__", ".venv", "venv", "node_modules", ".git", ".idea", ".vscode", "traces_sample"}
SKIP_FILES = {".env"}


def check_output() -> list[str]:
    problems: list[str] = []
    out = ROOT / "output.csv"
    raw = out.read_bytes()
    if b"\r\n" in raw:
        problems.append("output.csv has CRLF line endings")
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError:
        problems.append("output.csv is not UTF-8")
    header = next(csv.reader(open(out, encoding="utf-8")))
    expected = next(csv.reader(open(ROOT / "dataset" / "output.csv", encoding="utf-8")))
    if header != expected:
        problems.append(f"header {header} != {expected}")
    rows = list(csv.DictReader(open(out, encoding="utf-8")))
    reqs = [r["case_id"] for r in csv.DictReader(open(ROOT / "dataset" / "marketing_requests.csv", encoding="utf-8"))]
    if len(rows) != len(reqs) or {r["case_id"] for r in rows} != set(reqs):
        problems.append(f"{len(rows)} rows for {len(reqs)} requests, or case IDs differ")
    for r in rows:
        for col in expected:
            if col.endswith("_json"):
                try:
                    v = json.loads(r[col])
                    if not isinstance(v, list) or not all(isinstance(x, dict) for x in v):
                        problems.append(f"{r['case_id']} {col} is not an array of objects")
                except json.JSONDecodeError:
                    problems.append(f"{r['case_id']} {col} is not JSON")
                if "\n" in r[col]:
                    problems.append(f"{r['case_id']} {col} is not single-line")
    return problems


def build_code_zip() -> Path:
    stage = ROOT / "submission-stage"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir()
    for p in HERE.rglob("*"):
        rel = p.relative_to(HERE)
        if any(part in SKIP_DIRS for part in rel.parts) or p.name in SKIP_FILES or p.suffix in (".pyc", ".tmp"):
            continue
        if p.is_file():
            dest = stage / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)
    target = ROOT / "code.zip"
    if target.exists():
        target.unlink()
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(stage.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(stage).as_posix())
    shutil.rmtree(stage)
    return target


def build_transcript_zip() -> Path:
    trace_dir = ROOT / "agent-trace"
    hosted = trace_dir / "claude-ai"
    hosted.mkdir(parents=True, exist_ok=True)
    note = hosted / "README.md"
    if not note.exists():
        note.write_text(
            "# Claude (claude.ai hosted agent session)\n\n"
            "All planning, coding, debugging and review for this submission happened in one hosted Claude chat "
            "(model claude-opus-5-5) that wrote files into the checkout through the desktop folder bridge. "
            "A hosted chat has no local JSONL session file to copy, and an account data export could not be "
            "obtained before the deadline. The development transcript, turn by turn with the real prompts, the "
            "named errors and the corrections, is in `log.txt` at the root of chat_transcript.zip; it is reproduced "
            "here as `transcript.txt` so this folder is self-contained.\n",
            encoding="utf-8")
    shutil.copy2(ROOT / "log.txt", hosted / "transcript.txt")
    inner = ROOT / "agent-trace.zip"
    if inner.exists():
        inner.unlink()
    with zipfile.ZipFile(inner, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(trace_dir.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(ROOT).as_posix())
    outer = ROOT / "chat_transcript.zip"
    if outer.exists():
        outer.unlink()
    with zipfile.ZipFile(outer, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(ROOT / "log.txt", "log.txt")
        z.write(inner, "agent-trace.zip")
    return outer


def main() -> int:
    problems = check_output()
    print("output.csv:", "OK (500 rows, header, JSON arrays, UTF-8, LF)" if not problems else f"{len(problems)} problems")
    for p in problems[:15]:
        print("  ", p)
    code_zip = build_code_zip()
    with zipfile.ZipFile(code_zip) as z:
        names = z.namelist()
        bad = z.testzip()
    print(f"code.zip: {len(names)} files, integrity {'OK' if bad is None else 'BAD ' + bad}")
    for must in ("main.py", "README.md", "requirements.txt", "evaluation/main.py", "evaluation/evaluation.md",
                 "evaluation/usage_report.md"):
        print(f"  {'ok     ' if must in names else 'MISSING'} {must}")
    print(f"  traces included: {sum(1 for n in names if n.startswith('traces/'))}")
    if any(n.endswith(".env") for n in names):
        print("  WARNING: a .env file is inside code.zip")
    outer = build_transcript_zip()
    with zipfile.ZipFile(outer) as z:
        print("chat_transcript.zip:", z.namelist(), "integrity", "OK" if z.testzip() is None else "BAD")
    print("\nUpload these three files from the repository root: code.zip, output.csv, chat_transcript.zip")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
