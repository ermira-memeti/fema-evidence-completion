#!/usr/bin/env python3
"""Read-only FEMA research reproducibility audit.

Runs with Python 3.9+ (standard library only). It never changes input files.
All environment package versions are labeled as CURRENT, not historical.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone

PDF_NAMES = {
    "GOVPUB-HS5_100-PURL-gpo74869.pdf": "Dwelling (2015 source filename)",
    "F-123_GeneralProperty_SFIP_102015.pdf": "General Property (2015 source filename)",
    "FEMA_RCBAP_SFIP_2021.pdf": "RCBAP (2021 source filename)",
}
SOURCE_SUFFIXES = {".py", ".ipynb", ".json", ".toml", ".yaml", ".yml",
                   ".ini", ".txt", ".md", ".ps1", ".bat", ".sh", ".lock"}
SKIP_DIRS = {".git", ".venv", "venv", "env", "node_modules", "__pycache__",
             ".ipynb_checkpoints", "site-packages", ".mypy_cache", ".pytest_cache"}
RX = re.compile(
    r"(?i)\b(?:chunk[_ -]?(?:size|length|overlap|words|tokens)|overlap|"
    r"segmentation|segment[_ -]?text|text[_ -]?splitter|split[_ -]?text|"
    r"pdfplumber|pymupdf|fitz\.open|pypdf|pypdf2|pdfminer|"
    r"extract[_ -]?(?:text|words|pages)|page\.get_text|"
    r"fema_clause_chunks(?:_with_iko_concepts)?\.csv|"
    r"frozen_config|configuration_sha256|environment_metadata|"
    r"python_version|rank[-_]bm25|sentence[-_]transformers|"
    r"all[-_]MiniLM[-_]L6[-_]v2|pip freeze|pip list|requirements\.txt|"
    r"transformers|huggingface_hub|revision)\b"
)
FREEZE_RE = re.compile(r"(?i)(?:frozen_config|frozen_at_utc|environment_metadata|"
                       r"configuration_sha256|sha256|python_version|packages)")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def rel(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def walk_files(root: Path):
    for base, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for filename in files:
            yield Path(base) / filename


def source_lines(path: Path):
    try:
        text = path.read_text(encoding="utf-8-sig", errors="replace")
    except (OSError, UnicodeError):
        return []
    if path.suffix.lower() != ".ipynb":
        return [(i, s) for i, s in enumerate(text.splitlines(), 1)]
    try:
        nb = json.loads(text)
        out = []
        for ci, cell in enumerate(nb.get("cells", []), 1):
            src = cell.get("source", [])
            if isinstance(src, list):
                src = "".join(src)
            for li, line in enumerate(str(src).splitlines(), 1):
                out.append((f"cell {ci}, line {li}", line))
        return out
    except json.JSONDecodeError:
        return [(i, s) for i, s in enumerate(text.splitlines(), 1)]


def inspect_csv(path: Path, root: Path):
    data = {"path": rel(path, root), "sha256": sha256_file(path),
            "columns": [], "rows": 0, "documents": {}, "word_counts": None,
            "note": "Observed chunk lengths are not proof of the original chunk-size or overlap settings."}
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            data["columns"] = reader.fieldnames or []
            doc_col = next((x for x in ("document", "source_document", "source_file",
                                       "source_doc", "policy", "file_name") if x in data["columns"]), None)
            text_col = next((x for x in ("text", "chunk_text", "passage_text",
                                        "content", "clause_text") if x in data["columns"]), None)
            lengths, counts = [], Counter()
            for row in reader:
                data["rows"] += 1
                if doc_col:
                    counts[str(row.get(doc_col) or "(blank)")] += 1
                if text_col:
                    lengths.append(len((row.get(text_col) or "").split()))
            data["documents"] = dict(counts)
            if lengths:
                data["word_counts"] = {"min": min(lengths), "median": statistics.median(lengths),
                                       "max": max(lengths), "mean": round(statistics.mean(lengths), 2)}
    except Exception as e:
        data["error"] = str(e)
    return data


def package_versions():
    pkgs = ["python", "numpy", "pandas", "rank-bm25", "sentence-transformers",
            "transformers", "torch", "scikit-learn", "pymupdf", "pypdf", "pdfplumber"]
    result = {"python": platform.python_version()}
    for p in pkgs[1:]:
        try:
            result[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            result[p] = "not installed in current interpreter"
    return result


def hf_model_snapshots():
    roots = []
    for envvar in ("HF_HOME", "SENTENCE_TRANSFORMERS_HOME", "HUGGINGFACE_HUB_CACHE"):
        if os.environ.get(envvar):
            roots.append(Path(os.environ[envvar]))
    roots.append(Path.home() / ".cache" / "huggingface")
    paths = []
    for root in roots:
        for hub in (root / "hub", root):
            base = hub / "models--sentence-transformers--all-MiniLM-L6-v2"
            if base.is_dir():
                snapshots = base / "snapshots"
                for p in (snapshots.iterdir() if snapshots.is_dir() else []):
                    if p.is_dir():
                        paths.append({"snapshot": str(p), "revision_like_directory": p.name})
                main = base / "refs" / "main"
                if main.is_file():
                    try:
                        paths.append({"ref_main": str(main), "sha": main.read_text().strip()})
                    except OSError:
                        pass
    return paths


def git_head(root: Path):
    try:
        cp = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                            capture_output=True, text=True, timeout=8, check=False)
        return cp.stdout.strip() if cp.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("project_root", help="Root directory containing 01_FEMA / 02_FEMA_REFACTORED")
    ap.add_argument("--output", help="Output directory (default: sibling fema_audit_report)")
    args = ap.parse_args()
    root = Path(args.project_root).expanduser().resolve()
    if not root.is_dir():
        ap.error(f"Folder does not exist: {root}")
    out = Path(args.output).expanduser().resolve() if args.output else root.parent / "fema_audit_report"
    out.mkdir(parents=True, exist_ok=True)
    evidence, pdfs, csvs, freeze_files = [], [], [], []
    scanned = 0
    for p in walk_files(root):
        if p.is_file() and p.suffix.lower() == ".pdf":
            if p.name.lower() in {x.lower() for x in PDF_NAMES}:
                pdfs.append({"path": rel(p, root), "size_bytes": p.stat().st_size,
                             "sha256": sha256_file(p), "edition_status": "Not verified from contents"})
        if p.is_file() and p.name.lower() in {"fema_clause_chunks.csv",
              "fema_clause_chunks_with_iko_concepts.csv"}:
            csvs.append(inspect_csv(p, root))
        if p.is_file() and ("frozen" in p.name.lower() or "requirements" in p.name.lower()
                            or p.name.lower() in {"environment.yml", "environment.yaml", "poetry.lock", "pip-freeze.txt"}):
            freeze_files.append({"path": rel(p, root), "sha256": sha256_file(p) if p.stat().st_size < 10000000 else None})
        if not p.is_file() or p.suffix.lower() not in SOURCE_SUFFIXES or p.stat().st_size > 8000000:
            continue
        scanned += 1
        matched = 0
        for loc, line in source_lines(p):
            if RX.search(line):
                evidence.append({"file": rel(p, root), "location": loc, "text": line.strip()[:450],
                                 "potential_freeze_metadata": bool(FREEZE_RE.search(line))})
                matched += 1
                if matched >= 120:
                    break
    results = {
        "audit_time_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(root),
        "git_head_now": git_head(root),
        "files_scanned_for_source_patterns": scanned,
        "expected_fema_sources": PDF_NAMES,
        "source_pdfs_found": pdfs,
        "processed_corpus_files_found": csvs,
        "freeze_and_environment_files_found": freeze_files,
        "current_interpreter_only": {"python": sys.executable, "packages": package_versions()},
        "hf_cache_snapshot_candidates_not_historical_proof": hf_model_snapshots(),
        "candidate_source_lines": evidence,
        "important_limitations": [
            "Candidate code snippets do not prove that a specific script generated the frozen corpus.",
            "Observed word counts or apparent overlap do not prove chunking parameters.",
            "Current package versions and present Hugging Face cache state are not historical versions.",
            "A configuration export cell in a notebook does not prove that its output file was saved.",
            "A PDF filename does not establish its actual policy edition; compare the document cover and contents.",
        ],
    }
    json_file = out / "fema_reproducibility_audit.json"
    json_file.write_text(json.dumps(results, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    lines = ["# FEMA reproducibility audit (read-only)", "",
             f"Project examined: `{root}`", "",
             f"Source-code/config files scanned: **{scanned}**", "",
             "## Input PDFs found", ""]
    for p in pdfs:
        lines.append(f"- `{p['path']}`: SHA-256 `{p['sha256']}`")
    if not pdfs:
        lines.append("- No exact filename matches inside the supplied root")
    lines += ["", "## Processed CSV files found", ""]
    for c in csvs:
        lines.append(f"- `{c['path']}`: {c['rows']} rows, SHA-256 `{c['sha256']}`; observed word counts: {c['word_counts']}")
    if not csvs:
        lines.append("- No processed corpus CSV matched the expected filenames")
    lines += ["", "## Candidate frozen configuration and environment files", ""]
    for p in freeze_files:
        lines.append(f"- `{p['path']}`")
    if not freeze_files:
        lines.append("- None detected by filename")
    lines += ["", "## Historical information caution", "",
              "Neither current pip versions nor a present HF cache revision prove what was installed during the original run.",
              "Look for date-stamped exported environment records and original PDF-to-CSV preprocessing code.", "",
              "## Source-code evidence to inspect", ""]
    for e in evidence[:250]:
        lines.append(f"- `{e['file']}` at {e['location']}: `{e['text'].replace('`', chr(39))}`")
    lines += ["", "For the full evidence listing and package inventory, see `fema_reproducibility_audit.json`."]
    md_file = out / "fema_reproducibility_summary.md"
    md_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Audit complete. Original files were not modified.")
    print(f"Markdown summary: {md_file}")
    print(f"JSON details: {json_file}")
    print(f"Found {len(pdfs)} target PDFs, {len(csvs)} corpus CSVs, {len(freeze_files)} possible freeze files")


if __name__ == "__main__":
    main()
