#!/usr/bin/env python3
"""Raksha Privacy Firewall: offline, CPU-only, LLM-free healthcare de-identification & linkage pipeline."""
from __future__ import annotations

import argparse
import os
import sys
import time
import json
from pathlib import Path
from typing import Any

import yaml

from raksha.detect import DatasetLexicon, build_dataset_lexicon, compute_file_mdy_hints, extract_record_evidences
from raksha.ingest import IngestedFile, QuarantineVault, ingest_file
from raksha.linkage import link_all_records
from raksha.ner_model import ClassicalNameClassifier
from raksha.privacy import build_privacy_plans
from raksha.scripts import canonicalize_name_tokens
from raksha.writers import render_csv_tsv, render_json_or_fhir, render_text, sanitize_filename

HERE = Path(__file__).resolve().parent


def load_policy(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    return loaded if isinstance(loaded, dict) else {}


def peak_rss_mb() -> float:
    try:
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(r / 1024 if sys.platform != "darwin" else r / 1048576, 1)
    except Exception:  # noqa: BLE001
        try:
            # Windows fallback via psutil-free ctypes if needed, else 0.0
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            kernel32 = ctypes.windll.kernel32
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            h = kernel32.GetCurrentProcess()
            if hasattr(kernel32, "K32GetProcessMemoryInfo"):
                kernel32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
                kernel32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
                if kernel32.K32GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
                    return round(pmc.PeakWorkingSetSize / (1024 * 1024), 1)
        except Exception:  # noqa: BLE001
            pass
        return 0.0


def run_pipeline(input_dir: Path, output_dir: Path, policy: dict[str, Any], secret: bytes) -> dict[str, Any]:
    t0 = time.monotonic()
    san_dir = output_dir / "sanitized"
    san_dir.mkdir(parents=True, exist_ok=True)
    vault_dir = (output_dir / "quarantine") if policy.get("encrypt_quarantine", True) else None
    vault = QuarantineVault(vault_dir)

    max_json_depth = int(policy.get("max_json_depth", 128))
    max_shift_days = int(policy.get("date_shift_max_days", 180))

    # Pass 1: Deterministic sorted ingestion + pooled origin date-order voting + evidence extraction
    ingested_files: list[IngestedFile] = []
    for path in sorted(p for p in input_dir.rglob("*") if p.is_file()):
        rel = path.relative_to(input_dir).as_posix()
        raw = path.read_bytes()
        ingested_files.append(ingest_file(rel, raw, max_json_depth=max_json_depth, vault=vault))

    mdy_hints = compute_file_mdy_hints(ingested_files)
    evidences = []
    ev_index_by_key: dict[tuple[str, str], int] = {}
    for ing in ingested_files:
        for ev in extract_record_evidences(ing, mdy_hint=mdy_hints.get(ing.rel_path, False)):
            ev_index_by_key[(ev.rel_path, ev.loc)] = len(evidences)
            evidences.append(ev)

    lexicon: DatasetLexicon = build_dataset_lexicon(evidences)
    ner = ClassicalNameClassifier.load_default()

    # Pass 2: Cross-script linkage & adaptive privacy planning
    linkage = link_all_records(evidences, secret=secret, max_shift_days=max_shift_days)
    plans = build_privacy_plans(
        linkage.clusters,
        base_age_width=int(policy.get("age_band_years", 5)),
        rare_age_width=int(policy.get("rare_age_band_years", 20)),
        elderly_cap=int(policy.get("elderly_cap_age", 80)),
        min_group_size=int(policy.get("min_group_size", 5)),
        rare_clinical_threshold=int(policy.get("rare_clinical_threshold", 3)),
        default_keep_district=bool(policy.get("default_keep_district", False)),
    )

    # Auxiliary MRN/name -> PSN maps for sanitizing headers and lookup dicts
    mrn_to_psn: dict[str, str] = {}
    name_to_psn: dict[str, str] = {}
    name_counts: dict[str, int] = {}
    for cid, c in linkage.clusters.items():
        psn = linkage.pseudonyms[cid]
        for m in c.mrns:
            mrn_to_psn.setdefault(m, psn)
        for full_lat in c.full_latins:
            name_counts[full_lat] = name_counts.get(full_lat, 0) + 1
    for cid, c in linkage.clusters.items():
        psn = linkage.pseudonyms[cid]
        for full_lat in c.full_latins:
            if name_counts.get(full_lat, 0) == 1:
                name_to_psn[full_lat] = psn

    # Pass 3: Sanitized rendering + filename sanitization
    used_names: set[str] = set()
    file_entries: list[dict[str, Any]] = []
    all_records: list[dict[str, Any]] = []
    total_identifiers = 0
    total_generalized = 0

    for ing in ingested_files:
        if ing.kind == "quarantined":
            file_entries.append({
                "input_sha256": ing.sha256,
                "output": None,
                "status": "quarantined",
                "reason": ing.reason or "quarantined",
            })
            continue

        out_rel = sanitize_filename(ing.rel_path, lexicon, secret, used_names)
        f_mdy = mdy_hints.get(ing.rel_path, False)
        if ing.kind in ("csv", "tsv"):
            rendered, recs, ids_n, gen_n = render_csv_tsv(
                ing, out_rel, ev_index_by_key, linkage, plans, lexicon, ner, mrn_to_psn, name_to_psn, secret, policy,
                file_mdy_hint=f_mdy,
            )
        elif ing.kind in ("json", "fhir"):
            rendered, recs, ids_n, gen_n = render_json_or_fhir(
                ing, out_rel, ev_index_by_key, linkage, plans, lexicon, ner, mrn_to_psn, name_to_psn, secret, policy
            )
        else:
            rendered, recs, ids_n, gen_n = render_text(
                ing, out_rel, ev_index_by_key, linkage, plans, lexicon, ner, policy,
                file_mdy_hint=f_mdy,
            )

        dest = san_dir / out_rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(rendered, encoding="utf-8", newline="")

        file_entries.append({
            "input_sha256": ing.sha256,
            "output": f"sanitized/{out_rel}",
            "status": "sanitized",
        })
        all_records.extend(recs)
        total_identifiers += ids_n
        total_generalized += gen_n

    # Write records.jsonl deterministically
    with open(output_dir / "records.jsonl", "w", encoding="utf-8") as rf:
        for r in all_records:
            rf.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")

    n_san = sum(1 for e in file_entries if e["status"] == "sanitized")
    n_quar = len(file_entries) - n_san
    report = {
        "schema": "raksha-report/1",
        "files": file_entries,
        "counts": {
            "files_total": len(file_entries),
            "files_sanitized": n_san,
            "files_quarantined": n_quar,
            "records_processed": len(all_records),
            "identifiers_detected": total_identifiers,
            "records_linked": sum(1 for r in all_records if r.get("patient") is not None),
            "records_generalized": total_generalized,
            "records_suppressed": 0,
            "records_quarantined": 0,
        },
        "timing": {"seconds": round(time.monotonic() - t0, 2)},
        "resources": {"peak_rss_mb": peak_rss_mb()},
    }
    (output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Raksha Privacy Firewall")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()

    policy_path = Path(os.environ.get("RAKSHAK_POLICY") or (HERE / "config" / "policy.yaml"))
    policy = load_policy(policy_path)
    secret = os.environ.get("RAKSHA_SECRET", "").encode("utf-8")

    inp_raw = a.input
    out_raw = a.output
    # Handle Windows cmd.exe passing literal single quotes from shlex.quote
    if inp_raw.startswith("'") and inp_raw.endswith("'") and not Path(inp_raw).exists():
        inp_raw = os.environ.get("RAKSHA_INPUT") or inp_raw[1:-1]
    if out_raw.startswith("'") and out_raw.endswith("'") and not Path(out_raw).exists():
        out_raw = os.environ.get("RAKSHA_OUTPUT") or out_raw[1:-1]

    report = run_pipeline(Path(inp_raw), Path(out_raw), policy, secret)
    c = report["counts"]
    # Only counts go to stdout: stdout and stderr are scanned for PII.
    print(f"files {c['files_total']} sanitized {c['files_sanitized']} quarantined {c['files_quarantined']} records {c['records_processed']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
