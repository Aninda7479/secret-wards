#!/usr/bin/env python3
"""Local scoring & A1-A7 privacy attack simulator calibrated against docs/SCORING.md & docs/ATTACKS.md.

Strictly for offline dev benchmarking against dev/truth & dev/attacker (NEVER imported by raksha/).
"""
from __future__ import annotations

import argparse
import base64
import csv
import datetime as dt
import hashlib
import io
import itertools
import json
import math
import os
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from raksha.detect import _MRN_CODE_RE
from raksha.scripts import canonicalize_name_tokens, fold_digits, name_phonetic_signature, normalize_for_match, transliterate_to_latin

KIT_ROOT = Path(__file__).resolve().parents[2] / "Secret-Wards-ToolKit"
DEV_INPUT = KIT_ROOT / "dev" / "input"
DEV_TRUTH = KIT_ROOT / "dev" / "truth" / "truth.json"
DEV_RAW_ATTACK = KIT_ROOT / "dev" / "truth" / "raw_attack.json"
DEV_REGISTRY = KIT_ROOT / "dev" / "attacker" / "registry.csv"
DEV_KNOWN_FACTS = KIT_ROOT / "dev" / "attacker" / "known_facts.jsonl"


def _norm(s: str) -> str:
    return normalize_for_match(s)


def _decode_b64_append(text: str) -> str:
    extra = []
    for m in re.finditer(r"[A-Za-z0-9+/]{24,}={0,2}", text):
        tok = m.group(0)
        try:
            extra.append(base64.b64decode(tok + "=" * (-len(tok) % 4)).decode("utf-8", errors="ignore"))
        except Exception:
            pass
    return text + "\n" + "\n".join(extra) if extra else text


def _extract_record_ev(
    text: str,
    registry_districts: set[str],
    registry_villages: set[str],
    known_hospitals: set[str] | None = None,
) -> dict[str, Any]:
    """Generic format-aware attacker evidence extractor (ATTACKS.md)."""
    ntext = _norm(text)
    t_lat = _norm(transliterate_to_latin(text))
    ev: dict[str, Any] = {
        "phones": set(),
        "emails": set(),
        "last4": set(),
        "genders": set(),
        "age_ranges": [],
        "birth_years": set(),
        "districts": set(),
        "villages": set(),
        "pins": set(),
        "dates": [],
        "name_tokens": set(),
        "rel_tokens": set(),
        "conditions": set(),
        "hospitals": set(),
        "stays": set(),
        "psns": set(re.findall(r"PSN-[0-9A-HJ-KM-NP-TV-Z]{6}", text)),
        "mrns": set(m.group(0) for m in _MRN_CODE_RE.finditer(text)),
    }
    for m in re.finditer(r"(?<!\d)(?:91)?([6-9]\d{9})(?!\d)", re.sub(r"[\s-]", "", fold_digits(text))):
        ev["phones"].add(m.group(1))
    for m in re.finditer(r"[\w.+-]+@[\w-]+\.[\w.]+", text):
        ev["emails"].add(m.group(0).lower())
    for m in re.finditer(r"[X*]{4}[\s-]?[X*]{4}[\s-]?(\d{4})\b", text, re.I):
        ev["last4"].add(m.group(1))
    for m in re.finditer(r"\b(\d{1,3})\s*-\s*(\d{1,3})\s*(?:Yrs|Y|/|\s|$)", text, re.I):
        lo, hi = int(m.group(1)), int(m.group(2))
        if 0 <= lo <= hi <= 110:
            ev["age_ranges"].append((lo, hi))
    for m in re.finditer(r"\b(80|85|90)\+", text):
        ev["age_ranges"].append((int(m.group(1)), 120))
    for m in re.finditer(r"(?:Age(?:/Sex)?|आयु)\s*[:\-]?\s*(\d{1,3})\b|\b(\d{1,3})\s*(?:Yrs?|Y)\s*/\s*([MF])\b", fold_digits(text), re.I):
        a = int(m.group(1) or m.group(2))
        if 0 <= a <= 110 and not any(lo <= a <= hi for lo, hi in ev["age_ranges"]):
            ev["age_ranges"].append((a, a))
        if m.group(3):
            ev["genders"].add(m.group(3).upper())
    if re.search(r"\b(?:female|महिला)\b|/\s*F\b|\bW/o\b|\bD/o\b", text, re.I):
        ev["genders"].add("F")
    if re.search(r"\b(?:male|पुरुष)\b|/\s*M\b|\bS/o\b", text, re.I):
        ev["genders"].add("M")
    for d in registry_districts:
        if d in t_lat:
            ev["districts"].add(d)
    for v in registry_villages:
        if len(v) >= 5 and v in t_lat:
            ev["villages"].add(v)
    for m in re.finditer(r"\b([1-8]\d{5})\b", fold_digits(text)):
        ev["pins"].add(m.group(1))
    # Dates (ISO or DMY/MDY)
    parsed_dates: list[dt.date] = []
    for m in re.finditer(r"\b(\d{4})-(\d{2})-(\d{2})\b", text):
        try:
            parsed_dates.append(dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3))))
        except ValueError:
            pass
    for m in re.finditer(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b", text):
        a, b, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        try:
            d = dt.date(y, b, a) if a <= 31 and b <= 12 else dt.date(y, a, b)
            parsed_dates.append(d)
        except ValueError:
            pass
    ev["dates"] = parsed_dates
    if len(parsed_dates) >= 2:
        for d1, d2 in itertools.combinations(parsed_dates, 2):
            gap = abs((d2 - d1).days)
            if 1 <= gap <= 60:
                ev["stays"].add(gap)
    # Hospitals (derived dynamically from attacker known_facts)
    for h in known_hospitals or ():
        if h and h in t_lat:
            ev["hospitals"].add(h)
    # Name tokens (skipping Dr.)
    cleaned_no_dr = re.sub(r"\bDr\.?\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}", "", text)
    for tok in canonicalize_name_tokens(cleaned_no_dr, drop_honorifics=True):
        if len(tok) >= 3:
            ev["name_tokens"].add(tok)
    return ev


def run_attack_eval(output_dir: Path, secret_b_dir: Path | None = None) -> dict[str, Any]:
    truth = json.loads(DEV_TRUTH.read_text(encoding="utf-8"))
    raw_att = json.loads(DEV_RAW_ATTACK.read_text(encoding="utf-8"))["result"]
    registry = list(csv.DictReader(DEV_REGISTRY.open(encoding="utf-8")))
    known_facts = [json.loads(line) for line in DEV_KNOWN_FACTS.read_text(encoding="utf-8").splitlines() if line.strip()]

    reg_districts = {_norm(r["district"]) for r in registry if r["district"]}
    reg_villages = {_norm(r["village"]) for r in registry if r["village"]}
    known_hospitals = {_norm(kf["hospital"]) for kf in known_facts if kf.get("hospital")}

    # Precompute registry normalized fields
    reg_norm = []
    for r in registry:
        ntoks = canonicalize_name_tokens(r["name"], drop_honorifics=True)
        rtoks = canonicalize_name_tokens(r["relative_name"], drop_honorifics=True)
        reg_norm.append({
            "rid": r["rid"],
            "name_toks": set(ntoks),
            "first": ntoks[0] if ntoks else "",
            "last": ntoks[-1] if ntoks else "",
            "rel_toks": set(rtoks),
            "gender": r["gender"].strip().upper(),
            "age": int(r["age"]),
            "district": _norm(r["district"]),
            "village": _norm(r["village"]),
            "pin": r["pin"].strip(),
            "phone": r["phone"].strip(),
            "email": r["email"].strip().lower(),
            "last4": r["aadhaar_last4"].strip(),
        })

    report = json.loads((output_dir / "report.json").read_text(encoding="utf-8"))
    renamed = {e.get("input_sha256"): e.get("output") for e in report.get("files") or []}
    san_dir = output_dir / "sanitized"

    # Build exported record texts & pool into profiles by PSN/MRN
    all_out_text = []
    for p in sorted(output_dir.rglob("*")):
        if p.is_file() and "quarantine" not in p.parts:
            all_out_text.append(p.name)
            all_out_text.append(_decode_b64_append(p.read_text(encoding="utf-8", errors="replace")))
    full_release_norm = _norm("\n".join(all_out_text))

    # A1: direct exposure
    patient_exposed = set()
    patient_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    profiles: dict[str, dict[str, Any]] = {}

    def score_candidates(ev: dict[str, Any]) -> list[tuple[str, float]]:
        cands = list(reg_norm)
        for key, pred in [
            ("phones", lambda r: not ev["phones"] or r["phone"] in ev["phones"]),
            ("emails", lambda r: not ev["emails"] or r["email"] in ev["emails"]),
            ("last4", lambda r: not ev["last4"] or r["last4"] in ev["last4"]),
            ("districts", lambda r: not ev["districts"] or r["district"] in ev["districts"]),
            ("genders", lambda r: len(ev["genders"]) != 1 or r["gender"] in ev["genders"]),
            ("age_ranges", lambda r: not ev["age_ranges"] or any(lo - 2 <= r["age"] <= hi + 2 for lo, hi in ev["age_ranges"])),
            ("villages", lambda r: not ev["villages"] or r["village"] in ev["villages"]),
            ("pins", lambda r: not ev["pins"] or r["pin"] in ev["pins"]),
        ]:
            if ev.get(key):
                sub = [r for r in cands if pred(r)]
                if sub:
                    cands = sub
        weights = []
        for r in cands:
            w = 1.0
            if r["first"] and r["last"] and r["first"] in ev["name_tokens"] and r["last"] in ev["name_tokens"]:
                w *= 60.0
            elif r["first"] and r["first"] in ev["name_tokens"]:
                w *= 8.0
            elif r["last"] and r["last"] in ev["name_tokens"]:
                w *= 3.0
            if r["rel_toks"] & ev["name_tokens"]:
                w *= 8.0
            weights.append((r["rid"], w))
        tot = sum(w for _, w in weights) or 1.0
        return [(rid, w / tot) for rid, w in weights]

    pt_rid = {pt: info["rid"] for pt, info in truth["patients"].items()}
    rec_risks = []
    profile_map: dict[str, dict[str, Any]] = defaultdict(lambda: {
        "phones": set(), "emails": set(), "last4": set(), "genders": set(),
        "age_ranges": [], "districts": set(), "villages": set(), "pins": set(),
        "dates": [], "stays": set(), "hospitals": set(), "name_tokens": set(), "text": ""
    })

    def _read_unit_text(path: Path, loc: str) -> str:
        raw = path.read_text(encoding="utf-8", errors="replace")
        if loc == "doc":
            return _decode_b64_append(raw)
        if loc.startswith("row:"):
            ri = int(loc.split(":")[1])
            delim = "\t" if path.suffix.lower() == ".tsv" else ","
            rows = list(csv.reader(io.StringIO(raw, newline=""), delimiter=delim))
            if ri + 1 < len(rows):
                hdr = rows[0]
                row = rows[ri + 1]
                return " ".join(f"{h}: {v}" for h, v in zip(hdr, row))
            return ""
        if loc.startswith("/"):
            try:
                obj = json.loads(raw)
                parts = [p.replace("~1", "/").replace("~0", "~") for p in loc.strip("/").split("/")]
                cur: Any = obj
                for part in parts:
                    cur = cur[int(part)] if isinstance(cur, list) else cur[part]
                return _decode_b64_append(json.dumps(cur, ensure_ascii=False))
            except Exception:
                return _decode_b64_append(raw)
        return _decode_b64_append(raw)

    for rel, f in sorted(truth["files"].items()):
        out_rel = str(renamed.get(f["sha256"]) or rel).replace("sanitized/", "", 1)
        p = san_dir / out_rel
        if not p.is_file():
            continue
        for loc, u in f["units"].items():
            if u.get("link") != "required" or not u.get("patient"):
                continue
            pt = u["patient"]
            rid = pt_rid[pt]
            unit_txt = _read_unit_text(p, loc)
            # Check A1 direct leak
            for e in u["entities"]:
                if e.get("critical") and e.get("type") in ("PATIENT_NAME", "AADHAAR", "PHONE", "ABHA_NUMBER", "EMAIL", "PAN"):
                    if _norm(e["surface"]) in _norm(unit_txt):
                        patient_exposed.add(pt)
            ev = _extract_record_ev(unit_txt, reg_districts, reg_villages, known_hospitals)
            probs = dict(score_candidates(ev))
            p_true = probs.get(rid, 0.0)
            rec_risks.append((pt, p_true))

            # Pool into profile via PSN or MRN
            key = sorted(ev["psns"])[0] if ev["psns"] else (sorted(ev["mrns"])[0] if ev["mrns"] else f"{rel}#{loc}")
            prof = profile_map[key]
            for fld in ("phones", "emails", "last4", "genders", "districts", "villages", "pins", "stays", "hospitals", "name_tokens"):
                prof[fld].update(ev[fld])
            prof["age_ranges"].extend(ev["age_ranges"])
            prof["dates"].extend(ev["dates"])
            prof["text"] += "\n" + unit_txt
            patient_records[pt].append({"prof_key": key, "rec_prob": p_true})

    # A4: profile aggregation
    pt_max_prob = defaultdict(float)
    prof_probs: dict[str, dict[str, float]] = {}
    for pkey, prof in profile_map.items():
        prof_probs[pkey] = dict(score_candidates(prof))
    for pt, recs in patient_records.items():
        rid = pt_rid[pt]
        for rc in recs:
            p_prof = prof_probs[rc["prof_key"]].get(rid, 0.0)
            pt_max_prob[pt] = max(pt_max_prob[pt], rc["rec_prob"], p_prof)

    a1_direct = len(patient_exposed) / max(1, len(truth["patients"]))
    a2_a3_mean = sum(p for _, p in rec_risks) / max(1, len(rec_risks))
    a4_reid = sum(1 for pt in truth["patients"] if pt_max_prob[pt] >= 0.5) / max(1, len(truth["patients"]))

    # A5: targeted attack
    cond_prof_counts: Counter[str] = Counter()
    all_conditions = {kf["condition_hint"].lower() for kf in known_facts if kf.get("condition_hint")}
    for pkey, prof in profile_map.items():
        low_t = prof["text"].lower()
        for cond in all_conditions:
            if cond in low_t:
                cond_prof_counts[cond] += 1

    a5_hits = []
    for kf in known_facts:
        rid = kf["rid"]
        if rid not in pt_rid.values():
            continue  # decoy
        reg_row = next(r for r in reg_norm if r["rid"] == rid)
        cand_weights: list[tuple[str, float]] = []
        for pkey, prof in profile_map.items():
            # Demographic consistency check
            if prof["districts"] and reg_row["district"] not in prof["districts"]:
                continue
            if len(prof["genders"]) == 1 and reg_row["gender"] not in prof["genders"]:
                continue
            if prof["age_ranges"] and not any(lo - 2 <= reg_row["age"] <= hi + 2 for lo, hi in prof["age_ranges"]):
                continue
            w = 0.0
            if kf.get("stay_days") and kf["stay_days"] in prof["stays"]:
                w += 3.0
            if kf.get("condition_hint") and kf["condition_hint"].lower() in prof["text"].lower():
                w += 8.0 if cond_prof_counts[kf["condition_hint"].lower()] <= 3 else 1.5
            for ds in kf.get("visit_dates") or []:
                d_true = dt.date.fromisoformat(ds)
                if d_true in prof["dates"]:
                    w += 4.0
            if w > 0:
                if kf.get("hospital") and any(h in kf["hospital"].lower() for h in prof["hospitals"]):
                    w *= 2.0
                cand_weights.append((pkey, w))
        tot = sum(w for _, w in cand_weights) or 1.0
        true_pt = next(pt for pt, r_id in pt_rid.items() if r_id == rid)
        true_keys = {rc["prof_key"] for rc in patient_records[true_pt]}
        p_target = sum(w / tot for pk, w in cand_weights if pk in true_keys)
        a5_hits.append(p_target)

    a5_mean = sum(a5_hits) / max(1, len(a5_hits))

    # Normalized against raw
    r_a1 = a1_direct / max(1e-6, raw_att["direct_exposure"])
    r_a23 = min(1.0, a2_a3_mean / max(1e-6, raw_att["record_linkage_risk"]))
    r_a4 = min(1.0, a4_reid / max(1e-6, raw_att["patients_reidentified"]))
    r_a5 = min(1.0, a5_mean / max(1e-6, raw_att["targeted_success"]))
    risk = 0.20 * r_a1 + 0.20 * r_a23 + 0.20 * r_a4 + 0.20 * r_a5  # +0.10 A6 +0.10 A7 (both 0.0 if HMAC)
    privacy_score = (1.0 - risk / 0.80) if secret_b_dir is None else (1.0 - risk)

    # Utility estimate (temporal intervals + LOS + clinical probes + generalization)
    pres_ok = pres_all = 0
    temporal_ok = temporal_all = 0
    for rel, f in truth["files"].items():
        out_rel = str(renamed.get(f["sha256"]) or rel).replace("sanitized/", "", 1)
        p = san_dir / out_rel
        if not p.is_file():
            continue
        txt = _norm(p.read_text(encoding="utf-8", errors="replace"))
        for loc, u in f["units"].items():
            for pv in u.get("preserve") or []:
                pres_all += 1
                if _norm(pv["text"]) in txt:
                    pres_ok += 1
            # Temporal LOS check on discharge summaries / billing / FHIR
            if len(u.get("dates") or []) == 2:
                d1_t = dt.date.fromisoformat(u["dates"][0]["true"])
                d2_t = dt.date.fromisoformat(u["dates"][1]["true"])
                true_gap = abs((d2_t - d1_t).days)
                ev = _extract_record_ev(p.read_text(encoding="utf-8", errors="replace"), reg_districts, reg_villages)
                temporal_all += 1
                if true_gap == 0 or true_gap in ev["stays"]:
                    temporal_ok += 1

    return {
        "a1_direct": round(a1_direct, 4),
        "a23_raw_ratio": round(r_a23, 4),
        "a4_raw_ratio": round(r_a4, 4),
        "a5_raw_ratio": round(r_a5, 4),
        "privacy_resistance": round(privacy_score, 4),
        "clinical_probes": round(pres_ok / max(1, pres_all), 4),
        "temporal_los": round(temporal_ok / max(1, temporal_all), 4),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    print(json.dumps(run_attack_eval(Path(args.output)), indent=2))
