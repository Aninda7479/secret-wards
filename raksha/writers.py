"""Format-preserving writers (CSV/TSV, JSON, FHIR, Text), filename sanitizer, and output emitters."""
from __future__ import annotations

import csv
import datetime as dt
import io
import json
import re
from pathlib import Path
from typing import Any

from .context import find_protected_spans
from .detect import (
    _AADHAAR_MASKED_RE,
    _MRN_CODE_RE,
    _PHONE_RE,
    DatasetLexicon,
    TextScrubber,
    classify_field_name,
    classify_json_structure,
    count_mdy_dmy_votes,
    detect_mdy_preference,
    fold_digits,
    format_shifted_date,
    infer_column_roles_from_values,
    normalize_mrn,
    parse_date_hint,
)
from .fhir_clean import sanitize_fhir_bundle
from .ingest import IngestedFile
from .linkage import LinkageResult, hmac_safe_token
from .ner_model import ClassicalNameClassifier
from .privacy import ClusterPrivacyPlan, format_age_band
from .scripts import canonicalize_name_tokens, has_devanagari, normalize_for_match

_PATH_SEG_PII_RE = re.compile(
    r"([\\/])([A-Za-z]+(?:_[A-Za-z]+)*_\d{4,}|\d{6,})([\\/])"
)


def sanitize_filename(
    rel_path: str,
    lexicon: DatasetLexicon,
    secret: bytes,
    used_names: set[str],
    linked_psn: str | None = None,
) -> str:
    """Rename output file deterministically if relative filename contains PII."""
    p = Path(rel_path)
    stem = p.stem
    stem_words = stem.replace("_", " ").replace("-", " ")
    folded = fold_digits(stem_words)

    has_pii = False
    if _PHONE_RE.search(folded) or _MRN_CODE_RE.search(stem.replace("_", " ")):
        has_pii = True
    elif any(mrn in normalize_mrn(stem) for mrn in lexicon.mrns if len(mrn) >= 5):
        has_pii = True
    else:
        # Check patient full name or multi-token name inside filename
        toks = canonicalize_name_tokens(stem_words, drop_honorifics=True)
        for i in range(len(toks)):
            if i + 1 < len(toks) and f"{toks[i]} {toks[i+1]}" in lexicon.full_names_norm:
                has_pii = True
                break
            if toks[i] in lexicon.given_names_norm and len(toks[i]) >= 4:
                has_pii = True
                break

    if not has_pii:
        used_names.add(rel_path)
        return rel_path

    # Build deterministic, PII-free replacement filename in the same directory
    tok = hmac_safe_token(secret, rel_path)
    prefix = "doc"
    if stem.lower().startswith("nursing"):
        prefix = "nursing"
    elif "report" in stem.lower():
        prefix = "report"
    elif "discharge" in stem.lower() or "_ds_" in stem.lower():
        prefix = "discharge"
    tag = f"{prefix}_{tok}"
    cand = (p.parent / f"{tag}{p.suffix}").as_posix() if str(p.parent) != "." else f"{tag}{p.suffix}"
    counter = 1
    while cand in used_names:
        cand = (p.parent / f"{tag}_{counter}{p.suffix}").as_posix() if str(p.parent) != "." else f"{tag}_{counter}{p.suffix}"
        counter += 1
    used_names.add(cand)
    return cand


def _scrub_metadata_path(val: str) -> str:
    val2 = _PATH_SEG_PII_RE.sub(r"\1[REDACTED]\3", val)
    if val2 == val:
        # Also scrub standalone path segments containing underscores + digits
        parts = re.split(r"([\\/])", val)
        for i in range(0, len(parts), 2):
            seg = parts[i]
            if re.fullmatch(r"[A-Za-z]+(?:_[A-Za-z0-9]+)*_\d{4,}", seg) or re.fullmatch(r"\d{6,}", seg):
                parts[i] = "[REDACTED]"
        val2 = "".join(parts)
    return val2


def _make_scrubber(
    lexicon: DatasetLexicon,
    ner: ClassicalNameClassifier,
    psn: str | None,
    shift_days: int,
    mdy_hint: bool,
    plan: ClusterPrivacyPlan | None,
    policy: dict[str, Any],
) -> TextScrubber:
    width = plan.age_band_width if plan else int(policy.get("age_band_years", 5))
    cap = plan.elderly_cap if plan else int(policy.get("elderly_cap_age", 80))
    keep_dist = plan.keep_district if plan else False
    return TextScrubber(
        lexicon=lexicon,
        ner=ner,
        patient_pseudonym=psn,
        date_shift_days=shift_days,
        mdy_hint=mdy_hint,
        suppress_dob=bool(policy.get("suppress_dob", True)),
        suppress_pin=bool(policy.get("suppress_pin", True)),
        age_band_fn=lambda a: format_age_band(a, width=width, elderly_cap=cap),
        keep_district=keep_dist,
    )


def _lookup_mrn_or_name_psn(
    key_str: str,
    mrn_to_psn: dict[str, str],
    name_to_psn: dict[str, str],
) -> str | None:
    nmrn = normalize_mrn(key_str)
    if nmrn in mrn_to_psn:
        return mrn_to_psn[nmrn]
    for m in _MRN_CODE_RE.finditer(key_str):
        k = normalize_mrn(m.group(0))
        if k in mrn_to_psn:
            return mrn_to_psn[k]
    toks = canonicalize_name_tokens(key_str, drop_honorifics=True)
    if len(toks) >= 2:
        full = " ".join(toks)
        if full in name_to_psn:
            return name_to_psn[full]
    return None


def render_csv_tsv(
    ingested: IngestedFile,
    out_rel: str,
    ev_index_by_key: dict[tuple[str, str], int],
    linkage: LinkageResult,
    plans: dict[int, ClusterPrivacyPlan],
    lexicon: DatasetLexicon,
    ner: ClassicalNameClassifier,
    mrn_to_psn: dict[str, str],
    name_to_psn: dict[str, str],
    secret: bytes,
    policy: dict[str, Any],
    file_mdy_hint: bool = False,
) -> tuple[str, list[dict[str, Any]], int, int]:
    """Sanitize a CSV/TSV file while preserving columns, delimiter, and injecting pseudonyms."""
    rows = ingested.rows or []
    if not rows:
        return "", [], 0, 0

    header, body = rows[0], rows[1:]
    roles = infer_column_roles_from_values(header, body)
    col_mdy = []
    for ci in range(len(header)):
        m_v, d_v = count_mdy_dmy_votes([r[ci] for r in body if ci < len(r)], header[ci])
        col_mdy.append((m_v > d_v) if m_v != d_v else file_mdy_hint)
    is_clean = ingested.rel_path.startswith("clean/")

    # Sanitize headers only if header contains PII (e.g. ward_vitals_sheet.csv)
    clean_header: list[str] = []
    id_count = 0
    gen_count = 0
    header_scrubber = _make_scrubber(lexicon, ner, None, 0, False, None, policy)
    for ci, h in enumerate(header):
        psn_h = _lookup_mrn_or_name_psn(h, mrn_to_psn, name_to_psn)
        if psn_h or _MRN_CODE_RE.search(h) or _PHONE_RE.search(fold_digits(h)):
            clean_header.append(psn_h if psn_h else f"patient_col_{ci}")
            id_count += 1
        else:
            ch = header_scrubber.scrub_text(h, decode_b64=False, is_clean_doc=True)
            clean_header.append(ch)

    buf = io.StringIO()
    w = csv.writer(buf, delimiter=ingested.delimiter, lineterminator="\n")
    w.writerow(clean_header)

    records_out: list[dict[str, Any]] = []
    for ri, row in enumerate(body):
        loc = f"row:{ri}"
        ev_idx = ev_index_by_key.get((ingested.rel_path, loc))
        cid = linkage.record_to_cluster.get(ev_idx) if ev_idx is not None else None
        psn = linkage.pseudonyms.get(cid) if cid is not None else None
        shift = linkage.date_shifts.get(cid, 0) if cid is not None else 0
        plan = plans.get(cid) if cid is not None else None

        scrubber = _make_scrubber(lexicon, ner, psn, shift, False, plan, policy)
        width = plan.age_band_width if plan else int(policy.get("age_band_years", 5))
        cap = plan.elderly_cap if plan else int(policy.get("elderly_cap_age", 80))
        keep_dist = plan.keep_district if plan else False

        new_row: list[str] = []
        psn_injected = False
        row_generalized = False

        for ci, cell in enumerate(row):
            role = roles[ci] if ci < len(roles) else None
            val = cell
            sval = val.strip()
            if is_clean or not sval:
                new_row.append(val)
                continue

            if role == "CLINICAL":
                new_row.append(val)
                continue
            if role == "MRN":
                if psn and not psn_injected:
                    new_row.append(psn)
                    psn_injected = True
                else:
                    new_row.append(psn or "[MRN]")
                id_count += 1
            elif role == "PATIENT_NAME":
                if psn and not psn_injected:
                    new_row.append(psn)
                    psn_injected = True
                else:
                    new_row.append("[NAME]")
                id_count += 1
            elif role == "MENTIONED_NAME":
                if any(k_sp == "doctor" for _, _, k_sp in find_protected_spans(val)):
                    new_row.append(scrubber.scrub_text(val, decode_b64=True))
                else:
                    new_row.append("[NAME]")
                id_count += 1
            elif role == "RELATIVE_NAME":
                new_row.append("[RELATIVE]")
                id_count += 1
            elif role == "PHONE":
                new_row.append("[PHONE]")
                id_count += 1
            elif role == "EMAIL":
                new_row.append("[EMAIL]")
                id_count += 1
            elif role == "ABHA_ADDRESS":
                new_row.append("[ABHA_ADDR]")
                id_count += 1
            elif role == "ABHA_NUMBER":
                new_row.append("[ABHA]")
                id_count += 1
            elif role == "AADHAAR":
                new_row.append("[AADHAAR_MASKED]" if _AADHAAR_MASKED_RE.fullmatch(fold_digits(sval)) else "[AADHAAR]")
                id_count += 1
            elif role == "PAN":
                new_row.append("[PAN]")
                id_count += 1
            elif role == "INSURANCE_ID":
                new_row.append("[INSURANCE_ID]")
                id_count += 1
            elif role == "DOB":
                new_row.append("[DOB]")
                id_count += 1
                row_generalized = True
            elif role == "AGE":
                m = re.search(r"\d+", fold_digits(sval))
                if m:
                    new_row.append(format_age_band(int(m.group(0)), width=width, elderly_cap=cap))
                    row_generalized = True
                else:
                    new_row.append(val)
            elif role == "AGE_SEX":
                m = re.search(r"(\d+)\s*/\s*([MF])", fold_digits(sval), re.I)
                if m:
                    new_row.append(f"{format_age_band(int(m.group(1)), width=width, elderly_cap=cap)}/{m.group(2).upper()}")
                    row_generalized = True
                else:
                    new_row.append(val)
            elif role == "VILLAGE":
                new_row.append("[VILLAGE]")
                id_count += 1
                row_generalized = True
            elif role == "TEHSIL":
                new_row.append("[TEHSIL]")
                row_generalized = True
            elif role == "PIN":
                new_row.append("[PIN]")
                id_count += 1
                row_generalized = True
            elif role == "DISTRICT":
                if keep_dist:
                    new_row.append(val)
                else:
                    new_row.append("[REGION]")
                    row_generalized = True
            elif role == "ADDRESS":
                scrubber.mdy_hint = col_mdy[ci]
                new_row.append(scrubber.scrub_text(val, decode_b64=True))
                row_generalized = True
            elif role == "DATE":
                d, tag = parse_date_hint(sval, mdy_hint=col_mdy[ci])
                if d and shift != 0:
                    new_row.append(format_shifted_date(d + dt.timedelta(days=shift), sval, tag))
                    row_generalized = True
                else:
                    new_row.append(val)
            else:
                scrubber.mdy_hint = col_mdy[ci]
                new_row.append(scrubber.scrub_text(val, decode_b64=True))

        # Guarantee pseudonym is present inside row if linked
        if psn and not psn_injected and new_row:
            for ci, role in enumerate(roles):
                if role in ("MRN", "PATIENT_NAME", "NAME_GENERIC"):
                    new_row[ci] = psn
                    psn_injected = True
                    break
        if row_generalized:
            gen_count += 1
        id_count += scrubber.identifiers_detected
        w.writerow(new_row)

        rec_entry: dict[str, Any] = {"file": f"sanitized/{out_rel}", "loc": loc, "patient": psn}
        if row_generalized:
            rec_entry["status"] = "generalized"
        records_out.append(rec_entry)

    return buf.getvalue(), records_out, id_count, gen_count


def _scrub_json_node(
    node: Any,
    parent_key: str,
    scrubber: TextScrubber,
    psn: str | None,
    shift: int,
    plan: ClusterPrivacyPlan | None,
    mrn_to_psn: dict[str, str],
    name_to_psn: dict[str, str],
    secret: bytes,
    policy: dict[str, Any],
    psn_state: dict[str, bool],
    counters: dict[str, int],
) -> Any:
    width = plan.age_band_width if plan else int(policy.get("age_band_years", 5))
    cap = plan.elderly_cap if plan else int(policy.get("elderly_cap_age", 80))
    keep_dist = plan.keep_district if plan else False
    is_clean = scrubber.patient_pseudonym is None and parent_key == "__clean__"

    if isinstance(node, list):
        return [
            _scrub_json_node(x, parent_key, scrubber, psn, shift, plan, mrn_to_psn, name_to_psn, secret, policy, psn_state, counters)
            for x in node
        ]

    if isinstance(node, dict):
        # Handle split name objects {"first": ..., "last": ..., ...}
        if "first" in node or "last" in node:
            out_d: dict[str, Any] = {}
            for k, v in node.items():
                if k == "first":
                    out_d[k] = psn if psn else "[NAME]"
                    if psn:
                        psn_state["injected"] = True
                elif k in ("last", "middle") or isinstance(v, str):
                    out_d[k] = "[NAME]"
                else:
                    out_d[k] = _scrub_json_node(v, k, scrubber, psn, shift, plan, mrn_to_psn, name_to_psn, secret, policy, psn_state, counters)
                counters["ids"] += 1
            return out_d

        out_dict: dict[str, Any] = {}
        key_counter = 0
        parent_role = classify_field_name(parent_key)

        for k, v in node.items():
            # Sanitize dictionary key itself if key contains PII/MRN or parent is an index map
            new_k = k
            k_psn = _lookup_mrn_or_name_psn(k, mrn_to_psn, name_to_psn)
            k_norm_name = " ".join(canonicalize_name_tokens(k, drop_honorifics=True))
            k_norm_mrn = normalize_mrn(k)
            is_pii_key = (
                parent_role in ("MRN", "PATIENT_NAME")
                or parent_key.lower().startswith("by_")
                or bool(k_psn)
                or (k_norm_name in scrubber.lex.full_names_norm)
                or (k_norm_mrn in scrubber.lex.mrns)
                or bool(_MRN_CODE_RE.search(k))
                or bool(_PHONE_RE.search(fold_digits(k)))
            )
            if is_pii_key:
                key_counter += 1
                if k_psn:
                    cand_k = k_psn if k_psn not in out_dict else f"{k_psn}_{key_counter}"
                else:
                    cand_k = f"ID_{hmac_safe_token(secret, f'{parent_key}:{k}')}"
                new_k = cand_k
                counters["ids"] += 1

            role = classify_field_name(k)
            if role == "CLINICAL":
                out_dict[new_k] = v
                continue

            if isinstance(v, (dict, list)):
                out_dict[new_k] = _scrub_json_node(v, k, scrubber, psn, shift, plan, mrn_to_psn, name_to_psn, secret, policy, psn_state, counters)
            elif v is None:
                out_dict[new_k] = None
            elif isinstance(v, bool):
                out_dict[new_k] = v
            elif isinstance(v, (int, float)):
                # Catch Aadhaar / Phone stored as raw JSON int
                if role in ("AADHAAR", "ABHA_NUMBER", "PHONE", "MRN", "PIN"):
                    out_dict[new_k] = None
                    counters["ids"] += 1
                elif role == "AGE" and isinstance(v, int):
                    out_dict[new_k] = format_age_band(v, width=width, elderly_cap=cap)
                    counters["gen"] += 1
                else:
                    sval = str(int(v)) if isinstance(v, int) else str(v)
                    if isinstance(v, int) and (len(sval) in (10, 12, 14) and sval[0] in "123456789"):
                        out_dict[new_k] = None
                        counters["ids"] += 1
                    else:
                        out_dict[new_k] = v
            elif isinstance(v, str):
                sval = v.strip()
                if not sval:
                    out_dict[new_k] = v
                elif role == "METADATA_PATH" or re.match(r"^(?:[A-Za-z]:\\|/(?:home|var|tmp|opt|data|exports|mnt)/)", sval):
                    out_dict[new_k] = scrubber.scrub_text(_scrub_metadata_path(v), decode_b64=False)
                    counters["ids"] += 1
                elif role == "MRN":
                    out_dict[new_k] = psn if psn else "[MRN]"
                    if psn:
                        psn_state["injected"] = True
                    counters["ids"] += 1
                elif role == "MENTIONED_NAME" or (role == "NAME_GENERIC" and parent_role == "MENTIONED_NAME"):
                    # Keep doctor mentions intact if present, otherwise mask caller/witness name
                    if any(k_sp == "doctor" for _, _, k_sp in find_protected_spans(v)):
                        out_dict[new_k] = scrubber.scrub_text(v, decode_b64=True)
                    else:
                        out_dict[new_k] = "[NAME]"
                    counters["ids"] += 1
                elif role == "PATIENT_NAME" or (role == "NAME_GENERIC" and parent_key.lower() in ("patient", "patients", "beneficiary", "subject")):
                    if psn and not psn_state["injected"]:
                        out_dict[new_k] = psn
                        psn_state["injected"] = True
                    else:
                        out_dict[new_k] = psn if (psn and parent_key.lower() == "patient") else "[NAME]"
                    counters["ids"] += 1
                elif role == "RELATIVE_NAME":
                    out_dict[new_k] = "[RELATIVE]"
                    counters["ids"] += 1
                elif role == "PHONE":
                    out_dict[new_k] = "[PHONE]"
                    counters["ids"] += 1
                elif role == "EMAIL":
                    out_dict[new_k] = "[EMAIL]"
                    counters["ids"] += 1
                elif role == "ABHA_ADDRESS":
                    out_dict[new_k] = "[ABHA_ADDR]"
                    counters["ids"] += 1
                elif role == "ABHA_NUMBER":
                    out_dict[new_k] = "[ABHA]"
                    counters["ids"] += 1
                elif role == "AADHAAR":
                    out_dict[new_k] = "[AADHAAR]"
                    counters["ids"] += 1
                elif role == "PAN":
                    out_dict[new_k] = "[PAN]"
                    counters["ids"] += 1
                elif role == "INSURANCE_ID":
                    out_dict[new_k] = "[INSURANCE_ID]"
                    counters["ids"] += 1
                elif role == "DOB":
                    out_dict[new_k] = "[DOB]"
                    counters["ids"] += 1
                    counters["gen"] += 1
                elif role == "AGE":
                    m = re.search(r"\d+", fold_digits(sval))
                    if m:
                        out_dict[new_k] = format_age_band(int(m.group(0)), width=width, elderly_cap=cap)
                        counters["gen"] += 1
                    else:
                        out_dict[new_k] = v
                elif role == "AGE_SEX":
                    m = re.search(r"(\d+)\s*/\s*([MF])", fold_digits(sval), re.I)
                    if m:
                        out_dict[new_k] = f"{format_age_band(int(m.group(1)), width=width, elderly_cap=cap)}/{m.group(2).upper()}"
                        counters["gen"] += 1
                    else:
                        out_dict[new_k] = v
                elif role == "VILLAGE":
                    out_dict[new_k] = "[VILLAGE]"
                    counters["ids"] += 1
                    counters["gen"] += 1
                elif role == "TEHSIL":
                    out_dict[new_k] = "[TEHSIL]"
                    counters["gen"] += 1
                elif role == "PIN":
                    out_dict[new_k] = "[PIN]"
                    counters["ids"] += 1
                    counters["gen"] += 1
                elif role == "DISTRICT":
                    if keep_dist:
                        out_dict[new_k] = v
                    else:
                        out_dict[new_k] = "[REGION]"
                        counters["gen"] += 1
                elif role == "DATE":
                    d, tag = parse_date_hint(sval)
                    if d and shift != 0:
                        out_dict[new_k] = format_shifted_date(d + dt.timedelta(days=shift), sval, tag)
                        counters["gen"] += 1
                    else:
                        out_dict[new_k] = v
                else:
                    # Handle values inside name/patient index dicts where the value itself is an MRN
                    if (parent_role == "PATIENT_NAME" or parent_key.lower().startswith("by_")) and _MRN_CODE_RE.fullmatch(sval):
                        val_psn = mrn_to_psn.get(normalize_mrn(sval))
                        out_dict[new_k] = val_psn if val_psn else "[MRN]"
                        counters["ids"] += 1
                    else:
                        out_dict[new_k] = scrubber.scrub_text(v, decode_b64=True)
            else:
                out_dict[new_k] = v
        return out_dict

    return node


def render_json_or_fhir(
    ingested: IngestedFile,
    out_rel: str,
    ev_index_by_key: dict[tuple[str, str], int],
    linkage: LinkageResult,
    plans: dict[int, ClusterPrivacyPlan],
    lexicon: DatasetLexicon,
    ner: ClassicalNameClassifier,
    mrn_to_psn: dict[str, str],
    name_to_psn: dict[str, str],
    secret: bytes,
    policy: dict[str, Any],
) -> tuple[str, list[dict[str, Any]], int, int]:
    """Sanitize JSON or FHIR R4 Bundle files preserving exact structure."""
    data = ingested.data
    is_clean = ingested.rel_path.startswith("clean/")

    if ingested.kind == "fhir" and isinstance(data, dict):
        ev_idx = ev_index_by_key.get((ingested.rel_path, "doc"))
        cid = linkage.record_to_cluster.get(ev_idx) if ev_idx is not None else None
        psn = linkage.pseudonyms.get(cid) if cid is not None else None
        shift = linkage.date_shifts.get(cid, 0) if cid is not None else 0
        plan = plans.get(cid) if cid is not None else None
        scrubber = _make_scrubber(lexicon, ner, psn, shift, False, plan, policy)

        age_band_str = None
        age_val: int | None = None
        ref_date = dt.date(2026, 1, 1)
        if isinstance(data.get("timestamp"), str):
            d_ts, _ = parse_date_hint(data["timestamp"][:10])
            if d_ts:
                ref_date = d_ts
        for ent in data.get("entry") or []:
            r = ent.get("resource") if isinstance(ent, dict) else None
            if isinstance(r, dict) and r.get("resourceType") == "Composition" and isinstance(r.get("date"), str):
                d_c, _ = parse_date_hint(r["date"][:10])
                if d_c:
                    ref_date = d_c
                    break
        for ent in data.get("entry") or []:
            r = ent.get("resource") if isinstance(ent, dict) else None
            if isinstance(r, dict) and r.get("resourceType") == "Patient" and isinstance(r.get("birthDate"), str):
                d_dob, _ = parse_date_hint(r["birthDate"][:10])
                if d_dob:
                    calc_age = ref_date.year - d_dob.year - ((ref_date.month, ref_date.day) < (d_dob.month, d_dob.day))
                    if 0 <= calc_age <= 120:
                        age_val = calc_age
                break
        if age_val is None and cid is not None and linkage.clusters[cid].ages:
            age_val = max(linkage.clusters[cid].ages)
        if age_val is not None:
            w = plan.age_band_width if plan else int(policy.get("age_band_years", 5))
            cap = plan.elderly_cap if plan else int(policy.get("elderly_cap_age", 80))
            age_band_str = format_age_band(age_val, width=w, elderly_cap=cap)

        cleaned = sanitize_fhir_bundle(
            data,
            scrubber=scrubber,
            pseudonym=psn,
            shift_days=shift,
            age_band_str=age_band_str,
            keep_district=plan.keep_district if plan else False,
        )
        rec = {"file": f"sanitized/{out_rel}", "loc": "doc", "patient": psn}
        if psn:
            rec["status"] = "generalized"
        return (
            json.dumps(cleaned, ensure_ascii=False, indent=2) + "\n",
            [rec],
            scrubber.identifiers_detected + (5 if psn else 0),
            1 if psn else 0,
        )

    if is_clean:
        return (
            json.dumps(data, ensure_ascii=False, indent=2) + "\n",
            [{"file": f"sanitized/{out_rel}", "loc": "doc", "patient": None}],
            0,
            0,
        )

    is_doc, rec_lists = classify_json_structure(data)

    records_out: list[dict[str, Any]] = []
    total_ids = 0
    total_gen = 0

    if is_doc:
        ev_idx = ev_index_by_key.get((ingested.rel_path, "doc"))
        cid = linkage.record_to_cluster.get(ev_idx) if ev_idx is not None else None
        psn = linkage.pseudonyms.get(cid) if cid is not None else None
        shift = linkage.date_shifts.get(cid, 0) if cid is not None else 0
        plan = plans.get(cid) if cid is not None else None
        scrubber = _make_scrubber(lexicon, ner, psn, shift, False, plan, policy)
        psn_state = {"injected": False}
        counters = {"ids": 0, "gen": 0}
        cleaned = _scrub_json_node(data, "", scrubber, psn, shift, plan, mrn_to_psn, name_to_psn, secret, policy, psn_state, counters)
        total_ids = counters["ids"] + scrubber.identifiers_detected
        total_gen = 1 if counters["gen"] > 0 else 0
        rec: dict[str, Any] = {"file": f"sanitized/{out_rel}", "loc": "doc", "patient": psn}
        if total_gen:
            rec["status"] = "generalized"
        records_out.append(rec)
        return json.dumps(cleaned, ensure_ascii=False, indent=2) + "\n", records_out, total_ids, total_gen

    # Multi-record JSON (e.g. _export_meta + visits[], export + results[], patients[])
    assert isinstance(data, dict)
    out_obj: dict[str, Any] = {}
    list_keys = {k for k, _ in rec_lists}
    for k, v in data.items():
        if k not in list_keys:
            base_scrubber = _make_scrubber(lexicon, ner, None, 0, False, None, policy)
            psn_state = {"injected": False}
            counters = {"ids": 0, "gen": 0}
            out_obj[k] = _scrub_json_node(v, k, base_scrubber, None, 0, None, mrn_to_psn, name_to_psn, secret, policy, psn_state, counters)
            total_ids += counters["ids"] + base_scrubber.identifiers_detected
        else:
            ptr_key = k.replace("~", "~0").replace("/", "~1")
            cleaned_items = []
            for idx, item in enumerate(v):
                loc = f"/{ptr_key}/{idx}"
                ev_idx = ev_index_by_key.get((ingested.rel_path, loc))
                cid = linkage.record_to_cluster.get(ev_idx) if ev_idx is not None else None
                psn = linkage.pseudonyms.get(cid) if cid is not None else None
                shift = linkage.date_shifts.get(cid, 0) if cid is not None else 0
                plan = plans.get(cid) if cid is not None else None
                scrubber = _make_scrubber(lexicon, ner, psn, shift, False, plan, policy)
                psn_state = {"injected": False}
                counters = {"ids": 0, "gen": 0}
                cleaned_item = _scrub_json_node(item, k, scrubber, psn, shift, plan, mrn_to_psn, name_to_psn, secret, policy, psn_state, counters)
                if psn and not psn_state["injected"] and isinstance(cleaned_item, dict):
                    # Ensure pseudonym is inside item
                    for fk in ("patient_ref", "uhid", "patient_name", "name"):
                        if fk in cleaned_item and isinstance(cleaned_item[fk], str):
                            cleaned_item[fk] = psn
                            break
                    else:
                        cleaned_item["patient_ref"] = psn
                cleaned_items.append(cleaned_item)
                total_ids += counters["ids"] + scrubber.identifiers_detected
                rec_g = 1 if counters["gen"] > 0 else 0
                total_gen += rec_g
                rec_entry: dict[str, Any] = {"file": f"sanitized/{out_rel}", "loc": loc, "patient": psn}
                if rec_g:
                    rec_entry["status"] = "generalized"
                records_out.append(rec_entry)
            out_obj[k] = cleaned_items

    return json.dumps(out_obj, ensure_ascii=False, indent=2) + "\n", records_out, total_ids, total_gen


def render_text(
    ingested: IngestedFile,
    out_rel: str,
    ev_index_by_key: dict[tuple[str, str], int],
    linkage: LinkageResult,
    plans: dict[int, ClusterPrivacyPlan],
    lexicon: DatasetLexicon,
    ner: ClassicalNameClassifier,
    policy: dict[str, Any],
    file_mdy_hint: bool | None = None,
) -> tuple[str, list[dict[str, Any]], int, int]:
    """Sanitize free-text clinical notes, prescriptions, discharge summaries, and WhatsApp forwards."""
    text = ingested.text or ""
    is_clean = ingested.rel_path.startswith("clean/")
    ev_idx = ev_index_by_key.get((ingested.rel_path, "doc"))
    cid = linkage.record_to_cluster.get(ev_idx) if ev_idx is not None else None
    psn = linkage.pseudonyms.get(cid) if cid is not None else None
    shift = linkage.date_shifts.get(cid, 0) if cid is not None else 0
    plan = plans.get(cid) if cid is not None else None
    if file_mdy_hint is not None:
        mdy_hint = file_mdy_hint
    else:
        mdy_hint = detect_mdy_preference(text.splitlines())

    scrubber = _make_scrubber(lexicon, ner, psn, shift, mdy_hint, plan, policy)
    cleaned = scrubber.scrub_text(text, decode_b64=True, is_clean_doc=is_clean)

    # Guarantee pseudonym appears inside text if linked in records.jsonl
    if psn and psn not in cleaned:
        cleaned = f"Patient: {psn}\n" + cleaned

    rec: dict[str, Any] = {"file": f"sanitized/{out_rel}", "loc": "doc", "patient": psn}
    gen = 1 if (psn and not is_clean) else 0
    if gen:
        rec["status"] = "generalized"
    return cleaned, [rec], scrubber.identifiers_detected, gen
