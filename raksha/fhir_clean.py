"""FHIR R4 Document Bundle sanitizer preserving valid R4 schema, references, and clinical resources."""
from __future__ import annotations

import base64
import binascii
import copy
import datetime as dt
import re
from typing import Any

from .detect import TextScrubber, parse_date_hint


def _scrub_xhtml_div(div: str, scrubber: TextScrubber) -> str:
    """Scrub human-readable text inside XHTML <div>...</div> without altering XML tags or attributes."""
    if not div:
        return div
    if "<" not in div:
        return scrubber.scrub_text(div, decode_b64=True)
    return re.sub(
        r">([^<]+)<",
        lambda m: f">{scrubber.scrub_text(m.group(1), decode_b64=True)}<",
        div,
    )


def _scrub_attachment_b64(b64_str: str, scrubber: TextScrubber) -> str:
    """Decode any-length UTF-8 base64 attachment payload, scrub PII, and re-encode."""
    if not b64_str or not b64_str.strip():
        return b64_str
    tok = b64_str.strip()
    try:
        raw = base64.b64decode(tok + "=" * (-len(tok) % 4), validate=False)
        decoded = raw.decode("utf-8", errors="strict")
    except (binascii.Error, UnicodeDecodeError, ValueError):
        return scrubber.scrub_base64_in_text(b64_str)
    if not decoded or sum(ch.isprintable() or ch in "\r\n\t" for ch in decoded) / len(decoded) < 0.85:
        return b64_str
    cleaned = scrubber.scrub_text(decoded, decode_b64=False, decode_hex=True)
    if cleaned == decoded:
        return b64_str
    return base64.b64encode(cleaned.encode("utf-8")).decode("ascii")


def _scrub_sections(sections: Any, scrubber: TextScrubber) -> None:
    if not isinstance(sections, list):
        return
    for sec in sections:
        if not isinstance(sec, dict):
            continue
        if isinstance(sec.get("title"), str):
            sec["title"] = scrubber.scrub_text(sec["title"], decode_b64=True)
        txt = sec.get("text")
        if isinstance(txt, dict) and isinstance(txt.get("div"), str):
            txt["div"] = _scrub_xhtml_div(txt["div"], scrubber)
        if "section" in sec:
            _scrub_sections(sec["section"], scrubber)


def _scrub_notes_and_narrative(res: dict[str, Any], scrubber: TextScrubber, pid_label: str) -> None:
    """Scrub narrative .text.div, .note[], subject/patient display, and free-text fields on clinical resources."""
    for ref_key in ("subject", "patient", "beneficiary"):
        ref_obj = res.get(ref_key)
        if isinstance(ref_obj, dict) and "display" in ref_obj:
            ref_obj["display"] = pid_label
    txt = res.get("text")
    if isinstance(txt, dict) and isinstance(txt.get("div"), str):
        txt["div"] = _scrub_xhtml_div(txt["div"], scrubber)
    notes = res.get("note")
    if isinstance(notes, list):
        for note in notes:
            if not isinstance(note, dict):
                continue
            if isinstance(note.get("text"), str):
                note["text"] = scrubber.scrub_text(note["text"], decode_b64=True)
            if isinstance(note.get("authorString"), str):
                note["authorString"] = scrubber.scrub_text(note["authorString"], decode_b64=True)
    for fk in ("description", "comment", "summary", "conclusion"):
        if isinstance(res.get(fk), str):
            res[fk] = scrubber.scrub_text(res[fk], decode_b64=True)


def _shift_fhir_datetime(val: str, shift_days: int) -> str:
    """Shift an ISO date/dateTime/instant string while keeping valid FHIR R4 syntax."""
    if not val or shift_days == 0:
        return val
    # Handle YYYY-MM-DDTHH:MM:SS+HH:MM or Z or YYYY-MM-DD
    if len(val) >= 10 and val[4] == "-" and val[7] == "-":
        d, _ = parse_date_hint(val[:10])
        if d:
            shifted = (d + dt.timedelta(days=shift_days)).isoformat()
            return shifted + val[10:]
    return val


def sanitize_fhir_bundle(
    bundle: dict[str, Any],
    scrubber: TextScrubber,
    pseudonym: str | None,
    shift_days: int,
    age_band_str: str | None,
    keep_district: bool,
) -> dict[str, Any]:
    """Sanitize a FHIR R4 Bundle in-place copy, guaranteeing all urn:uuid references remain valid."""
    out = copy.deepcopy(bundle)
    pid_label = pseudonym or "[PATIENT]"

    # Bundle-level metadata & timestamp
    if isinstance(out.get("timestamp"), str):
        out["timestamp"] = _shift_fhir_datetime(out["timestamp"], shift_days)
    meta = out.get("meta")
    if isinstance(meta, dict):
        if isinstance(meta.get("lastUpdated"), str):
            meta["lastUpdated"] = _shift_fhir_datetime(meta["lastUpdated"], shift_days)
        if isinstance(meta.get("source"), str):
            meta["source"] = f"#{pid_label}"

    patient_refs: set[str] = set()
    for entry in out.get("entry") or []:
        if not isinstance(entry, dict):
            continue
        res = entry.get("resource")
        if isinstance(res, dict) and res.get("resourceType") == "Patient":
            if isinstance(entry.get("fullUrl"), str):
                patient_refs.add(entry["fullUrl"])
            if isinstance(res.get("id"), str):
                patient_refs.add(f"Patient/{res['id']}")

    for entry in out.get("entry") or []:
        if not isinstance(entry, dict):
            continue
        res = entry.get("resource")
        if not isinstance(res, dict):
            continue
        rt = res.get("resourceType")

        if rt == "Patient":
            gender = str(res.get("gender") or "unknown")
            age_part = f"{age_band_str} yrs, " if age_band_str else ""
            res["text"] = {
                "status": "generated",
                "div": f'<div xmlns="http://www.w3.org/1999/xhtml">{pid_label}, {age_part}{gender}</div>',
            }
            # Replace identifiers while preserving structure
            if isinstance(res.get("identifier"), list):
                for ident in res["identifier"]:
                    if not isinstance(ident, dict):
                        continue
                    sys_u = str(ident.get("system") or "").lower()
                    if "abdm" in sys_u or "healthid" in sys_u:
                        ident["value"] = "[ABHA]"
                    else:
                        ident["value"] = pid_label
            # Replace name safely (valid HumanName)
            res["name"] = [{"text": pid_label}]
            # Scrub telecom keeping ContactPoint shape
            if isinstance(res.get("telecom"), list):
                for tc in res["telecom"]:
                    if isinstance(tc, dict):
                        sys_t = tc.get("system")
                        tc["value"] = "[EMAIL]" if sys_t == "email" else "[PHONE]"
            # Omit birthDate rather than breaking FHIR date syntax or leaking birth year
            res.pop("birthDate", None)
            # Generalize address
            if isinstance(res.get("address"), list):
                for addr in res["address"]:
                    if not isinstance(addr, dict):
                        continue
                    if "line" in addr:
                        addr["line"] = ["[ADDRESS]"]
                    if "city" in addr:
                        addr["city"] = "[VILLAGE]"
                    if "postalCode" in addr:
                        addr["postalCode"] = "[PIN]"
                    if not keep_district and "district" in addr:
                        addr["district"] = "[REGION]"
            # Scrub contacts / relatives
            if isinstance(res.get("contact"), list):
                for contact in res["contact"]:
                    if isinstance(contact, dict) and isinstance(contact.get("name"), dict):
                        contact["name"] = {"text": "[RELATIVE]"}
            # Scrub personal-name extensions (e.g. mothers-name)
            if isinstance(res.get("extension"), list):
                for ext in res["extension"]:
                    if isinstance(ext, dict) and "valueString" in ext:
                        ext["valueString"] = "[RELATIVE]"
            continue

        if rt in ("Practitioner", "Organization"):
            continue

        _scrub_notes_and_narrative(res, scrubber, pid_label)
        for ref_key in ("asserter", "recorder"):
            ref_obj = res.get(ref_key)
            if isinstance(ref_obj, dict) and ref_obj.get("reference") in patient_refs and "display" in ref_obj:
                ref_obj["display"] = pid_label
        if isinstance(res.get("author"), list):
            for auth in res["author"]:
                if isinstance(auth, dict) and auth.get("reference") in patient_refs and "display" in auth:
                    auth["display"] = pid_label

        for dk in (
            "date", "recordedDate", "effectiveDateTime", "authoredOn",
            "performedDateTime", "issued", "onsetDateTime", "abatementDateTime",
            "assertedDate", "lastOccurrence",
        ):
            if isinstance(res.get(dk), str):
                res[dk] = _shift_fhir_datetime(res[dk], shift_days)
        period = res.get("period")
        if isinstance(period, dict):
            for pk in ("start", "end"):
                if isinstance(period.get(pk), str):
                    period[pk] = _shift_fhir_datetime(period[pk], shift_days)

        if rt == "Composition":
            if isinstance(res.get("title"), str):
                res["title"] = scrubber.scrub_text(res["title"], decode_b64=True)
            _scrub_sections(res.get("section"), scrubber)

        elif rt == "Encounter":
            if isinstance(res.get("identifier"), list):
                for ident in res["identifier"]:
                    if isinstance(ident, dict) and "value" in ident:
                        ident["value"] = pid_label

        elif rt == "DocumentReference":
            for content_item in res.get("content") or []:
                att = content_item.get("attachment") if isinstance(content_item, dict) else None
                if isinstance(att, dict) and isinstance(att.get("data"), str):
                    att["data"] = _scrub_attachment_b64(att["data"], scrubber)

        elif rt == "DiagnosticReport":
            for att in res.get("presentedForm") or []:
                if isinstance(att, dict) and isinstance(att.get("data"), str):
                    att["data"] = _scrub_attachment_b64(att["data"], scrubber)

        # Any unexpected resource type: scrub unknown top-level narrative fields safely
        if rt not in ("Condition", "Observation", "MedicationRequest", "Procedure", "Encounter", "Composition", "DocumentReference", "DiagnosticReport", "AllergyIntolerance"):
            for k, v in list(res.items()):
                if isinstance(v, str) and k not in ("resourceType", "id", "status"):
                    res[k] = scrubber.scrub_text(v, decode_b64=True)

    return out
