"""FHIR R4 Document Bundle sanitizer preserving valid R4 schema, references, and clinical resources."""
from __future__ import annotations

import copy
import datetime as dt
from typing import Any

from .detect import TextScrubber, parse_date_hint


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

    for entry in out.get("entry") or []:
        if not isinstance(entry, dict):
            continue
        res = entry.get("resource")
        if not isinstance(res, dict):
            continue
        rt = res.get("resourceType")

        if rt == "Composition":
            if isinstance(res.get("date"), str):
                res["date"] = _shift_fhir_datetime(res["date"], shift_days)
            subj = res.get("subject")
            if isinstance(subj, dict) and "display" in subj:
                subj["display"] = pid_label

        elif rt == "Patient":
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

        elif rt == "Encounter":
            if isinstance(res.get("identifier"), list):
                for ident in res["identifier"]:
                    if isinstance(ident, dict) and "value" in ident:
                        ident["value"] = pid_label
            period = res.get("period")
            if isinstance(period, dict):
                for pk in ("start", "end"):
                    if isinstance(period.get(pk), str):
                        period[pk] = _shift_fhir_datetime(period[pk], shift_days)

        elif rt == "Condition":
            if isinstance(res.get("recordedDate"), str):
                res["recordedDate"] = _shift_fhir_datetime(res["recordedDate"], shift_days)

        elif rt == "Observation":
            if isinstance(res.get("effectiveDateTime"), str):
                res["effectiveDateTime"] = _shift_fhir_datetime(res["effectiveDateTime"], shift_days)

        elif rt == "MedicationRequest":
            if isinstance(res.get("authoredOn"), str):
                res["authoredOn"] = _shift_fhir_datetime(res["authoredOn"], shift_days)

        elif rt == "Procedure":
            if isinstance(res.get("performedDateTime"), str):
                res["performedDateTime"] = _shift_fhir_datetime(res["performedDateTime"], shift_days)

        elif rt == "DocumentReference":
            if isinstance(res.get("date"), str):
                res["date"] = _shift_fhir_datetime(res["date"], shift_days)
            for content_item in res.get("content") or []:
                att = content_item.get("attachment") if isinstance(content_item, dict) else None
                if isinstance(att, dict) and isinstance(att.get("data"), str):
                    att["data"] = scrubber.scrub_base64_in_text(att["data"])

        # Practitioner, Organization, and any unexpected narrative text: keep clinical resources intact,
        # only scrub any accidental unmasked identifiers in unexpected text fields if not Practitioner/Org
        if rt not in ("Practitioner", "Organization", "Patient", "Condition", "Observation", "MedicationRequest", "Procedure", "Encounter", "Composition", "DocumentReference"):
            for k, v in list(res.items()):
                if isinstance(v, str) and k not in ("resourceType", "id", "status"):
                    res[k] = scrubber.scrub_text(v, decode_b64=True)

    return out
