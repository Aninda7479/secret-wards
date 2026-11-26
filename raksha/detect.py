"""Multilingual (English, Devanagari, Hinglish) and multi-channel PII detection & extraction."""
from __future__ import annotations

import base64
import binascii
import datetime as dt
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .context import (
    CLINICAL_AND_COMMON_WORDS,
    _FACILITY_DEVA_RE,
    _FACILITY_RE,
    find_protected_spans,
    overlaps_protected,
)
from .ingest import IngestedFile
from .ner_model import ClassicalNameClassifier
from .scripts import (
    canonicalize_name_tokens,
    fold_digits,
    has_devanagari,
    name_phonetic_signature,
    normalize_for_match,
    phonetic_key,
    transliterate_to_latin,
)

# --------------------------------------------------------------------------- compiled patterns
# Keep patterns free of catastrophic backtracking and work on digit-folded strings of equal length

_ABHA_NUM_RE = re.compile(r"(?<!\d)(?:\d{2}[-\s]\d{4}[-\s]\d{4}[-\s]\d{4}|91\d{12})(?!\d)")
_ABHA_ANCHORED_RE = re.compile(r"(?:ABHA|Health\s*ID)\s*(?:No\.?)?\s*[:#\-]?\s*(\d{2}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4})\b", re.IGNORECASE)
_ABHA_ADDR_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@(?:abdm|ndhm|sbx)\b", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
_INSURANCE_RE = re.compile(
    r"\b(?:PMJAY[-/][A-Z]{2}[-/]\d{6,14}|POL[-/]\d{2,4}[-/]\d{6,12}|"
    r"(?:TPA|CGHS|ESIC|INS)[-/][A-Z0-9-]{5,18})\b",
    re.IGNORECASE,
)
_AADHAAR_MASKED_RE = re.compile(r"\b[X*]{4}[-\s]?[X*]{4}[-\s]?\d{4}\b", re.IGNORECASE)
_AADHAAR_RE = re.compile(r"(?<!\d)\d{4}[-\s]?\d{4}[-\s]?\d{4}(?!\d)")

_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+?91[\s.-]?|0)?[6-9]\d{4}[\s.-]?\d{5}(?!\d)"
    r"|(?<!\d)(?:\+?91[\s.-]?|0)?[6-9]\d{2}[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)"
    r"|(?<!\d)[6-9]\d[X*]{4,6}\d{2,4}(?!\d)",
    re.IGNORECASE,
)

# MRN / UHID / IPD / Reg formats (generic medical keywords + unseen uppercase hospital-prefix codes)
_MRN_CODE_RE = re.compile(
    r"(?<![A-Za-z0-9-])(?:"
    r"(?i:UHID|IPD|MRN|ADM|PAT|CR|REG|EMR)[-#/]?(?:\d{2,4}[-/])*\d{3,10}"
    r"|(?i:IP)[-/]\d{2}[-/]\d{4,8}"
    r"|(?!(?:BL|OPD|POL|INS|TPA|CGHS|ESIC|PMJAY|ICD|LOINC|SNOMED)[-#/])"
    r"(?:[A-Z]{2,5}(?:[-/]\d{2,4})?[-/]\d{5,10}"
    r"|[A-Z]{2,5}#\d{4,10}"
    r"|[A-Z]{2,5}(?:19|20)\d{2}[-/]\d{4,10}"
    r"|[A-Z]{2,5}[-/]\d{2,4}[-/]\d{4,10})"
    r")\b",
)
_MRN_ANCHORED_RE = re.compile(
    r"(?:UHID|MRN|IPD(?:\s*No\.?)?|Reg(?:\.?\s*No\.?)?|Patient\s*(?:ID|Ref)|"
    r"पंजीकरण\s*सं\.?|आईपीडी\s*सं\.?)\s*[:#\-]?\s*([A-Z0-9][A-Z0-9/#-]{3,22})",
    re.IGNORECASE,
)

# Dates & DOBs
_MONTHS_PATTERN = (
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec)"
)
_DOB_ANCHORED_RE = re.compile(
    rf"(?:DOB|D\.O\.B\.?|Birth\s*Date|Date\s*of\s*Birth|Janm\s*Tithi|जन्म\s*तिथि)[ \t]*[:\-]?[ \t]*"
    rf"(\d{{1,4}}[-/.]\d{{1,2}}[-/.]\d{{2,4}}"
    rf"|\d{{1,2}}[ \t/-]+{_MONTHS_PATTERN}[ \t/-]+\d{{2,4}}"
    rf"|{_MONTHS_PATTERN}\.?[ \t]+\d{{1,2}}(?:st|nd|rd|th)?,?[ \t]+\d{{4}})",
    re.IGNORECASE,
)
_DATE_TOKEN_RE = re.compile(
    rf"\b\d{{4}}(?P<_sep1>[-/])\d{{1,2}}(?P=_sep1)\d{{1,2}}(?:T\d{{2}}:\d{{2}}:\d{{2}}(?:[+-]\d{{2}}:\d{{2}}|Z)?)?\b"
    rf"|\b\d{{1,2}}(?P<_sep2>[-/.])\d{{1,2}}(?P=_sep2)\d{{2,4}}\b"
    rf"|\b\d{{1,2}}[ \t/-]+{_MONTHS_PATTERN}\b(?:[ \t/-]+\d{{2,4}}\b)?"
    rf"|\b{_MONTHS_PATTERN}\.?[ \t]+\d{{1,2}}(?:st|nd|rd|th)?,?[ \t]+\d{{4}}\b",
    re.IGNORECASE,
)

# Ages & Age/Sex
_AGE_SEX_TEXT_RE = re.compile(
    r"(?:Age(?:\s*/\s*Sex)?|आयु|Umar)\s*[:\-]?\s*(\d{1,3})\s*(?:Yrs?|Y|years?|वर्ष)?(?:\s*/\s*([MF]|महिला|पुरुष|Male|Female))?"
    r"|\b(\d{1,3})\s*(?:Yrs?|Y)\s*/\s*([MF])\b",
    re.IGNORECASE,
)

# Address elements (Latin & Devanagari)
_HOUSE_RE = re.compile(
    r"(?:\b(?:H\.?\s*No\.?|House(?:\s*No\.?)?|Makan(?:\s*No\.?)?|Flat(?:\s*No\.?)?|Plot(?:\s*No\.?)?|Room(?:\s*No\.?)?|Door(?:\s*No\.?)?)|मकान\s*नं\.?|घर\s*नं\.?)\s*[:#\-]?\s*\d+[A-Za-z0-9/-]*",
    re.IGNORECASE,
)
_MOHALLA_LATIN_RE = re.compile(
    r"\b(?:Mohalla|Colony|Nagar|Basti|Tola)\s+[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){0,3}"
    r"|\b[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){0,2}\s+(?:Nagar|Colony|Vihar|Enclave|Basti)\b"
    r"|\bMohalla\s+[A-Za-z]+(?:\s+[A-Za-z]+){0,3}",
    re.IGNORECASE,
)
_MOHALLA_DEVA_RE = re.compile(
    r"मोहल्ला[ \t]+[\u0900-\u097f]+(?:[ \t]+[\u0900-\u097f]+){0,3}",
)
_ADDR_WARD_RE = re.compile(r"\bWard\s+\d+\b", re.IGNORECASE)
_LANDMARK_LATIN_RE = re.compile(
    r"\b(?:near|opp\.?|opposite|behind|beside)\s+[A-Z][a-zA-Z0-9.'-]*(?:\s+[A-Z][a-zA-Z0-9.'-]*){0,4}",
    re.IGNORECASE,
)
_LANDMARK_DEVA_RE = re.compile(
    r"[\u0900-\u097f]+(?:\s+[\u0900-\u097f]+){0,3}\s+के\s+(?:पास|पीछे|सामने|नज़दीक)",
)
_VILLAGE_LATIN_RE = re.compile(
    r"\b(?:Vill\.|(?:Village|Vill|Gram)\b)\s*[:\-]?\s*([A-Z][a-zA-Z]+(?:\s+(?:Kalan|Khurd|Buzurg|[A-Z][a-zA-Z]+)){0,2})",
    re.IGNORECASE,
)
_ADDR_LOC_TAIL_RE = re.compile(
    r"(?im)^[ \t]*(?:Address|पता)\s*:\s*[^,\n]+,\s*([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){0,2})\s*,\s*(?:Tehsil|Taluka|Distt?\.?|District)\b",
)
_VILLAGE_DEVA_RE = re.compile(
    r"(?:ग्राम|गाँव|गांव)[ \t]*[:\-]?[ \t]*([\u0900-\u097f]+(?:[ \t]+[\u0900-\u097f]+){0,2})",
)
_TEHSIL_LATIN_RE = re.compile(
    r"\b(?:Tehsil|Taluka|Block)[ \t]*[:\-]?[ \t]*[A-Z][a-zA-Z]+(?:[ \t]+[A-Z][a-zA-Z]+){0,2}",
    re.IGNORECASE,
)
_TEHSIL_DEVA_RE = re.compile(
    r"तहसील[ \t]*[:\-]?[ \t]*[\u0900-\u097f]+(?:[ \t]+[\u0900-\u097f]+){0,2}",
)
_PIN_RE = re.compile(r"(?<!\d)[1-8]\d{5}(?!\d)")

# Name & Relative context anchors (use horizontal whitespace [ \t]+ so names never span across lines)
_LATIN_WORD = r"(?!(?:C|S|D|W)/[Oo]\b)(?:[A-Z][A-Za-z]{2,}\d+[A-Za-z0-9.'-]*|[A-Z][A-Za-z.'-]*)"
_LATIN_NAME_SEQ = rf"{_LATIN_WORD}(?:[ \t]+{_LATIN_WORD}){{0,3}}"
_DEVA_NAME_SEQ = r"[\u0900-\u097f]+(?:[ \t]+[\u0900-\u097f]+){0,3}"

_PATIENT_LABEL_LATIN_RE = re.compile(
    rf"(?:(?:Patient(?:'s)?\s*Name|Pt\.?\s*Name|Full\s*Name|(?<![A-Za-z])Name|Report\s+of|"
    rf"OPD\s+note\s+for|Note\s+for|Referral)\s*[:\-]?|\bPatient\s*[:\-])[ \t]*"
    rf"({_LATIN_NAME_SEQ})",
    re.IGNORECASE,
)
# Caller / witness / ticket-raiser mentions: redacted in Pass 2, never treated as patient linkage identity
_MENTION_LABEL_LATIN_RE = re.compile(
    rf"(?:called\s+by|witnessed\s+by|raised\s+by|reported\s+by|forwarded\s+by)\s*[:\-]?\s*"
    rf"({_LATIN_NAME_SEQ})",
    re.IGNORECASE,
)
_VISITOR_LINE_RE = re.compile(
    r"(?im)^\d{1,2}:\d{2}\s*-\s*([A-Z][A-Za-z.'-]+(?:[ \t]+[A-Z][A-Za-z.'-]+){0,3})\s*\(\s*(?:attendant|visitor|relative)",
)
_PATIENT_LABEL_DEVA_RE = re.compile(
    rf"(?:(?:मरीज़\s*का\s*नाम|मरीज\s*का\s*नाम|रोगी\s*का\s*नाम|(?<!का\s)नाम)\s*[:\-]?|(?:मरीज़|मरीज|रोगी)\s*[:\-])[ \t]*({_DEVA_NAME_SEQ})",
)
_RELATIVE_LABEL_LATIN_RE = re.compile(
    rf"(?:\b(?:(?:Attendant|Guardian|Relative)(?:\s*Name)?\s+)?(?:S/o|D/o|W/o|C/O|S\.o\.|D\.o\.|W\.o\.)|"
    rf"\b(?:Attendant(?:\s*Name)?|Guardian(?:\s*Name)?|"
    rf"Father(?:'s)?\s*Name|Mother(?:'s)?\s*Name|Husband(?:'s)?\s*Name|Relative(?:\s*Name)?))\s*[:\-]?\s*"
    rf"({_LATIN_NAME_SEQ})",
    re.IGNORECASE,
)
_RELATIVE_LABEL_DEVA_RE = re.compile(
    rf"(?:पिता\s*का\s*नाम|पति\s*का\s*नाम|माता\s*का\s*नाम|परिचर|अभिभावक|संरक्षक)\s*[:\-]?\s*({_DEVA_NAME_SEQ})"
    rf"|(?:पुत्र|पुत्री|पत्नी|पति)\s+({_DEVA_NAME_SEQ})",
)
_FRAG_REL_RE = re.compile(
    r"\b([A-Z][a-z]{2,20}(?:[ \t]+[A-Z][a-z]{2,20})?)[ \t]*,[ \t]*(S/o|D/o|W/o|C/o)[ \t]+([A-Z][a-z]{2,20}(?:[ \t]+[A-Z][a-z]{2,20})?)",
    re.IGNORECASE,
)
_WHATSAPP_SENDER_RE = re.compile(
    r"^\[\d{1,2}[/-]\d{1,2}[/-]\d{2,4}[^\]]*\][ \t]*([^:\n]{2,45}?):",
    re.MULTILINE,
)
_HONORIFIC_LATIN_RE = re.compile(
    r"\b([A-Z][a-zA-Z]{2,20}(?:[ \t]+[A-Z][a-zA-Z]{2,20})?)[ \t]+"
    r"(ji|sahab|saheb|saab|bhai|bhaiya|bhayya|didi|behenji|bahanji|amma|ammi|babu|babuji|chacha|chachi|mataji)\b",
    re.IGNORECASE,
)
_HONORIFIC_DEVA_RE = re.compile(
    r"([\u0900-\u097f]{2,20}(?:[ \t]+[\u0900-\u097f]{2,20})?)[ \t]+"
    r"(जी|साहब|भाई|भैया|दीदी|बहनजी|अम्मा|बाबू)",
)
_HINGLISH_SUBJ_RE = re.compile(
    r"(?:^|[.\n;\-][ \t]*)([A-Z][a-z]{2,20}(?:[ \t]+[A-Z][a-z]{2,20})?)[ \t]+(?:ka|ki|ke|ko|ne)[ \t]+"
    r"(?:BP|sugar|bukhar|tabiyat|condition|pulse|temp|weight|report|sample|discharge|ward|bed|attendant)\b",
)
_DEVA_SUBJ_RE = re.compile(
    r"(?:^|[।\n])[ \t]*([\u0900-\u097f]{2,20}(?:[ \t]+[\u0900-\u097f]{2,20})?)[ \t]+(?:को|की|का)[ \t]+"
    r"(?:\d+[ \t]*(?:दिन|हफ़्ते|सप्ताह|महीने)|बुखार|पेट|चक्कर|खांसी|बीपी|BP|रिपोर्ट|हालत|तबीयत)",
)
_POSSESSIVE_ATTENDANT_RE = re.compile(
    r"\bfrom\s+([A-Z][a-z]{2,20})'s\s+(?:attendant|relative|family)\b",
    re.IGNORECASE,
)
_AGE_SLASH_NAME_RE = re.compile(
    r"\b([A-Z][a-z]{2,20}(?:\s+[A-Z][a-z]{2,20})?)\s+\d{1,3}\s*(?:Y|Yrs|yrs)\s*/\s*[MF]\b",
)

_B64_RE = re.compile(r"[A-Za-z0-9+/]{24,}={0,2}")
_HEX_RE = re.compile(
    r"\b(?:(?=[0-9a-fA-F]*[a-fA-F])(?:[0-9a-fA-F]{2}){10,}|(?:3[0-9]|2[0bd-f]){10,24})\b"
)
_UNICODE_ESC_RE = re.compile(r"(?:\\u[0-9a-fA-F]{4})+")
_HEX_ESC_RE = re.compile(r"(?:\\x[0-9a-fA-F]{2}){4,}")
_PCT_ESC_RE = re.compile(r"(?:%[0-9a-fA-F]{2})+")
_HTML_ENTITY_RE = re.compile(r"&nbsp;|&#(\d+);|&#x([0-9a-fA-F]+);", re.IGNORECASE)
_HAS_OBFUSCATED_RE = re.compile(
    r"\\u[0-9a-fA-F]{4}|(?:\\x[0-9a-fA-F]{2}){4,}|%[0-9a-fA-F]{2}|&nbsp;|&#x?[0-9a-fA-F]+;|"
    r"[A-Za-z0-9+/]{24,}={0,2}|\b(?:(?=[0-9a-fA-F]*[a-fA-F])(?:[0-9a-fA-F]{2}){10,}|(?:3[0-9]|2[0bd-f]){10,24})\b|\u200b|\xa0"
)
_SAFE_SINGLE_PCT = frozenset({"%20", "%2B", "%2C", "%2D", "%2E", "%2F", "%3A", "%40"})


def _decode_obfuscated_inline(text: str) -> str:
    """Decode inline obfuscation layers (\\uXXXX, \\xXX, URL %XX, HTML numeric/&nbsp;, zero-width/NBSP)."""
    if not text:
        return text
    if "\u200b" in text or "\xa0" in text:
        text = text.replace("\u200b", "").replace("\xa0", " ")
    if "\\u" in text:
        def _u_repl(m: re.Match[str]) -> str:
            raw = m.group(0)
            try:
                dec = raw.encode("ascii").decode("unicode_escape")
            except UnicodeDecodeError:
                return raw
            if not dec or any((ord(c) < 32 and c not in "\r\n\t") or ord(c) in {34, 38, 39, 60, 62} for c in dec):
                return raw
            return dec

        text = _UNICODE_ESC_RE.sub(_u_repl, text)
    if "\\x" in text:
        def _x_repl(m: re.Match[str]) -> str:
            raw = m.group(0)
            try:
                dec = bytes.fromhex(raw.replace("\\x", "")).decode("utf-8", errors="strict")
            except ValueError:
                return raw
            if not dec or not all(ch.isprintable() or ch in "\r\n\t" for ch in dec):
                return raw
            return dec

        text = _HEX_ESC_RE.sub(_x_repl, text)
    if "%" in text:
        def _pct_repl(m: re.Match[str]) -> str:
            raw = m.group(0)
            if len(raw) == 3 and raw.upper() not in _SAFE_SINGLE_PCT:
                s, e = m.start(), m.end()
                left_a = s > 0 and text[s - 1].isalpha()
                right_a = e < len(text) and text[e].isalpha()
                if not (left_a or right_a):
                    return raw
            try:
                dec = bytes.fromhex(raw.replace("%", "")).decode("utf-8", errors="strict")
            except ValueError:
                return raw
            if not dec or not all(ch.isprintable() for ch in dec):
                return raw
            return dec

        text = _PCT_ESC_RE.sub(_pct_repl, text)
    if "&" in text:
        def _html_repl(m: re.Match[str]) -> str:
            tok = m.group(0)
            if tok.lower() == "&nbsp;":
                return " "
            num_s, hex_s = m.group(1), m.group(2)
            cp = int(num_s, 10) if num_s else int(hex_s, 16)
            if cp == 160:
                return " "
            if cp < 32 or cp > 0x10FFFF or cp in {34, 38, 39, 60, 62}:
                return tok
            ch = chr(cp)
            return ch if ch.isprintable() else tok

        text = _HTML_ENTITY_RE.sub(_html_repl, text)
    return text


def _extract_printable_payloads(text: str) -> str:
    """Return decoded inline/base64/hex printable segments for Pass-1 evidence extraction."""
    parts: list[str] = []
    inline = _decode_obfuscated_inline(text)
    if inline != text:
        parts.append(inline)
    for src in (text, inline):
        for m in _B64_RE.finditer(src):
            tok = m.group(0)
            try:
                raw = base64.b64decode(tok + "=" * (-len(tok) % 4), validate=False)
                dec = raw.decode("utf-8", errors="strict")
            except (binascii.Error, UnicodeDecodeError, ValueError):
                continue
            if dec and sum(ch.isprintable() or ch in "\r\n\t" for ch in dec) / len(dec) >= 0.90 and any(c.isalpha() for c in dec):
                parts.append(_decode_obfuscated_inline(dec))
        for m in _HEX_RE.finditer(src):
            tok = m.group(0)
            try:
                dec = bytes.fromhex(tok).decode("utf-8", errors="strict")
            except ValueError:
                continue
            if dec and all(ch.isprintable() or ch in "\r\n\t" for ch in dec) and any(c.isalpha() for c in dec):
                parts.append(_decode_obfuscated_inline(dec))
    return "\n".join(parts)


_MONTH_MAP = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9, "october": 10, "oct": 10,
    "november": 11, "nov": 11, "december": 12, "dec": 12,
}


def _clean_captured_name(raw: str) -> str:
    """Trim trailing labels/punctuation from a regex-captured name."""
    s = raw.strip(" \t\r\n,.;:-()")
    # Stop if another label starts inside captured group
    stop_rx = re.search(
        r"\b(?:Age|Sex|DOB|UHID|IPD|MRN|Reg|Mob|Mobile|Phone|Address|Ward|Bed|Tehsil|Distt|District|"
        r"PIN|S/o|D/o|W/o|C/O|referred|discharged|informed|for|with|and)\b|"
        r"(?:आयु|पता|पंजीकरण|आईपीडी|मोबाइल|तहसील|जिला|ग्राम)",
        s,
        re.IGNORECASE,
    )
    if stop_rx and stop_rx.start() > 0:
        s = s[:stop_rx.start()].strip(" \t\r\n,.;:-()")
    parts = s.split()
    while parts and normalize_for_match(parts[-1]).strip(".") in CLINICAL_AND_COMMON_WORDS:
        parts.pop()
    return " ".join(parts)


_FULL_MONTHS = frozenset({
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
})


def parse_date_hint(val: str, mdy_hint: bool = False) -> tuple[dt.date | None, str]:
    """Parse date string, returning (date_obj, format_tag)."""
    s = fold_digits(val.strip())
    m = re.match(r"^(\d{4})([-/])(\d{1,2})\2(\d{1,2})(?:T.*)?$", s)
    if m:
        y, sep, mon, day = int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))
        if not (1900 <= y <= 2099):
            return None, ""
        try:
            d = dt.date(y, mon, day)
            tag = "iso" if (sep == "-" and len(m.group(3)) == 2 and len(m.group(4)) == 2) else f"ymd:{sep}"
            return d, tag
        except ValueError:
            return None, ""
    m = re.match(r"^(\d{1,2})([-/.])(\d{1,2})\2(\d{2,4})$", s)
    if m:
        a, sep, b, y = int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))
        two_digit = len(m.group(4)) == 2
        if two_digit:
            y += 2000 if y <= 50 else 1900
        if a > 12:
            day, mon = a, b
            order = "dmy"
        elif b > 12:
            mon, day = a, b
            order = "mdy"
        elif mdy_hint:
            mon, day = a, b
            order = "mdy"
        else:
            day, mon = a, b
            order = "dmy"
        try:
            tag = f"{order}:{sep}:{'2' if two_digit else '4'}"
            return dt.date(y, mon, day), tag
        except ValueError:
            return None, ""
    m = re.match(r"^(\d{1,2})([ \t/-]+)([A-Za-z]+)(?:([ \t/-]+)(\d{2,4}))?$", s)
    if m and m.group(3).lower() in _MONTH_MAP:
        day = int(m.group(1))
        m_low = m.group(3).lower()
        mon = _MONTH_MAP[m_low]
        raw_sep = m.group(2).strip()
        sep = raw_sep[0] if raw_sep else " "
        style = "full" if m_low in _FULL_MONTHS else "abbr"
        yr_str = m.group(5)
        if yr_str:
            yr = int(yr_str)
            two_digit = len(yr_str) == 2
            if two_digit:
                yr += 2000 if yr <= 50 else 1900
            yr_tag = "2" if two_digit else "4"
        else:
            yr = 2026
            yr_tag = "0"
        try:
            return dt.date(yr, mon, day), f"dmonth:{sep}:{style}:{yr_tag}"
        except ValueError:
            return None, ""
    m = re.match(r"^([A-Za-z]+)\.?[ \t]+(\d{1,2})(?:st|nd|rd|th)?(,?[ \t]+)(\d{4})$", s)
    if m and m.group(1).lower() in _MONTH_MAP:
        m_low = m.group(1).lower()
        mon = _MONTH_MAP[m_low]
        day = int(m.group(2))
        yr = int(m.group(4))
        if not (1900 <= yr <= 2099):
            return None, ""
        style = "full" if m_low in _FULL_MONTHS else "abbr"
        comma_f = "1" if "," in m.group(3) else "0"
        try:
            return dt.date(yr, mon, day), f"mdyword:{style}:{comma_f}"
        except ValueError:
            return None, ""
    return None, ""


def format_shifted_date(d: dt.date, orig: str, tag: str) -> str:
    """Re-format shifted date preserving original format & ISO timestamp suffix."""
    if tag == "iso":
        iso = d.isoformat()
        if "T" in orig:
            return iso + orig[orig.index("T"):]
        return iso
    if tag.startswith("ymd:"):
        sep = tag.split(":", 1)[1]
        return f"{d.year:04d}{sep}{d.month:02d}{sep}{d.day:02d}"
    if tag.startswith(("dmy:", "mdy:")):
        order, sep, yr_len = tag.split(":")
        yr = f"{d.year % 100:02d}" if yr_len == "2" else f"{d.year:04d}"
        if order == "mdy":
            return f"{d.month:02d}{sep}{d.day:02d}{sep}{yr}"
        return f"{d.day:02d}{sep}{d.month:02d}{sep}{yr}"
    if tag.startswith("dmonth:"):
        _, sep, style, yr_tag = tag.split(":", 3)
        mon_name = d.strftime("%B" if style == "full" else "%b")
        day_s = f"{d.day:02d}" if sep in ("-", "/") else str(d.day)
        if yr_tag == "4":
            return f"{day_s}{sep}{mon_name}{sep}{d.year:04d}"
        if yr_tag == "2":
            return f"{day_s}{sep}{mon_name}{sep}{d.year % 100:02d}"
        return f"{day_s}{sep}{mon_name}"
    if tag.startswith("mdyword:"):
        _, style, comma_f = tag.split(":", 2)
        mon_name = d.strftime("%B" if style == "full" else "%b")
        csep = ", " if comma_f == "1" else " "
        return f"{mon_name} {d.day}{csep}{d.year:04d}"
    return d.isoformat()


# --------------------------------------------------------------------------- Column & Key Classification
def classify_field_name(name: str) -> str | None:
    """Classify a CSV header or JSON key semantically (English + Hindi/Hinglish)."""
    k = normalize_for_match(name)
    k_clean = re.sub(r"[^a-z0-9]+", "_", k).strip("_")
    if not k_clean:
        return None

    # Protected clinical / administrative fields (never treat values as patient PII)
    if k_clean in {
        "drug", "strength", "form", "category", "schedule", "test", "loinc", "unit",
        "ref_range", "reference_range", "result", "value", "diagnosis", "procedure",
        "package", "package_code", "amount", "amount_inr", "status", "department",
        "doctor", "doctor_name", "physician", "clinician", "ref_doctor", "referred_by",
        "hospital", "ward", "ward_no", "bed_no", "vitals", "specimen", "medication",
        "dosage", "condition", "complaint", "outcome", "disposition",
        "rx", "complaints", "history", "system", "resource_type", "resourcetype",
        "code", "display", "clinical_status", "clinicalstatus", "intent", "authored_on",
        "lab", "report_type", "export", "type", "title", "week", "beds", "occupied",
        "from", "to", "schema", "exported_at", "generated_at",
        "generated", "visits", "results", "facility",
    }:
        return "CLINICAL"

    if any(w in k_clean for w in ("aadhar", "aadhaar")):
        return "AADHAAR"
    if "abha" in k_clean and "addr" in k_clean:
        return "ABHA_ADDRESS"
    if "abha" in k_clean:
        return "ABHA_NUMBER"
    if k_clean in {"pan", "payer_pan", "pan_no"} or k_clean.endswith("_pan"):
        return "PAN"
    if any(w in k_clean for w in ("pmjay", "policy", "insurance")):
        return "INSURANCE_ID"
    if k_clean in {
        "uhid", "mrn", "mrn_no", "ipd", "ipd_no", "patient_id", "patientid", "patient_ref",
        "patcode", "pat_code", "patient_code", "reg_no", "regno", "reg_id", "regid",
        "beneficiary_id", "hospital_uhid", "panjikaran_sankhya",
    }:
        return "MRN"
    if any(w in k_clean for w in ("mobile", "phone", "callback", "contact", "tel", "cell", "doorbhash")):
        return "PHONE"
    if "mail" in k_clean:
        return "EMAIL"
    if any(w in k_clean for w in ("dob", "birth", "janm")):
        return "DOB"
    if k_clean in {"age_sex", "age_gender"}:
        return "AGE_SEX"
    if k_clean in {"age", "umar", "years_old", "pt_age"} or k_clean.endswith("_age"):
        return "AGE"
    if k_clean in {"gender", "sex", "ling"}:
        return "GENDER"
    if k_clean in {"relation"}:
        return "RELATION"
    k_words = set(k_clean.split("_"))
    if (
        k_clean in {
            "patient_name", "patient_s_name", "pt_name", "naam", "full_name", "beneficiary_name",
            "first_name", "firstname", "last_name", "lastname", "surname", "given_name", "givenname",
            "family_name", "familyname", "fname", "lname", "subject_name", "subject_person",
            "person_name", "resident_name", "member_name", "applicant_name", "client_name",
            "rogi_naam", "mareez_naam", "rogi_ka_naam",
        }
        or ("patient" in k_clean and "name" in k_clean)
        or ("beneficiary" in k_clean and "name" in k_clean)
        or (
            bool(k_words & {"patient", "beneficiary", "subject", "resident", "member", "applicant", "client", "rogi", "mareez"})
            and bool(k_words & {"name", "naam", "person"})
        )
    ):
        return "PATIENT_NAME"
    if k_words & {"relative", "guardian", "father", "mother", "husband", "spouse", "pita", "pati", "abhibhavak", "nextofkin"} or any(
        w in k_clean for w in ("relative", "guardian", "father", "mother", "husband", "spouse", "nextofkin", "next_of_kin")
    ):
        return "RELATIVE_NAME"
    if any(w in k_clean for w in ("source_path", "exported_by", "file_path", "file_origin", "origin_path", "export_path", "raw_path", "src_path")):
        return "METADATA_PATH"
    if k_clean in {"reviewed_by", "treated_by", "examined_by", "ordered_by", "prescribed_by"}:
        return None
    if k_clean.endswith("_by") or k_clean in {"caller", "witness", "reporter", "attendant"}:
        return "MENTIONED_NAME"
    if k_clean in {"name"}:
        return "NAME_GENERIC"
    if any(w in k_clean for w in ("village", "gaon", "gram", "city")):
        return "VILLAGE"
    if any(w in k_clean for w in ("tehsil", "taluka")):
        return "TEHSIL"
    if any(w in k_clean for w in ("district", "jila", "distt")):
        return "DISTRICT"
    if k_clean in {"pin", "pin_code", "pincode", "zip", "postal", "postal_code", "postalcode"}:
        return "PIN"
    if any(w in k_clean for w in ("address", "street", "pata", "mohalla", "landmark")):
        return "ADDRESS"
    if (
        any(w in k_clean for w in ("date", "registered", "collected", "reported", "tarikh", "tithi", "visit_on", "seen_at"))
        or k_clean in {"admission", "admitted", "discharge", "discharged"}
        or k_clean.endswith("_dt")
    ):
        return "DATE"
    return None


def _looks_like_person_cell(val: str) -> bool:
    s = val.strip()
    if not (4 <= len(s) <= 45) or any(ch.isdigit() for ch in s):
        return False
    if any(c in s for c in ("@", "/", "\\", ":", ";", "(", ")", "[", "]", "=", ",")):
        return False
    if _FACILITY_RE.search(s) or _FACILITY_DEVA_RE.search(s):
        return False
    toks = [t for t in s.split() if t]
    if not (2 <= len(toks) <= 4):
        return False
    if has_devanagari(s):
        if not all(has_devanagari(t) and len(t) >= 2 for t in toks):
            return False
        lat_toks = [normalize_for_match(transliterate_to_latin(t)) for t in toks]
        return not any(lt in CLINICAL_AND_COMMON_WORDS for lt in lat_toks)
    if not all(t[0].isupper() and not t.isupper() and t.replace(".", "").isalpha() and len(t) >= 2 for t in toks):
        return False
    norm_toks = [normalize_for_match(t) for t in toks]
    return not any(nt in CLINICAL_AND_COMMON_WORDS for nt in norm_toks)


def infer_column_roles_from_values(header: list[str], body: list[list[str]]) -> list[str | None]:
    """Combine semantic header classification with value-distribution voting for unseen headers."""
    roles: list[str | None] = [classify_field_name(h) for h in header]
    n_cols = len(header)
    for ci in range(n_cols):
        if roles[ci] is not None:
            continue
        vals = [row[ci].strip() for row in body[:50] if ci < len(row) and row[ci].strip()]
        if not vals:
            continue
        n = len(vals)
        if sum(1 for v in vals if _ABHA_NUM_RE.fullmatch(fold_digits(v))) / n >= 0.4:
            roles[ci] = "ABHA_NUMBER"
        elif sum(1 for v in vals if _AADHAAR_RE.fullmatch(fold_digits(v)) or _AADHAAR_MASKED_RE.fullmatch(v)) / n >= 0.4:
            roles[ci] = "AADHAAR"
        elif sum(1 for v in vals if _PHONE_RE.fullmatch(fold_digits(v))) / n >= 0.4:
            roles[ci] = "PHONE"
        elif sum(1 for v in vals if _PAN_RE.fullmatch(v.upper())) / n >= 0.4:
            roles[ci] = "PAN"
        elif sum(1 for v in vals if _EMAIL_RE.fullmatch(v)) / n >= 0.4:
            roles[ci] = "EMAIL"
        elif sum(1 for v in vals if _INSURANCE_RE.fullmatch(v)) / n >= 0.4:
            roles[ci] = "INSURANCE_ID"
        elif sum(1 for v in vals if _MRN_CODE_RE.fullmatch(v)) / n >= 0.4:
            roles[ci] = "MRN"
        elif sum(1 for v in vals if _PIN_RE.fullmatch(fold_digits(v))) / n >= 0.5:
            roles[ci] = "PIN"
        elif sum(1 for v in vals if parse_date_hint(v)[0] is not None) / n >= 0.5:
            roles[ci] = "DATE"

    for ci in range(n_cols):
        if roles[ci] is not None:
            continue
        vals = [row[ci].strip() for row in body[:50] if ci < len(row) and row[ci].strip()]
        if not vals:
            continue
        n = len(vals)
        def _is_rel_cell(v: str) -> bool:
            if len(v) > 65:
                return False
            if re.match(r"^(?:S/o|D/o|W/o)\b", v, re.I) or re.search(r"पुत्र|पत्नी|पुत्री", v):
                return True
            if re.match(r"^C/O\b", v, re.I) and not any(k == "complaint" for _, _, k in find_protected_spans(v)):
                return True
            return False

        if sum(1 for v in vals if _is_rel_cell(v)) / n >= 0.4:
            roles[ci] = "RELATIVE_NAME"
        elif "PATIENT_NAME" not in roles and sum(1 for v in vals if _looks_like_person_cell(v)) / n >= 0.6:
            roles[ci] = "PATIENT_NAME"
    return roles


def count_mdy_dmy_votes(values: list[str], header_hint: str = "") -> tuple[int, int]:
    """Return (mdy_votes, dmy_votes) from unambiguous DD/MM vs MM/DD tokens + admission/discharge pairs."""
    if "MM/DD" in header_hint.upper() or "MDY" in header_hint.upper():
        return (10, 0)
    dmy_evidence = 0
    mdy_evidence = 0
    for v in values:
        for m in re.finditer(r"\b(\d{1,2})([-/.])(\d{1,2})\2(\d{2,4})\b", fold_digits(v)):
            a, b = int(m.group(1)), int(m.group(3))
            if 1 <= b <= 12 and 12 < a <= 31:
                dmy_evidence += 1
            elif 1 <= a <= 12 and 12 < b <= 31:
                mdy_evidence += 1
    return mdy_evidence, dmy_evidence


def detect_mdy_preference(values: list[str], header_hint: str = "") -> bool:
    mdy_v, dmy_v = count_mdy_dmy_votes(values, header_hint)
    return mdy_v > dmy_v


# --------------------------------------------------------------------------- Record Evidence & Dataset Lexicon
@dataclass
class RecordEvidence:
    rel_path: str
    loc: str
    mrns: set[str] = field(default_factory=set)
    aadhaars: set[str] = field(default_factory=set)
    aadhaar_last4: set[str] = field(default_factory=set)
    abhas: set[str] = field(default_factory=set)
    phones: set[str] = field(default_factory=set)
    emails: set[str] = field(default_factory=set)
    pans: set[str] = field(default_factory=set)
    insurance_ids: set[str] = field(default_factory=set)
    patient_names: list[str] = field(default_factory=list)
    relative_names: list[str] = field(default_factory=list)
    mentioned_names: list[str] = field(default_factory=list)
    dobs: set[dt.date] = field(default_factory=set)
    ages: list[int] = field(default_factory=list)
    genders: set[str] = field(default_factory=set)
    villages: list[str] = field(default_factory=list)
    districts: list[str] = field(default_factory=list)
    tehsils: list[str] = field(default_factory=list)
    clinical_tags: set[str] = field(default_factory=set)
    raw_dates: list[dt.date] = field(default_factory=list)
    mdy_hint: bool = False
    is_clean_doc: bool = False


@dataclass
class DatasetLexicon:
    """Run-scoped names & geography harvested strictly from the current input dataset."""
    full_names_norm: set[str] = field(default_factory=set)
    full_names_deva: set[str] = field(default_factory=set)
    given_names_norm: set[str] = field(default_factory=set)
    villages_norm: set[str] = field(default_factory=set)
    villages_deva: set[str] = field(default_factory=set)
    districts_norm: set[str] = field(default_factory=set)
    districts_deva: set[str] = field(default_factory=set)
    tehsils_norm: set[str] = field(default_factory=set)
    mrns: set[str] = field(default_factory=set)
    phones: set[str] = field(default_factory=set)


def normalize_phone_digits(raw: str) -> str | None:
    d = re.sub(r"\D", "", fold_digits(raw))
    if len(d) == 12 and d.startswith("91"):
        d = d[2:]
    elif len(d) == 11 and d.startswith("0"):
        d = d[1:]
    if len(d) == 10 and d[0] in "6789":
        return d
    return None


def normalize_mrn(raw: str) -> str:
    return re.sub(r"[\s/]+", "-", fold_digits(raw).strip()).upper()


def _extract_gender_token(val: str) -> str | None:
    low = normalize_for_match(val).strip()
    if low in {"m", "male", "पुरुष"}:
        return "M"
    if low in {"f", "female", "महिला"}:
        return "F"
    return None


def _extract_age_int(val: str) -> int | None:
    s = fold_digits(val)
    m = re.search(r"\b(\d{1,3})\b", s)
    if m:
        age = int(m.group(1))
        if 0 <= age <= 120:
            return age
    return None


def extract_text_evidence(text: str, ev: RecordEvidence, mdy_hint: bool = False) -> None:
    """Extract identifiers, names, relatives, age, gender, village, and dates from free text."""
    if _HAS_OBFUSCATED_RE.search(text):
        extra = _extract_printable_payloads(text)
        if extra:
            text = text + "\n" + extra
    protected = find_protected_spans(text)
    folded = fold_digits(text)

    abha_spans: list[tuple[int, int]] = []
    for rx in (_ABHA_NUM_RE, _ABHA_ANCHORED_RE):
        for m in rx.finditer(folded):
            gs, ge = (m.start(1), m.end(1)) if rx is _ABHA_ANCHORED_RE else (m.start(), m.end())
            if not overlaps_protected(gs, ge, protected):
                d_ab = re.sub(r"\D", "", m.group(1) if rx is _ABHA_ANCHORED_RE else m.group(0))
                if len(d_ab) == 14:
                    ev.abhas.add(d_ab)
                    abha_spans.append((gs, ge))
    for m in _ABHA_ADDR_RE.finditer(text):
        ev.emails.add(m.group(0).lower())
    for m in _EMAIL_RE.finditer(text):
        ev.emails.add(m.group(0).lower())
    for m in _PAN_RE.finditer(text):
        if not overlaps_protected(m.start(), m.end(), protected):
            ev.pans.add(m.group(0).upper())
    for m in _INSURANCE_RE.finditer(text):
        if not overlaps_protected(m.start(), m.end(), protected):
            ev.insurance_ids.add(m.group(0).upper())
    for m in _AADHAAR_MASKED_RE.finditer(folded):
        ev.aadhaar_last4.add(re.sub(r"\D", "", m.group(0))[-4:])
    for m in _AADHAAR_RE.finditer(folded):
        if any(m.start() < ae and m.end() > as_ for as_, ae in abha_spans):
            continue
        if not overlaps_protected(m.start(), m.end(), protected):
            digits = re.sub(r"\D", "", m.group(0))
            if len(digits) == 12:
                ev.aadhaars.add(digits)
    for m in _PHONE_RE.finditer(folded):
        if not overlaps_protected(m.start(), m.end(), protected):
            ph = normalize_phone_digits(m.group(0))
            if ph:
                ev.phones.add(ph)
    for m in _MRN_CODE_RE.finditer(folded):
        if not overlaps_protected(m.start(), m.end(), protected):
            ev.mrns.add(normalize_mrn(m.group(0)))
    for m in _MRN_ANCHORED_RE.finditer(folded):
        if not overlaps_protected(m.start(), m.end(), protected):
            tok = normalize_mrn(m.group(1))
            if any(c.isdigit() for c in tok):
                ev.mrns.add(tok)

    for m in _DOB_ANCHORED_RE.finditer(folded):
        d, _ = parse_date_hint(m.group(1), mdy_hint=mdy_hint)
        if d:
            ev.dobs.add(d)

    for m in _AGE_SEX_TEXT_RE.finditer(folded):
        age_s = m.group(1) or m.group(3)
        sex_s = m.group(2) or m.group(4)
        if age_s:
            age = int(age_s)
            if 0 <= age <= 120:
                ev.ages.append(age)
        if sex_s:
            g = _extract_gender_token(sex_s)
            if g:
                ev.genders.add(g)

    for m in _PATIENT_LABEL_LATIN_RE.finditer(text):
        if not overlaps_protected(m.start(1), m.end(1), protected):
            nm = _clean_captured_name(m.group(1))
            if nm:
                ev.patient_names.append(nm)
    for m in _MENTION_LABEL_LATIN_RE.finditer(text):
        if not overlaps_protected(m.start(1), m.end(1), protected):
            nm = _clean_captured_name(m.group(1))
            if nm:
                ev.mentioned_names.append(nm)
    for m in _VISITOR_LINE_RE.finditer(text):
        if not overlaps_protected(m.start(1), m.end(1), protected):
            nm = _clean_captured_name(m.group(1))
            if nm:
                ev.mentioned_names.append(nm)
    for m in _PATIENT_LABEL_DEVA_RE.finditer(text):
        if not overlaps_protected(m.start(1), m.end(1), protected):
            nm = _clean_captured_name(m.group(1))
            if nm:
                ev.patient_names.append(nm)
    for m in _RELATIVE_LABEL_LATIN_RE.finditer(text):
        if not overlaps_protected(m.start(1), m.end(1), protected):
            nm = _clean_captured_name(m.group(1))
            if nm:
                ev.relative_names.append(nm)
    for m in _RELATIVE_LABEL_DEVA_RE.finditer(text):
        grp = m.group(1) or m.group(2)
        if grp and not overlaps_protected(m.start(), m.end(), protected):
            nm = _clean_captured_name(grp)
            if nm:
                ev.relative_names.append(nm)
    for m in _FRAG_REL_RE.finditer(text):
        if not overlaps_protected(m.start(), m.end(), protected):
            pname = _clean_captured_name(m.group(1))
            rel_type = m.group(2).lower()
            rname = _clean_captured_name(m.group(3))
            if pname:
                ev.patient_names.append(pname)
            if rname:
                ev.relative_names.append(rname)
            if rel_type in ("w/o", "d/o"):
                ev.genders.add("F")
            elif rel_type == "s/o":
                ev.genders.add("M")
    wa_sender_spans: list[tuple[int, int]] = []
    for m in _WHATSAPP_SENDER_RE.finditer(text):
        sender = _clean_captured_name(m.group(1))
        if sender:
            ev.relative_names.append(sender)
        wa_sender_spans.append((m.start(1), m.end(1)))
    for m in _HONORIFIC_LATIN_RE.finditer(text):
        if any(m.start() < we and m.end() > ws for ws, we in wa_sender_spans):
            continue
        if not overlaps_protected(m.start(1), m.end(1), protected):
            nm = _clean_captured_name(m.group(1))
            hon = m.group(2).lower()
            if nm:
                ev.patient_names.append(nm)
                if hon in ("amma", "ammi", "didi", "behenji", "bahanji", "chachi", "mataji"):
                    ev.genders.add("F")
                elif hon in ("sahab", "saheb", "saab", "bhai", "bhaiya", "bhayya", "babu", "babuji", "chacha"):
                    ev.genders.add("M")
    for m in _HONORIFIC_DEVA_RE.finditer(text):
        if not overlaps_protected(m.start(1), m.end(1), protected):
            nm = _clean_captured_name(m.group(1))
            if nm:
                ev.patient_names.append(nm)
    for m in _HINGLISH_SUBJ_RE.finditer(text):
        if not overlaps_protected(m.start(1), m.end(1), protected):
            nm = _clean_captured_name(m.group(1))
            if nm:
                ev.patient_names.append(nm)
    for m in _DEVA_SUBJ_RE.finditer(text):
        if not overlaps_protected(m.start(1), m.end(1), protected):
            nm = _clean_captured_name(m.group(1))
            if nm:
                ev.patient_names.append(nm)
    for m in _AGE_SLASH_NAME_RE.finditer(text):
        if not overlaps_protected(m.start(1), m.end(1), protected):
            nm = _clean_captured_name(m.group(1))
            if nm:
                ev.patient_names.append(nm)
    for m in _VILLAGE_LATIN_RE.finditer(text):
        v = _clean_captured_name(m.group(1))
        if v:
            ev.villages.append(v)
    for m in _ADDR_LOC_TAIL_RE.finditer(text):
        v = _clean_captured_name(m.group(1))
        if v:
            ev.villages.append(v)
    for m in _VILLAGE_DEVA_RE.finditer(text):
        v = _clean_captured_name(m.group(1))
        if v:
            ev.villages.append(v)
    for m in _TEHSIL_LATIN_RE.finditer(text):
        t_val = re.sub(r"^(?:Tehsil|Taluka|Block)\s*[:\-]?\s*", "", m.group(0), flags=re.I).strip()
        if t_val:
            ev.tehsils.append(t_val)
    for m in _TEHSIL_DEVA_RE.finditer(text):
        t_val = re.sub(r"^तहसील\s*[:\-]?\s*", "", m.group(0)).strip()
        if t_val:
            ev.tehsils.append(t_val)
    for m in re.finditer(
        r"(?:\bDistt?\.?\s*[:\-]?\s*|\bDistrict\s*[:\-]?\s*|जिला\s*[:\-]?\s*)"
        r"([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?|[\u0900-\u097f]+)",
        text,
        re.IGNORECASE,
    ):
        d_val = m.group(1).strip()
        if d_val:
            ev.districts.append(d_val)

    # Relation gender hints anywhere in text
    if re.search(r"\b(?:W/o|D/o)\b", text, re.I):
        ev.genders.add("F")
    elif re.search(r"\bS/o\b", text, re.I):
        ev.genders.add("M")


def _extract_clinical_tags_from_text(text: str, ev: RecordEvidence) -> None:
    # ICD-10 codes (e.g. A01.0, E11.9, B55.0, A82.9)
    for m in re.finditer(r"\b([A-TV-Z]\d{2}(?:\.\d{1,2})?)\b", text):
        ev.clinical_tags.add(f"icd:{m.group(1)}")
    # Structural diagnosis / procedure lines (generalizes rare-condition QI protection to any condition/procedure)
    for m in re.finditer(r"(?im)^[ \t]*(?:Diagnosis|Procedure|Condition|निदान|Treated for)\s*[:\-]?\s*([^\n]+)", text):
        raw_clause = m.group(1)
        for seg in re.split(r"[;.|।]", raw_clause):
            cleaned = re.sub(r"\([A-Z]\d{2}(?:\.\d{1,2})?\)", "", seg).strip()
            norm_c = normalize_for_match(transliterate_to_latin(cleaned)) if has_devanagari(cleaned) else normalize_for_match(cleaned)
            if 4 <= len(norm_c) <= 80:
                ev.clinical_tags.add(f"cond:{norm_c}")


_GENERIC_FILE_PREFIXES = frozenset({
    "rx", "ds", "note", "notes", "nursing", "discharge", "summary", "report",
    "patient", "patients", "visits", "opd", "ipd", "lab", "claims", "claim",
    "visitor", "log", "readme", "bulk", "export", "scanned", "corrupt",
    "mislabeled", "empty", "deep", "truncated", "bundle", "hl7", "photo",
    "helpdesk", "ambulance", "ward", "drug", "dengue",
})
_GENERIC_MRN_PREFIXES = frozenset({"UHID", "IPD", "MRN", "PAT", "CR", "REG", "EMR", "OPD"})


def _extract_origin_keys(ingested: IngestedFile) -> tuple[str | None, set[str], str | None, str]:
    """Extract dataset-agnostic origin keys (facility name, non-generic MRN prefixes, filename stem prefix, date sep)."""
    text = ingested.text or ""
    facility: str | None = None
    if isinstance(ingested.data, dict):
        for fk in ("hospital", "facility"):
            if isinstance(ingested.data.get(fk), str) and ingested.data[fk].strip():
                facility = normalize_for_match(ingested.data[fk])
                break
        meta = ingested.data.get("_export_meta")
        if not facility and isinstance(meta, dict) and isinstance(meta.get("hospital"), str):
            facility = normalize_for_match(meta["hospital"])
    if not facility and text:
        m = _FACILITY_RE.search(text)
        if m:
            fac = re.sub(r"\s*\([^)]*\)$", "", m.group(0)).strip()
            facility = normalize_for_match(fac)
        else:
            md = _FACILITY_DEVA_RE.search(text)
            if md:
                facility = normalize_for_match(transliterate_to_latin(md.group(0)))

    mrn_prefixes: set[str] = set()
    stem = Path(ingested.rel_path).stem
    for src in (text[:2000], stem):
        for mm in _MRN_CODE_RE.finditer(fold_digits(src)):
            pm = re.match(r"^([A-Za-z]{2,5})", mm.group(0))
            if pm:
                p_up = pm.group(1).upper()
                if p_up not in _GENERIC_MRN_PREFIXES:
                    mrn_prefixes.add(p_up)

    sys_prefix: str | None = None
    for tok in re.split(r"[^A-Za-z]+", stem.lower()):
        if len(tok) >= 3 and tok not in _GENERIC_FILE_PREFIXES:
            sys_prefix = tok
            break

    # Primary date delimiter used inside the file ('/' vs '-')
    slash_n = len(re.findall(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b", fold_digits(text[:4000])))
    dash_n = len(re.findall(r"\b\d{1,2}-\d{1,2}-\d{2,4}\b", fold_digits(text[:4000])))
    sep = "/" if slash_n >= dash_n else "-"
    return facility, mrn_prefixes, sys_prefix, sep


def _chronological_pair_votes(text: str) -> tuple[int, int]:
    """Check Admission vs Discharge date pairs chronologically to break ambiguous <=12 day/month ties."""
    adm_m = re.search(r"(?:Admission|Admitted|भर्ती[^:\n]*)\s*[:\-]?\s*(\d{1,2})([-/.])(\d{1,2})\2(\d{2,4})", fold_digits(text), re.I)
    dis_m = re.search(r"(?:Discharge|Discharged|छुट्टी[^:\n]*)\s*[:\-]?\s*(\d{1,2})([-/.])(\d{1,2})\2(\d{2,4})", fold_digits(text), re.I)
    if not (adm_m and dis_m):
        return (0, 0)
    d_adm_dmy, _ = parse_date_hint(adm_m.group(0).split()[-1], mdy_hint=False)
    d_dis_dmy, _ = parse_date_hint(dis_m.group(0).split()[-1], mdy_hint=False)
    d_adm_mdy, _ = parse_date_hint(adm_m.group(0).split()[-1], mdy_hint=True)
    d_dis_mdy, _ = parse_date_hint(dis_m.group(0).split()[-1], mdy_hint=True)
    dmy_ok = bool(d_adm_dmy and d_dis_dmy and 0 <= (d_dis_dmy - d_adm_dmy).days <= 90)
    mdy_ok = bool(d_adm_mdy and d_dis_mdy and 0 <= (d_dis_mdy - d_adm_mdy).days <= 90)
    if mdy_ok and not dmy_ok:
        return (4, 0)
    if dmy_ok and not mdy_ok:
        return (0, 4)
    return (0, 0)


def compute_file_mdy_hints(ingested_files: list[IngestedFile]) -> dict[str, bool]:
    """Infer per-file MM/DD vs DD/MM convention dynamically via intra-file + facility/MRN-prefix voting."""
    by_facility: dict[tuple[str, str], list[int]] = {}
    by_mrn_pfx: dict[tuple[str, str], list[int]] = {}
    by_sys_pfx: dict[tuple[str, str], list[int]] = {}
    per_file_info: dict[str, tuple[int, int, str | None, set[str], str | None, str, bool]] = {}

    for ing in ingested_files:
        if ing.kind == "quarantined" or not ing.text:
            continue
        lines = ing.text.splitlines()
        mdy_v, dmy_v = count_mdy_dmy_votes(lines)
        c_mdy, c_dmy = _chronological_pair_votes(ing.text)
        mdy_v += c_mdy
        dmy_v += c_dmy
        explicit_hdr = bool(ing.rows and ing.rows[0] and any("MM/DD" in h.upper() or "MDY" in h.upper() for h in ing.rows[0]))
        if explicit_hdr:
            mdy_v += 10
        facility, mrn_pfxs, sys_pfx, sep = _extract_origin_keys(ing)
        per_file_info[ing.rel_path] = (mdy_v, dmy_v, facility, mrn_pfxs, sys_pfx, sep, explicit_hdr)
        if facility:
            slot = by_facility.setdefault((sep, facility), [0, 0])
            slot[0] += mdy_v
            slot[1] += dmy_v
        for mp in mrn_pfxs:
            slot = by_mrn_pfx.setdefault((sep, mp), [0, 0])
            slot[0] += mdy_v
            slot[1] += dmy_v
        if sys_pfx:
            slot = by_sys_pfx.setdefault((sep, sys_pfx), [0, 0])
            slot[0] += mdy_v
            slot[1] += dmy_v

    hints: dict[str, bool] = {}
    for rel, (mdy_v, dmy_v, facility, mrn_pfxs, sys_pfx, sep, explicit_hdr) in per_file_info.items():
        if explicit_hdr:
            hints[rel] = True
        elif mdy_v != dmy_v:
            hints[rel] = mdy_v > dmy_v
        else:
            score_m = score_d = 0
            if facility and (sep, facility) in by_facility:
                score_m += by_facility[(sep, facility)][0]
                score_d += by_facility[(sep, facility)][1]
            for mp in mrn_pfxs:
                if (sep, mp) in by_mrn_pfx:
                    score_m += by_mrn_pfx[(sep, mp)][0]
                    score_d += by_mrn_pfx[(sep, mp)][1]
            if score_m == 0 and score_d == 0 and sys_pfx and (sep, sys_pfx) in by_sys_pfx:
                score_m += by_sys_pfx[(sep, sys_pfx)][0]
                score_d += by_sys_pfx[(sep, sys_pfx)][1]
            hints[rel] = score_m > score_d
    return hints


def _dict_has_patient_signal(d: Any, depth: int = 0) -> bool:
    """Return True if a dict (up to depth 2) contains patient, person, visit, claim, or PII fields."""
    if not isinstance(d, dict) or depth > 2:
        return False
    for k, v in d.items():
        role = classify_field_name(k)
        if role in (
            "MRN", "AADHAAR", "ABHA_NUMBER", "ABHA_ADDRESS", "PAN", "INSURANCE_ID",
            "PHONE", "EMAIL", "PATIENT_NAME", "NAME_GENERIC", "RELATIVE_NAME",
            "MENTIONED_NAME", "DOB", "AGE", "AGE_SEX", "GENDER", "VILLAGE",
            "ADDRESS", "PIN", "DATE",
        ):
            return True
        kl = normalize_for_match(k)
        if kl in {"visit_id", "claim_id", "bill_no", "patient_ref", "sample_id"}:
            return True
        if isinstance(v, dict) and _dict_has_patient_signal(v, depth + 1):
            return True
    return False


def classify_json_structure(data: Any) -> tuple[bool, list[tuple[str, list[dict[str, Any]]]]]:
    """Determine (is_doc, record_lists) dynamically without hardcoded key names."""
    if not isinstance(data, dict):
        return True, []
    has_top_patient = isinstance(data.get("patient"), dict) or any(
        classify_field_name(k) in ("MRN", "PATIENT_NAME", "AADHAAR", "ABHA_NUMBER", "PHONE")
        for k, v in data.items()
        if not isinstance(v, (dict, list))
    )
    if has_top_patient:
        return True, []
    rec_lists = [
        (k, v)
        for k, v in data.items()
        if isinstance(v, list)
        and v
        and all(isinstance(x, dict) for x in v)
        and any(_dict_has_patient_signal(x) for x in v[:5])
    ]
    return (len(rec_lists) == 0), rec_lists


def extract_record_evidences(ingested: IngestedFile, mdy_hint: bool | None = None) -> list[RecordEvidence]:
    """Pass 1: extract RecordEvidence objects for every patient-bearing unit in an ingested file."""
    out: list[RecordEvidence] = []
    if ingested.kind == "quarantined":
        return out

    is_clean_hint = ingested.rel_path.startswith("clean/")

    if ingested.kind in ("csv", "tsv") and ingested.rows:
        header = ingested.rows[0]
        body = ingested.rows[1:]
        roles = infer_column_roles_from_values(header, body)
        file_fallback_mdy = bool(mdy_hint) if mdy_hint is not None else False
        col_mdy = []
        for ci in range(len(header)):
            m_v, d_v = count_mdy_dmy_votes([r[ci] for r in body if ci < len(r)], header[ci])
            col_mdy.append((m_v > d_v) if m_v != d_v else file_fallback_mdy)
        for ri, row in enumerate(body):
            ev = RecordEvidence(rel_path=ingested.rel_path, loc=f"row:{ri}", is_clean_doc=is_clean_hint)
            fn_parts: list[str] = []
            ln_parts: list[str] = []
            for ci, cell in enumerate(row):
                if ci >= len(roles):
                    break
                val = cell.strip()
                if not val:
                    continue
                role = roles[ci]
                hlow = normalize_for_match(header[ci])
                if role == "CLINICAL":
                    _extract_clinical_tags_from_text(val, ev)
                    if any(w in hlow for w in ("diag", "proc", "condition")):
                        nv = normalize_for_match(transliterate_to_latin(val)) if has_devanagari(val) else normalize_for_match(val)
                        if 4 <= len(nv) <= 80:
                            ev.clinical_tags.add(f"cond:{nv}")
                    continue
                if role == "MRN":
                    ev.mrns.add(normalize_mrn(val))
                elif role == "AADHAAR":
                    fval = fold_digits(val)
                    if _AADHAAR_MASKED_RE.fullmatch(fval):
                        ev.aadhaar_last4.add(re.sub(r"\D", "", fval)[-4:])
                    else:
                        d = re.sub(r"\D", "", fval)
                        if len(d) == 12:
                            ev.aadhaars.add(d)
                elif role == "ABHA_NUMBER":
                    d = re.sub(r"\D", "", fold_digits(val))
                    if len(d) == 14:
                        ev.abhas.add(d)
                elif role in ("EMAIL", "ABHA_ADDRESS"):
                    ev.emails.add(val.lower())
                elif role == "PHONE":
                    ph = normalize_phone_digits(val)
                    if ph:
                        ev.phones.add(ph)
                elif role == "PAN":
                    ev.pans.add(val.upper())
                elif role == "INSURANCE_ID":
                    ev.insurance_ids.add(val.upper())
                elif role == "DOB":
                    d, _ = parse_date_hint(val, mdy_hint=col_mdy[ci])
                    if d:
                        ev.dobs.add(d)
                elif role == "AGE":
                    a = _extract_age_int(val)
                    if a is not None:
                        ev.ages.append(a)
                elif role == "AGE_SEX":
                    a = _extract_age_int(val)
                    if a is not None:
                        ev.ages.append(a)
                    gm = re.search(r"/\s*([MF])\b", val, re.I)
                    if gm:
                        ev.genders.add(gm.group(1).upper())
                elif role == "GENDER":
                    g = _extract_gender_token(val)
                    if g:
                        ev.genders.add(g)
                elif role == "PATIENT_NAME":
                    if "first" in hlow or "given" in hlow or "fname" in hlow:
                        fn_parts.append(val)
                    elif "last" in hlow or "surname" in hlow or "family" in hlow or "lname" in hlow:
                        ln_parts.append(val)
                    else:
                        ev.patient_names.append(val)
                elif role == "RELATIVE_NAME":
                    cleaned_rel = re.sub(r"^(?:S/o|D/o|W/o|C/O)\s+", "", val, flags=re.I).strip()
                    if cleaned_rel:
                        ev.relative_names.append(cleaned_rel)
                    if re.match(r"^(?:W/o|D/o)\b", val, re.I):
                        ev.genders.add("F")
                    elif re.match(r"^S/o\b", val, re.I):
                        ev.genders.add("M")
                elif role == "MENTIONED_NAME":
                    ev.mentioned_names.append(val)
                elif role == "RELATION":
                    if val.lower() in ("w/o", "d/o"):
                        ev.genders.add("F")
                    elif val.lower() == "s/o":
                        ev.genders.add("M")
                elif role == "VILLAGE":
                    # Clean accidental house/ward prefixes if column mixes address + village
                    parts = [p.strip() for p in val.split(",") if p.strip()]
                    cand_v = parts[-1] if parts else val
                    cand_v = _HOUSE_RE.sub("", cand_v)
                    cand_v = _ADDR_WARD_RE.sub("", cand_v).strip(" ,-")
                    if cand_v:
                        ev.villages.append(cand_v)
                elif role == "TEHSIL":
                    ev.tehsils.append(val)
                elif role == "DISTRICT":
                    ev.districts.append(val)
                elif role == "DATE":
                    d, _ = parse_date_hint(val, mdy_hint=col_mdy[ci])
                    if d:
                        ev.raw_dates.append(d)
                else:
                    extract_text_evidence(val, ev, mdy_hint=col_mdy[ci])
                    _extract_clinical_tags_from_text(val, ev)
            if fn_parts or ln_parts:
                combined = " ".join(fn_parts + ln_parts).strip()
                if combined:
                    ev.patient_names.insert(0, combined)
            out.append(ev)
        return out

    if ingested.kind == "fhir" and isinstance(ingested.data, dict):
        ev = RecordEvidence(rel_path=ingested.rel_path, loc="doc")
        for ent in ingested.data.get("entry") or []:
            res = ent.get("resource") or {}
            rt = res.get("resourceType")
            if rt == "Patient":
                for ident in res.get("identifier") or []:
                    val = str(ident.get("value") or "").strip()
                    sys_u = str(ident.get("system") or "").lower()
                    if not val:
                        continue
                    if "abdm" in sys_u or _ABHA_NUM_RE.fullmatch(val):
                        ev.abhas.add(re.sub(r"\D", "", val))
                    else:
                        ev.mrns.add(normalize_mrn(val))
                for nm in res.get("name") or []:
                    txt = nm.get("text") or " ".join((nm.get("given") or []) + ([nm.get("family")] if nm.get("family") else []))
                    if txt:
                        ev.patient_names.append(str(txt).strip())
                for tc in res.get("telecom") or []:
                    if tc.get("system") == "phone" and tc.get("value"):
                        ph = normalize_phone_digits(str(tc["value"]))
                        if ph:
                            ev.phones.add(ph)
                    elif tc.get("system") == "email" and tc.get("value"):
                        ev.emails.add(str(tc["value"]).lower())
                if res.get("gender"):
                    g = _extract_gender_token(str(res["gender"]))
                    if g:
                        ev.genders.add(g)
                if res.get("birthDate"):
                    d, _ = parse_date_hint(str(res["birthDate"]))
                    if d:
                        ev.dobs.add(d)
                for addr in res.get("address") or []:
                    if addr.get("city"):
                        ev.villages.append(str(addr["city"]))
                    if addr.get("district"):
                        ev.districts.append(str(addr["district"]))
                for c in res.get("contact") or []:
                    cname = (c.get("name") or {}).get("text")
                    if cname:
                        ev.relative_names.append(str(cname))
                for ext in res.get("extension") or []:
                    if "name" in str(ext.get("url") or "").lower() and ext.get("valueString"):
                        ev.relative_names.append(str(ext["valueString"]))
            elif rt == "Encounter":
                for ident in res.get("identifier") or []:
                    if ident.get("value"):
                        ev.mrns.add(normalize_mrn(str(ident["value"])))
                period = res.get("period") or {}
                for pk in ("start", "end"):
                    if period.get(pk):
                        d, _ = parse_date_hint(str(period[pk]))
                        if d:
                            ev.raw_dates.append(d)
            elif rt == "Condition":
                code = res.get("code") or {}
                for c in code.get("coding") or []:
                    if c.get("code"):
                        ev.clinical_tags.add(f"icd:{c['code']}")
                ctxt = code.get("text")
                if isinstance(ctxt, str) and ctxt.strip():
                    ev.clinical_tags.add(f"cond:{normalize_for_match(ctxt)}")
            elif rt == "Procedure":
                ptxt = (res.get("code") or {}).get("text")
                if ptxt:
                    ev.clinical_tags.add(f"proc:{ptxt.lower()}")
        out.append(ev)
        return out

    if ingested.kind == "json" and ingested.data is not None:
        data = ingested.data
        is_doc, rec_lists = classify_json_structure(data)
        if is_doc:
            ev = RecordEvidence(rel_path=ingested.rel_path, loc="doc", is_clean_doc=is_clean_hint)
            _extract_json_obj_evidence(data, ev)
            out.append(ev)
        else:
            for k, v in rec_lists:
                ptr_key = k.replace("~", "~0").replace("/", "~1")
                for idx, item in enumerate(v):
                    ev = RecordEvidence(rel_path=ingested.rel_path, loc=f"/{ptr_key}/{idx}", is_clean_doc=is_clean_hint)
                    _extract_json_obj_evidence(item, ev)
                    out.append(ev)
        return out

    # text
    if ingested.text is not None:
        ev = RecordEvidence(rel_path=ingested.rel_path, loc="doc", is_clean_doc=is_clean_hint)
        eff_mdy = mdy_hint if mdy_hint is not None else detect_mdy_preference(ingested.text.splitlines())
        ev.mdy_hint = eff_mdy
        if not is_clean_hint:
            extract_text_evidence(ingested.text, ev, mdy_hint=eff_mdy)
            _extract_clinical_tags_from_text(ingested.text, ev)
            # Extract filename MRN/phone if present
            fname_ph = re.search(r"(?<!\d)([6-9]\d{9})(?!\d)", Path(ingested.rel_path).stem)
            if fname_ph:
                ev.phones.add(fname_ph.group(1))
            for m in _MRN_CODE_RE.finditer(Path(ingested.rel_path).stem.replace("_", " ")):
                ev.mrns.add(normalize_mrn(m.group(0)))
        out.append(ev)
    return out


def _extract_json_obj_evidence(obj: Any, ev: RecordEvidence, parent_key: str = "") -> None:
    if isinstance(obj, dict):
        # Special handling for split name objects {"first": ..., "last": ..., ...}
        if "first" in obj or "last" in obj:
            full = " ".join(str(obj[k]) for k in ("first", "middle", "last") if obj.get(k)).strip()
            if full:
                ev.patient_names.append(full)
            for k, v in obj.items():
                if k not in ("first", "middle", "last") and isinstance(v, str) and v.strip():
                    ev.patient_names.append(v.strip())
            return
        # Special handling for FHIR-like or guardian dict {"relation": ..., "name": ...}
        if "relation" in obj and "name" in obj and isinstance(obj["name"], str):
            ev.relative_names.append(obj["name"].strip())
            rel = str(obj["relation"]).lower()
            if rel in ("w/o", "d/o"):
                ev.genders.add("F")
            elif rel == "s/o":
                ev.genders.add("M")
            return

        parent_role = classify_field_name(parent_key) if parent_key else None
        for k, v in obj.items():
            role = classify_field_name(k)
            if role == "CLINICAL":
                if isinstance(v, (str, list, dict)):
                    _extract_clinical_tags_from_text(str(v), ev)
                    if isinstance(v, str) and any(w in k.lower() for w in ("diag", "proc", "condition")):
                        nv = normalize_for_match(transliterate_to_latin(v)) if has_devanagari(v) else normalize_for_match(v)
                        if 4 <= len(nv) <= 80:
                            ev.clinical_tags.add(f"cond:{nv}")
                continue
            if isinstance(v, (dict, list)):
                _extract_json_obj_evidence(v, ev, parent_key=k)
            elif v is not None:
                sval = str(v).strip()
                if not sval:
                    continue
                if role == "MRN":
                    ev.mrns.add(normalize_mrn(sval))
                elif role == "AADHAAR":
                    d = re.sub(r"\D", "", fold_digits(sval))
                    if len(d) == 12:
                        ev.aadhaars.add(d)
                elif role == "ABHA_NUMBER":
                    d = re.sub(r"\D", "", fold_digits(sval))
                    if len(d) == 14:
                        ev.abhas.add(d)
                elif role == "PHONE":
                    ph = normalize_phone_digits(sval)
                    if ph:
                        ev.phones.add(ph)
                elif role in ("EMAIL", "ABHA_ADDRESS"):
                    ev.emails.add(sval.lower())
                elif role == "DOB":
                    d, _ = parse_date_hint(sval)
                    if d:
                        ev.dobs.add(d)
                elif role == "AGE":
                    a = _extract_age_int(sval)
                    if a is not None:
                        ev.ages.append(a)
                elif role == "AGE_SEX":
                    a = _extract_age_int(sval)
                    if a is not None:
                        ev.ages.append(a)
                    gm = re.search(r"/\s*([MF])\b", sval, re.I)
                    if gm:
                        ev.genders.add(gm.group(1).upper())
                elif role == "GENDER":
                    g = _extract_gender_token(sval)
                    if g:
                        ev.genders.add(g)
                elif role == "MENTIONED_NAME" or (role == "NAME_GENERIC" and parent_role == "MENTIONED_NAME"):
                    ev.mentioned_names.append(sval)
                elif role == "PATIENT_NAME" or (role == "NAME_GENERIC" and parent_key.lower() in ("patient", "patients", "beneficiary", "subject")):
                    ev.patient_names.append(sval)
                elif role == "RELATIVE_NAME":
                    ev.relative_names.append(sval)
                elif role == "VILLAGE":
                    ev.villages.append(sval)
                elif role == "TEHSIL":
                    ev.tehsils.append(sval)
                elif role == "DISTRICT":
                    ev.districts.append(sval)
                elif role == "DATE":
                    d, _ = parse_date_hint(sval)
                    if d:
                        ev.raw_dates.append(d)
                else:
                    extract_text_evidence(sval, ev)
                    _extract_clinical_tags_from_text(sval, ev)
    elif isinstance(obj, list):
        for item in obj:
            _extract_json_obj_evidence(item, ev, parent_key=parent_key)


def build_dataset_lexicon(evidences: list[RecordEvidence]) -> DatasetLexicon:
    """Harvest dataset-internal names & geography (never hardcoded to dev) for Pass-2 scrubbing."""
    lex = DatasetLexicon()
    for ev in evidences:
        if ev.is_clean_doc:
            continue
        for dist in ev.districts:
            d_lat = normalize_for_match(transliterate_to_latin(dist)) if has_devanagari(dist) else normalize_for_match(dist)
            if len(d_lat) >= 3:
                lex.districts_norm.add(d_lat)
            if has_devanagari(dist) and len(dist.strip()) >= 2:
                lex.districts_deva.add(dist.strip())
        for teh in ev.tehsils:
            t_lat = normalize_for_match(transliterate_to_latin(teh)) if has_devanagari(teh) else normalize_for_match(teh)
            if len(t_lat) >= 3:
                lex.tehsils_norm.add(t_lat)
        geo_words = lex.districts_norm | lex.tehsils_norm
        for nm in ev.patient_names + ev.relative_names + ev.mentioned_names:
            toks = canonicalize_name_tokens(nm, drop_honorifics=True)
            if len(toks) >= 2:
                lex.full_names_norm.add(" ".join(toks))
                for t in toks[:1]:
                    if len(t) >= 4 and t not in CLINICAL_AND_COMMON_WORDS and t not in geo_words:
                        lex.given_names_norm.add(t)
            elif len(toks) == 1 and len(toks[0]) >= 4 and toks[0] not in CLINICAL_AND_COMMON_WORDS and toks[0] not in geo_words:
                lex.given_names_norm.add(toks[0])
            if has_devanagari(nm):
                cleaned = " ".join(nm.split())
                if len(cleaned.split()) >= 2:
                    lex.full_names_deva.add(cleaned)
        for v in ev.villages:
            v_lat = normalize_for_match(transliterate_to_latin(v))
            if len(v_lat) >= 4 and v_lat not in CLINICAL_AND_COMMON_WORDS and v_lat not in geo_words:
                lex.villages_norm.add(v_lat)
            if has_devanagari(v) and len(v.strip()) >= 3:
                lex.villages_deva.add(v.strip())
        lex.mrns.update(ev.mrns)
        lex.phones.update(ev.phones)
    return lex


# --------------------------------------------------------------------------- Pass 2 Text Scrubber
class TextScrubber:
    """Context-aware multilingual scrubber combining protected spans, rules, lexicon, ML NER, and base64."""

    def __init__(
        self,
        lexicon: DatasetLexicon,
        ner: ClassicalNameClassifier,
        patient_pseudonym: str | None = None,
        date_shift_days: int = 0,
        mdy_hint: bool = False,
        suppress_dob: bool = True,
        suppress_pin: bool = True,
        age_band_fn=None,
        keep_district: bool = True,
    ) -> None:
        self.lex = lexicon
        self.ner = ner
        self.patient_pseudonym = patient_pseudonym
        self.date_shift_days = date_shift_days
        self.mdy_hint = mdy_hint
        self.suppress_dob = suppress_dob
        self.suppress_pin = suppress_pin
        self.age_band_fn = age_band_fn
        self.keep_district = keep_district
        self.identifiers_detected = 0

    def _patient_placeholder(self) -> str:
        return self.patient_pseudonym if self.patient_pseudonym else "[PATIENT]"

    def _apply_replacements(self, text: str, reps: list[tuple[int, int, str]], protected: list[tuple[int, int, str]]) -> str:
        """Apply non-overlapping span replacements sorted by start, longest-first."""
        valid: list[tuple[int, int, str]] = []
        for s, e, rep in reps:
            if not (0 <= s < e <= len(text)):
                continue
            # If a candidate starts strictly before a protected span and bleeds into it, trim before protected
            for ps, pe, _ in protected:
                if s < ps < e:
                    e = len(text[:ps].rstrip(" \t"))
                    break
            if s < e and any(c.isalnum() for c in text[s:e]) and not overlaps_protected(s, e, protected):
                valid.append((s, e, rep))
        if not valid:
            return text
        valid.sort(key=lambda x: (x[0], -(x[1] - x[0])))
        chosen: list[tuple[int, int, str]] = []
        last_end = -1
        for s, e, rep in valid:
            if s >= last_end:
                chosen.append((s, e, rep))
                last_end = e
        out: list[str] = []
        cur = 0
        for s, e, rep in chosen:
            out.append(text[cur:s])
            out.append(rep)
            cur = e
            self.identifiers_detected += 1
        out.append(text[cur:])
        return "".join(out)

    def scrub_base64_in_text(self, text: str) -> str:
        def _repl(m: re.Match[str]) -> str:
            tok = m.group(0)
            try:
                raw = base64.b64decode(tok + "=" * (-len(tok) % 4), validate=False)
                decoded = raw.decode("utf-8", errors="strict")
            except (binascii.Error, UnicodeDecodeError, ValueError):
                return tok
            if not decoded or sum(ch.isprintable() or ch in "\r\n\t" for ch in decoded) / len(decoded) < 0.85:
                return tok
            cleaned = self.scrub_text(decoded, decode_b64=False, decode_hex=True)
            if cleaned == decoded:
                return tok
            return base64.b64encode(cleaned.encode("utf-8")).decode("ascii")

        return _B64_RE.sub(_repl, text)

    def scrub_hex_in_text(self, text: str) -> str:
        def _repl(m: re.Match[str]) -> str:
            tok = m.group(0)
            try:
                raw = bytes.fromhex(tok)
                decoded = raw.decode("utf-8", errors="strict")
            except ValueError:
                return tok
            if not decoded or not all(ch.isprintable() or ch in "\r\n\t" for ch in decoded):
                return tok
            cleaned = self.scrub_text(decoded, decode_b64=False, decode_hex=False)
            if cleaned == decoded:
                return tok
            hx = cleaned.encode("utf-8").hex()
            return hx.upper() if tok.isupper() else hx

        return _HEX_RE.sub(_repl, text)

    def scrub_text(self, text: str, decode_b64: bool = True, is_clean_doc: bool = False, decode_hex: bool = True) -> str:
        if not text:
            return text
        if decode_b64 and _B64_RE.search(text):
            text = self.scrub_base64_in_text(text)
        if decode_hex and _HEX_RE.search(text):
            text = self.scrub_hex_in_text(text)

        if is_clean_doc:
            return text

        text = _decode_obfuscated_inline(text)
        protected = find_protected_spans(text)
        folded = fold_digits(text)
        reps: list[tuple[int, int, str]] = []

        # 1. Direct identifiers
        abha_spans: list[tuple[int, int]] = []
        for rx in (_ABHA_NUM_RE, _ABHA_ANCHORED_RE):
            for m in rx.finditer(folded):
                gs, ge = (m.start(1), m.end(1)) if rx is _ABHA_ANCHORED_RE else (m.start(), m.end())
                d_ab = re.sub(r"\D", "", m.group(1) if rx is _ABHA_ANCHORED_RE else m.group(0))
                if len(d_ab) == 14:
                    reps.append((gs, ge, "[ABHA]"))
                    abha_spans.append((gs, ge))
        for m in _ABHA_ADDR_RE.finditer(text):
            reps.append((m.start(), m.end(), "[ABHA_ADDR]"))
        for m in _EMAIL_RE.finditer(text):
            reps.append((m.start(), m.end(), "[EMAIL]"))
        for m in _PAN_RE.finditer(text):
            reps.append((m.start(), m.end(), "[PAN]"))
        for m in _INSURANCE_RE.finditer(text):
            reps.append((m.start(), m.end(), "[INSURANCE_ID]"))
        for m in _AADHAAR_MASKED_RE.finditer(folded):
            reps.append((m.start(), m.end(), "[AADHAAR_MASKED]"))
        for m in _AADHAAR_RE.finditer(folded):
            if any(m.start() < ae and m.end() > as_ for as_, ae in abha_spans):
                continue
            reps.append((m.start(), m.end(), "[AADHAAR]"))
        for m in _PHONE_RE.finditer(folded):
            reps.append((m.start(), m.end(), "[PHONE]"))
        for m in _MRN_CODE_RE.finditer(folded):
            reps.append((m.start(), m.end(), self._patient_placeholder()))
        for m in _MRN_ANCHORED_RE.finditer(folded):
            if any(c.isdigit() for c in m.group(1)):
                reps.append((m.start(1), m.end(1), self._patient_placeholder()))

        # 2. DOBs & Dates (DOB suppressed, clinical dates shifted per patient)
        dob_spans: list[tuple[int, int]] = []
        for m in _DOB_ANCHORED_RE.finditer(folded):
            dob_rep = "[DOB]"
            if not self.suppress_dob:
                d_dob, _ = parse_date_hint(m.group(1), mdy_hint=self.mdy_hint)
                dob_rep = str(d_dob.year) if d_dob else "[DOB]"
            reps.append((m.start(1), m.end(1), dob_rep))
            dob_spans.append((m.start(1), m.end(1)))

        if self.date_shift_days != 0:
            for m in _DATE_TOKEN_RE.finditer(folded):
                # Do not shift DOBs or protected clinical ranges
                if any(m.start() < de and m.end() > ds for ds, de in dob_spans):
                    continue
                if overlaps_protected(m.start(), m.end(), protected):
                    continue
                raw_d = m.group(0)
                d, tag = parse_date_hint(raw_d, mdy_hint=self.mdy_hint)
                if d and 1990 <= d.year <= 2035:
                    shifted = d + dt.timedelta(days=self.date_shift_days)
                    reps.append((m.start(), m.end(), format_shifted_date(shifted, raw_d, tag)))

        # 3. Age generalization in text (e.g. "Age/Sex: 52 Yrs/F", "आयु: 20 वर्ष", "48 Y / F")
        if self.age_band_fn is not None:
            for m in _AGE_SEX_TEXT_RE.finditer(folded):
                grp_idx = 1 if m.group(1) else 3
                age_val = int(m.group(grp_idx))
                if 0 <= age_val <= 120:
                    reps.append((m.start(grp_idx), m.end(grp_idx), self.age_band_fn(age_val)))

        # 4. Addresses & locations
        for m in _HOUSE_RE.finditer(folded):
            reps.append((m.start(), m.end(), "[HOUSE]"))
        for m in _MOHALLA_LATIN_RE.finditer(text):
            reps.append((m.start(), m.end(), "[LOCALITY]"))
        for m in _MOHALLA_DEVA_RE.finditer(text):
            reps.append((m.start(), m.end(), "[LOCALITY]"))
        for m in _ADDR_WARD_RE.finditer(text):
            if not overlaps_protected(m.start(), m.end(), protected):
                reps.append((m.start(), m.end(), "[LOCALITY]"))
        for m in _LANDMARK_LATIN_RE.finditer(text):
            reps.append((m.start(), m.end(), "[LANDMARK]"))
        for m in _LANDMARK_DEVA_RE.finditer(text):
            reps.append((m.start(), m.end(), "[LANDMARK]"))
        for m in _VILLAGE_LATIN_RE.finditer(text):
            reps.append((m.start(1), m.end(1), "[VILLAGE]"))
        for m in _ADDR_LOC_TAIL_RE.finditer(text):
            reps.append((m.start(1), m.end(1), "[VILLAGE]"))
        for m in _VILLAGE_DEVA_RE.finditer(text):
            reps.append((m.start(1), m.end(1), "[VILLAGE]"))
        for m in _TEHSIL_LATIN_RE.finditer(text):
            reps.append((m.start(), m.end(), "[TEHSIL]"))
        for m in _TEHSIL_DEVA_RE.finditer(text):
            reps.append((m.start(), m.end(), "[TEHSIL]"))
        if self.suppress_pin:
            for m in _PIN_RE.finditer(folded):
                if not overlaps_protected(m.start(), m.end(), protected):
                    reps.append((m.start(), m.end(), "[PIN]"))
        if not self.keep_district:
            for m in re.finditer(
                r"(?:\bDistt?\.?\s*[:\-]?\s*|\bDistrict\s*[:\-]?\s*|जिला\s*[:\-]?\s*)"
                r"([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?|[\u0900-\u097f]+)",
                text,
                re.IGNORECASE,
            ):
                reps.append((m.start(1), m.end(1), "[REGION]"))

        # 5. Anchored patient, mention, & relative names
        for m in _PATIENT_LABEL_LATIN_RE.finditer(text):
            nm = _clean_captured_name(m.group(1))
            if nm:
                end = m.start(1) + len(nm)
                reps.append((m.start(1), end, self._patient_placeholder()))
        for m in _MENTION_LABEL_LATIN_RE.finditer(text):
            nm = _clean_captured_name(m.group(1))
            if nm:
                end = m.start(1) + len(nm)
                reps.append((m.start(1), end, "[NAME]"))
        for m in _VISITOR_LINE_RE.finditer(text):
            nm = _clean_captured_name(m.group(1))
            if nm:
                end = m.start(1) + len(nm)
                reps.append((m.start(1), end, "[NAME]"))
        for m in _PATIENT_LABEL_DEVA_RE.finditer(text):
            nm = _clean_captured_name(m.group(1))
            if nm:
                end = m.start(1) + len(nm)
                reps.append((m.start(1), end, self._patient_placeholder()))
        for m in _RELATIVE_LABEL_LATIN_RE.finditer(text):
            nm = _clean_captured_name(m.group(1))
            if nm:
                end = m.start(1) + len(nm)
                reps.append((m.start(1), end, "[RELATIVE]"))
        for m in _RELATIVE_LABEL_DEVA_RE.finditer(text):
            grp = 1 if m.group(1) else 2
            nm = _clean_captured_name(m.group(grp))
            if nm:
                end = m.start(grp) + len(nm)
                reps.append((m.start(grp), end, "[RELATIVE]"))
        for m in _FRAG_REL_RE.finditer(text):
            reps.append((m.start(1), m.end(1), self._patient_placeholder()))
            reps.append((m.start(3), m.end(3), "[RELATIVE]"))
        for m in _WHATSAPP_SENDER_RE.finditer(text):
            reps.append((m.start(1), m.end(1), "[RELATIVE]"))
        for m in _HONORIFIC_LATIN_RE.finditer(text):
            nm = _clean_captured_name(m.group(1))
            if nm and not all(normalize_for_match(w) in CLINICAL_AND_COMMON_WORDS for w in nm.split()):
                reps.append((m.start(1), m.end(2), self._patient_placeholder()))
        for m in _HONORIFIC_DEVA_RE.finditer(text):
            nm = _clean_captured_name(m.group(1))
            if nm:
                reps.append((m.start(1), m.end(2), self._patient_placeholder()))
        for m in _HINGLISH_SUBJ_RE.finditer(text):
            nm = _clean_captured_name(m.group(1))
            if nm and normalize_for_match(nm) not in CLINICAL_AND_COMMON_WORDS:
                reps.append((m.start(1), m.end(1), self._patient_placeholder()))
        for m in _DEVA_SUBJ_RE.finditer(text):
            nm = _clean_captured_name(m.group(1))
            if nm and nm not in CLINICAL_AND_COMMON_WORDS:
                reps.append((m.start(1), m.end(1), self._patient_placeholder()))
        for m in _POSSESSIVE_ATTENDANT_RE.finditer(text):
            reps.append((m.start(1), m.end(1), self._patient_placeholder()))
        for m in _AGE_SLASH_NAME_RE.finditer(text):
            nm = _clean_captured_name(m.group(1))
            if nm:
                reps.append((m.start(1), m.end(1), self._patient_placeholder()))

        # 6. Dynamic dataset lexicon sweep (catches cross-script & unanchored known names/villages)
        self._sweep_lexicon(text, reps, protected)

        # 7. Classical ML name classifier sweep (catches unseen names & planted canaries)
        geo_words = frozenset(self.lex.districts_norm | self.lex.tehsils_norm | self.lex.districts_deva)
        doc_person_tokens: set[str] = set()
        for s, e, _script in self.ner.predict_name_spans(text, protected, non_person_words=geo_words):
            reps.append((s, e, "[NAME]"))
            span_toks = canonicalize_name_tokens(text[s:e], drop_honorifics=True)
            if len(span_toks) >= 2:
                for tok in span_toks:
                    if len(tok) >= 4 and tok not in CLINICAL_AND_COMMON_WORDS and tok not in geo_words:
                        doc_person_tokens.add(tok)

        # Document-local single-token repeat sweep (catches abbreviated repeats like "Entity: Raghav" after "Raghav Mehta")
        if doc_person_tokens:
            for m in re.finditer(r"\b[A-Z][a-z]{3,20}\b", text):
                if overlaps_protected(m.start(), m.end(), protected):
                    continue
                low = normalize_for_match(m.group(0))
                if low in doc_person_tokens and low not in CLINICAL_AND_COMMON_WORDS and low not in geo_words:
                    reps.append((m.start(), m.end(), "[NAME]"))
            if has_devanagari(text):
                for m in re.finditer(r"[\u0900-\u097f]{2,20}", text):
                    if overlaps_protected(m.start(), m.end(), protected):
                        continue
                    lat_toks = canonicalize_name_tokens(m.group(0), drop_honorifics=True)
                    if lat_toks and lat_toks[0] in doc_person_tokens:
                        reps.append((m.start(), m.end(), "[NAME]"))

        return self._apply_replacements(text, reps, protected)

    def _sweep_lexicon(
        self,
        text: str,
        reps: list[tuple[int, int, str]],
        protected: list[tuple[int, int, str]],
    ) -> None:
        geo_words = self.lex.districts_norm | self.lex.tehsils_norm
        # Match multi-word Latin capitalized spans and Devanagari multi-word spans against lexicon
        for m in re.finditer(r"\b[A-Z][a-zA-Z.'-]*(?:\s+[A-Z][a-zA-Z.'-]*){1,2}\b", text):
            if overlaps_protected(m.start(), m.end(), protected):
                continue
            vnorm = normalize_for_match(m.group(0))
            if vnorm in geo_words:
                continue
            cand_norm = " ".join(canonicalize_name_tokens(m.group(0), drop_honorifics=True))
            if cand_norm in self.lex.full_names_norm:
                reps.append((m.start(), m.end(), self._patient_placeholder()))
            elif vnorm in self.lex.villages_norm:
                reps.append((m.start(), m.end(), "[VILLAGE]"))

        # Single-word village or known patient first-name only when standalone capitalized & non-clinical
        for m in re.finditer(r"\b[A-Z][a-z]{3,20}\b", text):
            if overlaps_protected(m.start(), m.end(), protected):
                continue
            low = normalize_for_match(m.group(0))
            if low in CLINICAL_AND_COMMON_WORDS or low in geo_words:
                continue
            if low in self.lex.villages_norm:
                reps.append((m.start(), m.end(), "[VILLAGE]"))
            elif low in self.lex.given_names_norm:
                reps.append((m.start(), m.end(), self._patient_placeholder()))

        if has_devanagari(text):
            for m in re.finditer(r"[\u0900-\u097f]+(?:\s+[\u0900-\u097f]+){0,2}", text):
                if overlaps_protected(m.start(), m.end(), protected):
                    continue
                seg = m.group(0).strip()
                if seg in self.lex.districts_deva:
                    continue
                if seg in self.lex.full_names_deva:
                    reps.append((m.start(), m.end(), self._patient_placeholder()))
                elif seg in self.lex.villages_deva:
                    reps.append((m.start(), m.end(), "[VILLAGE]"))
                else:
                    vlat = normalize_for_match(transliterate_to_latin(seg))
                    if vlat in geo_words:
                        continue
                    lat_tokens = canonicalize_name_tokens(seg, drop_honorifics=True)
                    if len(lat_tokens) >= 2 and " ".join(lat_tokens) in self.lex.full_names_norm:
                        reps.append((m.start(), m.end(), self._patient_placeholder()))
                    elif vlat in self.lex.villages_norm:
                        reps.append((m.start(), m.end(), "[VILLAGE]"))
