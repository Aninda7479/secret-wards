"""Lightweight offline classical ML (Averaged Perceptron) name detector for Latin & Devanagari spans."""
from __future__ import annotations

import json
import re
from pathlib import Path

from .context import CLINICAL_AND_COMMON_WORDS, overlaps_protected
from .scripts import has_devanagari, normalize_for_match, transliterate_to_latin

_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9.'-]*|[\u0900-\u097f]+(?:\.[\u0900-\u097f]+)*|\d+")

_COMMON_NON_PERSON_ENGLISH: frozenset[str] = CLINICAL_AND_COMMON_WORDS | frozenset({
    "the", "and", "or", "for", "with", "from", "by", "of", "in", "on", "at", "to", "as",
    "is", "was", "were", "are", "be", "been", "has", "have", "had", "will", "would", "can",
    "this", "that", "these", "those", "it", "its", "his", "her", "their", "our", "your",
    "no", "not", "nil", "none", "all", "any", "each", "both", "after", "before", "during",
    "under", "above", "below", "near", "opp", "opposite", "behind", "front", "next", "last",
    "first", "new", "old", "high", "low", "normal", "positive", "negative", "active",
    "final", "current", "finished", "completed", "approved", "pending", "settled", "closed",
    "generated", "exported", "prepared", "received", "witnessed", "called", "raised",
    "informed", "treated", "advised", "referred", "reviewed", "taken", "given", "done",
    "seen", "found", "unknown", "unspecified", "other", "misc", "clean", "total", "mean",
    "date", "time", "month", "year", "week", "today", "yesterday", "morning", "night",
    "bed", "room", "floor", "block", "sector", "phase", "line", "type", "code", "value",
    "status", "system", "module", "version", "schema", "bundle", "entry", "resource",
    "title", "section", "text", "display", "system", "intent", "class", "period", "start",
    "end", "source", "country", "state", "city", "district", "tehsil", "village", "mohalla",
    "house", "makan", "street", "road", "lane", "colony", "nagar", "basti", "bazar", "tola",
    "mandir", "masjid", "gurudwara", "temple", "school", "tanki", "bhawan", "chowk",
    "kalan", "khurd", "pur", "ganj", "garh", "dih", "mau", "khera", "purwa",
    "table", "column", "row", "file", "files", "doc", "page", "pages", "part", "item",
    "follow", "up", "diet", "rest", "care", "home", "visit", "visits", "check", "test",
    "good", "fine", "better", "worse", "well", "ok", "okay", "yes", "please", "thank",
    "thanks", "sir", "madam", "dear", "hello", "hi", "regards", "note", "notes", "notice",
    "consent", "form", "helpdesk", "query", "billing", "claim", "claims", "insurance",
    "policy", "package", "amount", "inr", "rs", "rupees", "card", "verify", "identity",
    "allergic", "sulfa", "drugs", "drug", "arrival", "sent", "emergency", "outpatient",
    "inpatient", "charitable", "multispeciality", "diagnostics", "pathology", "medical",
    "surgical", "clinical", "research", "public", "health", "national", "indian", "govt",
    "government", "rural", "urban", "north", "south", "east", "west", "central",
    "entity", "record", "records", "field", "fields", "label", "labels", "alias", "alt",
    "header", "subject", "client", "clients", "covid", "covid19", "b12", "sars",
    # Devanagari common prose / stop words
    "का", "की", "के", "को", "में", "से", "ने", "पर", "और", "या", "है", "हैं", "था", "थी",
    "थे", "हो", "गया", "गई", "रहा", "रहे", "रही", "नहीं", "अब", "भी", "बाद", "पहले",
    "पास", "पीछे", "सामने", "द्वारा", "साथ", "लिए", "दिया", "गए", "करें", "कृपया",
    "प्रकार", "सं.", "नं.", "दिनांक", "स्थान", "विभाग", "वार्ड", "बेड", "दवा", "दवाइयां",
    "सलाह", "जांच", "रिपोर्ट", "रक्त", "दबाव", "सामान्य", "स्थिर", "भोजन", "नमक", "कम",
})

_LEFT_PERSON_CUES = frozenset({
    "name", "patient", "pt", "attendant", "guardian", "relative", "father", "mother",
    "husband", "wife", "spouse", "son", "daughter", "witnessed", "called", "raised",
    "reported", "s/o", "d/o", "w/o", "c/o", "mr", "mrs", "ms", "smt", "shri", "kumari",
    "नाम", "मरीज़", "रोगी", "पिता", "पति", "माता", "परिचर",
})

_RIGHT_PERSON_CUES = frozenset({
    "ji", "sahab", "saheb", "bhai", "bhaiya", "didi", "behenji", "amma", "babu",
    "ka", "ki", "ke", "ko", "ne", "s/o", "d/o", "w/o", "yrs", "yr", "y", "age",
    "male", "female", "m", "f", "attendant", "mob", "mobile", "phone", "uhid", "mrn",
    "को", "का", "की", "के", "जी", "साहब", "भाई", "दीदी", "आयु", "वर्ष", "पुत्र", "पुत्री", "पत्नी",
})


def is_eligible_name_token(tok: str) -> bool:
    clean = tok.strip(".,:;()[]{}\"'")
    if len(clean) < 2:
        return False
    if has_devanagari(clean):
        if clean in _COMMON_NON_PERSON_ENGLISH:
            return False
        lat = normalize_for_match(transliterate_to_latin(clean))
        if lat in _COMMON_NON_PERSON_ENGLISH:
            return False
        return True
    if not clean[0].isalpha():
        return False
    if any(ch.isdigit() for ch in clean):
        return False
    # Must be capitalized or all-uppercase (not normal lowercase prose word)
    if not (clean[0].isupper()):
        return False
    low = normalize_for_match(clean).strip(".")
    if not low or low in _COMMON_NON_PERSON_ENGLISH:
        return False
    # Reject medical/code abbreviations like BP, RBS, IV, OD, BD, TSH, WBC, MD, MS, UP, IPD, ASHA
    if clean.isupper() and len(clean) <= 4 and low not in {"ram", "om", "dev", "das", "lal", "pal", "rai", "sen", "roy", "ali", "beg", "nur", "rita", "sita", "gita", "rina", "mina", "tina", "bano", "devi", "rani", "kaur"}:
        return False
    return True


def extract_token_features(
    tokens: list[tuple[str, int, int]],
    idx: int,
    text: str,
) -> dict[str, float]:
    """Compute lightweight lexical, n-gram, and contextual features for token[idx]."""
    tok, start, end = tokens[idx]
    clean = tok.strip(".,:;()[]{}\"'")
    deva = has_devanagari(clean)
    lat = normalize_for_match(transliterate_to_latin(clean)) if deva else normalize_for_match(clean)
    lat_alpha = re.sub(r"[^a-z]", "", lat)

    feats: dict[str, float] = {"bias": 1.0}
    if deva:
        feats["script=deva"] = 1.0
    else:
        feats["script=latin"] = 1.0
        feats[f"title={clean[0].isupper()}"] = 1.0
        feats[f"upper={clean.isupper()}"] = 1.0

    # Length bucket
    feats[f"len={min(len(lat_alpha), 12)}"] = 1.0

    # Phonetic character n-grams (generalize across unseen Indian names)
    if len(lat_alpha) >= 2:
        feats[f"pre2={lat_alpha[:2]}"] = 1.0
        feats[f"suf2={lat_alpha[-2:]}"] = 1.0
    if len(lat_alpha) >= 3:
        feats[f"pre3={lat_alpha[:3]}"] = 1.0
        feats[f"suf3={lat_alpha[-3:]}"] = 1.0
    if len(lat_alpha) >= 4:
        feats[f"suf4={lat_alpha[-4:]}"] = 1.0

    # Vowel/consonant structure (Indian names tend to alternate C/V cleanly)
    vowels = sum(1 for c in lat_alpha if c in "aeiou")
    if lat_alpha:
        ratio_bucket = int(round(4.0 * vowels / len(lat_alpha)))
        feats[f"vratio={ratio_bucket}"] = 1.0

    # Left context
    if idx > 0:
        ptok, _, pend = tokens[idx - 1]
        between = text[pend:start]
        pnorm = normalize_for_match(ptok).strip(".,:;")
        feats[f"prev={pnorm}"] = 1.0
        if ":" in between:
            feats["after_colon"] = 1.0
        if pnorm in _LEFT_PERSON_CUES:
            feats["prev_cue"] = 1.0
        if is_eligible_name_token(ptok) and "\n" not in between and len(between) <= 3:
            feats["pair_prev_eligible"] = 1.0
    else:
        feats["bos"] = 1.0

    # Right context
    if idx + 1 < len(tokens):
        ntok, nstart, _ = tokens[idx + 1]
        between = text[end:nstart]
        nnorm = normalize_for_match(ntok).strip(".,:;")
        feats[f"next={nnorm}"] = 1.0
        if nnorm in _RIGHT_PERSON_CUES:
            feats["next_cue"] = 1.0
        if "(" in between:
            feats["before_paren"] = 1.0
        if is_eligible_name_token(ntok) and "\n" not in between and len(between) <= 3:
            feats["pair_next_eligible"] = 1.0
    else:
        feats["eos"] = 1.0

    return feats


class ClassicalNameClassifier:
    """Averaged Perceptron scorer over token/context features (no LLM, ~50 KB JSON weights)."""

    def __init__(self, weights: dict[str, float] | None = None, threshold: float = 1.8) -> None:
        self.weights: dict[str, float] = weights or {}
        self.threshold = threshold

    @classmethod
    def load_default(cls) -> ClassicalNameClassifier:
        wpath = Path(__file__).resolve().parent / "ner_weights.json"
        if not wpath.is_file():
            return cls({})
        payload = json.loads(wpath.read_text(encoding="utf-8"))
        return cls(
            weights=payload.get("weights", {}),
            threshold=float(payload.get("threshold", 1.8)),
        )

    def score_token(self, tokens: list[tuple[str, int, int]], idx: int, text: str) -> float:
        feats = extract_token_features(tokens, idx, text)
        return sum(self.weights.get(k, 0.0) * v for k, v in feats.items())

    def _is_non_person(self, span_text: str, non_person_words: frozenset[str]) -> bool:
        if not non_person_words:
            return False
        norm = normalize_for_match(span_text)
        if norm in non_person_words:
            return True
        if has_devanagari(span_text):
            return normalize_for_match(transliterate_to_latin(span_text)) in non_person_words
        return False

    def predict_name_spans(
        self,
        text: str,
        protected: list[tuple[int, int, str]],
        non_person_words: frozenset[str] = frozenset(),
    ) -> list[tuple[int, int, str]]:
        """Return candidate person-name spans [(start, end, script)] from classical ML scoring."""
        if not self.weights or not text.strip():
            return []
        tokens = [(m.group(0), m.start(), m.end()) for m in _TOKEN_RE.finditer(text)]
        if not tokens:
            return []

        eligible = [
            is_eligible_name_token(tok)
            and not overlaps_protected(s, e, protected)
            and not self._is_non_person(tok, non_person_words)
            for tok, s, e in tokens
        ]
        # Allow an alphanumeric canary token (e.g. CanaryZ99) only when directly preceded by a person label cue
        for idx, (tok, s, e) in enumerate(tokens):
            if eligible[idx] or idx == 0:
                continue
            clean = tok.strip(".,:;()[]{}\"'")
            low = normalize_for_match(clean).strip(".")
            if (
                clean[:1].isupper()
                and sum(c.isalpha() for c in clean) >= 3
                and low not in _COMMON_NON_PERSON_ENGLISH
                and not overlaps_protected(s, e, protected)
                and not self._is_non_person(clean, non_person_words)
                and normalize_for_match(tokens[idx - 1][0]).strip(".,:;") in _LEFT_PERSON_CUES
                and "\n" not in text[tokens[idx - 1][2]:s]
            ):
                eligible[idx] = True

        scores = [
            self.score_token(tokens, i, text) if eligible[i] else -99.0
            for i in range(len(tokens))
        ]

        spans: list[tuple[int, int, str]] = []
        i = 0
        n = len(tokens)
        while i < n:
            if not eligible[i]:
                i += 1
                continue
            # Check for contiguous 2-3 token eligible span separated by single space/tab (never bridge double-space columns)
            if i + 1 < n and eligible[i + 1]:
                between = text[tokens[i][2]:tokens[i + 1][1]]
                if between in (" ", "\t"):
                    j = i + 1
                    while j + 1 < n and eligible[j + 1] and j - i < 2:
                        b2 = text[tokens[j][2]:tokens[j + 1][1]]
                        if b2 in (" ", "\t"):
                            j += 1
                        else:
                            break
                    avg_score = sum(scores[i:j + 1]) / (j - i + 1)
                    if avg_score >= self.threshold * 0.75:
                        s, e = tokens[i][1], tokens[j][2]
                        while e > s and text[e - 1] in ".,:;":
                            e -= 1
                        if e > s and not overlaps_protected(s, e, protected) and not self._is_non_person(text[s:e], non_person_words):
                            script = "deva" if has_devanagari(text[s:e]) else "latin"
                            spans.append((s, e, script))
                        i = j + 1
                        continue
            # Single token only if strongly supported by context cues + classifier score
            if scores[i] >= self.threshold + 1.0:
                prev_cue = i > 0 and normalize_for_match(tokens[i - 1][0]).strip(".,:;") in _LEFT_PERSON_CUES
                next_cue = i + 1 < n and normalize_for_match(tokens[i + 1][0]).strip(".,:;") in _RIGHT_PERSON_CUES
                if prev_cue or next_cue:
                    s, e = tokens[i][1], tokens[i][2]
                    while e > s and text[e - 1] in ".,:;":
                        e -= 1
                    if e > s and not overlaps_protected(s, e, protected) and not self._is_non_person(text[s:e], non_person_words):
                        script = "deva" if has_devanagari(text[s:e]) else "latin"
                        spans.append((s, e, script))
            i += 1
        return spans
