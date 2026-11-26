"""Clinical context guard: protects doctors, eponyms, C/O complaints, doses, vitals, labs, and hospital wards."""
from __future__ import annotations

import re

# Doctor titles in Latin and Devanagari
_DOC_LATIN_RE = re.compile(
    r"\bDr\.?\s+[A-Z][a-zA-Z.'-]*(?:\s+[A-Z][a-zA-Z.'-]*){0,3}"
    r"(?:\s*\((?:MD|MS|DM|MCh|MBBS|DNB|PhD|BAMS|BHMS)[^)]*\))?",
)
# Careful not to match trailing narrative verbs as part of doctor's name
_DOC_TRAILING_STOP = {
    "reviewed", "advised", "prescribed", "ordered", "saw", "examined", "discharged",
    "referred", "noted", "took", "is", "was", "has", "will", "for", "on", "at", "in", "and",
}
_DOC_DEVA_RE = re.compile(
    r"डॉ\.?\s+[\u0900-\u097f]+(?:\s+[\u0900-\u097f]+){0,2}"
    r"(?:\s*\([^)]*\))?",
)

# Disease eponyms (e.g. "Addison's disease", "Parkinson's disease", "Bell's palsy")
_EPONYM_RE = re.compile(
    r"\b[A-Za-z][a-zA-Z-]{2,20}(?:'s|s')\s+"
    r"(?:disease|syndrome|palsy|sign|phenomenon|fracture|triad|tetralogy|"
    r"lymphoma|sarcoma|anemia|anaemia|chorea|neuralgia|murmur|reflex|crisis)\b",
    re.IGNORECASE,
)

# K/C/O and H/O clinical history lines/clauses (up to sentence boundary or PII cue)
_KHCO_RE = re.compile(
    r"\b(?:N/?K/?C/?O|K/C/O|H/O|F/H/O|R/O)\s*:?\s*"
    r"(?:(?!(?:\b(?:Attendant|Patient|Mob|Mobile|Phone|Tel|S/o|D/o|W/o)\b))[^.;\n])+",
    re.IGNORECASE,
)

# Symptom/complaint indicators that distinguish "C/O fever" from "C/O Ramesh"
_COMPLAINT_CUE_WORDS = {
    "fever", "bukhar", "pain", "dard", "ache", "cough", "khansi", "cold",
    "headache", "giddiness", "chakkar", "vomiting", "ulti", "nausea", "loose",
    "stools", "diarrhoea", "diarrhea", "breathlessness", "dyspnea", "dyspnoea",
    "weakness", "fatigue", "swelling", "edema", "oedema", "rash", "bleeding",
    "burning", "micturition", "chest", "abdomen", "abdominal", "throat", "joint",
    "body", "high", "low", "recurrent", "acute", "chronic", "exertion", "since",
    "for", "from", "nil", "no", "days", "day", "wks", "weeks", "week", "months",
    "hrs", "hours", "yrs", "years", "din", "hafte", "mahine",
    "बुखार", "दर्द", "खांसी", "चक्कर", "उल्टी", "कमजोरी", "सांस", "दस्त",
}
_CO_CLAUSE_RE = re.compile(r"(?<![A-Za-z/])C/O\s*:?\s*([^.;\n]+)", re.IGNORECASE)

# Hospital ward / bed tags (e.g., "Ward 8 (Medicine)", "Ward: 4 (Medicine)")
_HOSPITAL_WARD_RE = re.compile(
    r"\bWard\s*:?\s*\d+(?:\s*\((?:Medicine|Surgery|Pulmonology|Neurology|Nephrology|"
    r"Cardiology|Pediatrics|Paediatrics|Obstetrics|Gynaecology|Orthopaedics|ICU|NICU|Emergency|"
    r"General|Isolation|Private|Male|Female)[^)]*\))?",
    re.IGNORECASE,
)
_ADDRESS_CONTEXT_HINT_RE = re.compile(
    r"(?i)(?:Address|पता|H\.?\s*No\.?|House|Makan|मकान|Mohalla|मोहल्ला|C/O|Tehsil|तहसील|Distt\.?|जिला|Pin|Vill\.?|Gram|ग्राम)"
)

# Hospital / lab institution names (protected structurally by institutional suffix, never hardcoded by name)
_FACILITY_RE = re.compile(
    r"\b(?:[A-Z][a-zA-Z'-]+\s+){1,4}"
    r"(?:(?i:Multispeciality\s+Hospital|Charitable\s+Hospital|"
    r"In-?house\s+Lab(?:oratory)?|Medical\s+Cent(?:re|er)|Health\s+Cent(?:re|er)|"
    r"Gramin\s+Kendra|Swasthya\s+Kendra|Apex\s+Institute|Medical\s+Institute|"
    r"Medical\s+College|Medical\s+Trust|Polyclinic|"
    r"Nursing\s+Home|Hospital|Seva\s+Sadan|Diagnostics|Pathology|Labs?|Clinic|Kendra|Institute)"
    r"|(?i:District\s+Hospital)(?:\s+[A-Z][a-zA-Z-]+)?)"
    r"(?:\s*\([A-Z][a-zA-Z\s-]{2,30}\))?",
)
_FACILITY_DEVA_RE = re.compile(
    r"[\u0900-\u097f]+(?:\s+[\u0900-\u097f]+){0,3}\s+"
    r"(?:अस्पताल|चिकित्सालय|सेवा\s+सदन|हॉस्पिटल|डायग्नोस्टिक्स|लैब्स?)",
)

# Diagnosis lines in discharge summaries (never patient names; protects English & Hindi disease names)
_DIAGNOSIS_LINE_RE = re.compile(
    r"(?im)^[ \t]*(?:Diagnosis|निदान)\s*:\s*[^\n]+",
)

# Doses, frequencies, vitals, labs, ranges, ICD-10, LOINC, PMJAY package codes
_DOSE_FREQ_VITAL_RE = re.compile(
    r"(?i)"
    r"(?:\b\d+(?:\.\d+)?(?:\s*/\s*\d+(?:\.\d+)?)?\s*(?:mg/dL|mmol/L|mIU/L|g/dL|ng/mL|pg/mL|U/L|mg|mcg|ug|gm|g|ml|mL|IU|units?|puffs?|drops?|tabs?|caps?|sachets?|mmHg|%)\b)"
    r"|(?:\b[0-2]-[0-2]-[0-2]\b)"
    r"|(?:\b(?:BP|Pulse|Temp|SpO2|RR|RBS|HbA1c|Hb|WBC|TSH|Cr)\s*[:=]?\s*\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?(?:\s*(?:mmHg|/min|°?[FC]|%|mg/dL|g/dL|mmol/L|mIU/L|/uL))?)"
    r"|(?:\b(?:Dolo|Paracetamol|Tab|Cap|Inj|Syp|Inh|ORS)\s+\d+(?:\.\d+)?(?:\s*(?:BD|OD|TDS|QID|SOS|HS|IV|IM))?(?:\s*x\s*\d+\s*(?:days?|wks?|weeks?|months?))?)"
    r"|(?:\b(?:BD|OD|TDS|QID|SOS)\s*x\s*\d+\s*(?:days?|wks?|weeks?|months?)\b)"
    # Lab reference ranges: avoid matching hyphenated MRNs (XX-YYYY-NNNNN), ABHA (91-XXXX-), or 5-5 Indian phones
    r"|(?:(?<![A-Za-z0-9-])(?!91-\d{4}-)(?![6-9]\d{4}-\d{5}\b)(?!20\d{2}-\d{4,}\b)\d+(?:\.\d+)?-\d+(?:\.\d+)?(?![A-Za-z0-9-]))"
    r"|(?:\b(?:ICD-10|LOINC|SNOMED)\b)"
    r"|(?:\b[A-Z]\d{2}(?:\.\d{1,2})?\b)"
    r"|(?:\b\d{3,5}-\d\b)"
    r"|(?-i:\b[A-Z]{2}\d{3}[A-Z]\b)"
    r"|(?-i:\bASHA(?:\s+(?:workers?|didi))?\b)"
)

# Non-person medical, clinical, administrative, and geography words
CLINICAL_AND_COMMON_WORDS: frozenset[str] = frozenset({
    # Clinical & anatomy
    "patient", "opd", "ipd", "uhid", "mrn", "reg", "registration", "discharge", "summary",
    "admission", "admitted", "discharged", "history", "complaints", "complaint", "presenting",
    "diagnosis", "diagnoses", "course", "hospital", "ward", "bed", "consultant", "doctor",
    "dr", "reviewed", "attendant", "advice", "adv", "review", "after", "weeks", "week",
    "days", "day", "months", "month", "years", "year", "yrs", "yr", "dob", "age", "sex",
    "gender", "male", "female", "mobile", "mob", "phone", "tel", "contact", "address",
    "email", "aadhaar", "aadhar", "abha", "pan", "policy", "pmjay", "bill", "claim",
    "vitals", "vital", "pulse", "temp", "spo2", "weight", "bp", "rbs", "hba1c",
    "haemoglobin", "hemoglobin", "creatinine", "platelet", "count", "sodium", "wbc", "tsh",
    "random", "blood", "sugar", "serum", "total", "routine", "panel", "test", "result",
    "unit", "range", "reference", "sample", "collected", "reported", "referred", "remarks",
    "medicine", "surgery", "pulmonology", "neurology", "nephrology", "cardiology",
    "orthopaedics", "obstetrics", "gynaecology", "paediatrics", "pediatrics", "emergency",
    "dengue", "typhoid", "malaria", "tuberculosis", "tb", "addison", "addisons", "parkinson",
    "parkinsons", "bell", "bells", "crohn", "crohns", "wilson", "wilsons", "cushing",
    "hodgkin", "graves", "hypertension", "diabetes", "mellitus", "hypothyroidism",
    "anaemia", "anemia", "pneumonia", "asthma", "copd", "rabies", "leishmaniasis", "kala",
    "azar", "gastroenteritis", "colitis", "urinary", "tract", "infection", "disease",
    "fever", "bukhar", "cough", "khansi", "pain", "headache", "giddiness", "chakkar",
    "weakness", "generalised", "generalized", "stable", "condition", "conservative",
    "conservatively", "treated", "diet", "low", "salt", "diabetic", "continue", "tab",
    "cap", "inj", "inh", "syp", "sachet", "amlodipine", "artesunate", "atorvastatin",
    "azithromycin", "ceftriaxone", "doxycycline", "glimepiride", "insulin", "glargine",
    "ferrous", "sulphate", "folic", "acid", "levodopa", "carbidopa", "levothyroxine",
    "metformin", "ors", "pantoprazole", "paracetamol", "ramipril", "rifampicin",
    "isoniazid", "salbutamol", "inhaler", "telmisartan", "dolo", "nsaid", "nsaids",
    "appendicectomy", "caesarean", "section", "cataract", "phacoemulsification",
    "haemodialysis", "session", "inguinal", "hernia", "repair", "laparoscopic",
    "cholecystectomy", "whipple", "procedure", "pancreaticoduodenectomy", "deep", "brain",
    "stimulation", "surgical", "consent", "referral", "letter", "forwarded", "attachment",
    "nursing", "notes", "note", "next", "morning", "evening", "round", "visitor", "log",
    "ambulance", "trip", "oxygen", "given", "en", "route", "helpdesk", "tickets", "ticket",
    "billing", "query", "closed", "pending", "approved", "settled", "report", "diagnostic",
    "protocol", "management", "formulary", "census", "worker", "workers", "nodal",
    "officer", "loinc", "icd", "snomed", "fhir", "bundle", "composition", "encounter",
    "observation", "medication", "request", "practitioner", "organization", "document",
    "multispeciality", "charitable", "district", "diagnostics", "pathology",
    "labs", "lab", "clinic", "inhouse", "centre", "center", "lims", "ehospital",
    "gramin", "kendra", "institute", "apex", "polyclinic", "trust", "anganwadi", "vertigo",
    "his", "exports", "export", "it", "cell", "research", "data",
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december", "jan", "feb", "mar",
    "apr", "jun", "jul", "aug", "sep", "oct", "nov", "dec", "mon", "tue", "wed", "thu",
    "fri", "sat", "sun",
    # General Hindi/Hinglish pronouns, particles, and symptom descriptors (never person names)
    "koi", "kuch", "ho", "to", "call", "karo", "lena", "hai", "ka", "ki", "ke", "ko",
    "se", "ne", "ab", "abhi", "bhi", "high", "theek", "kam", "li", "diya", "rahe", "raha",
    "rahi", "ulti", "band", "gayi", "time", "pe", "le", "sugar", "control", "nahi",
    "gaya", "bhaiya", "unknown", "unspecified", "completed", "att",
    "uttar", "pradesh", "up", "india", "in",
    # Clinical & admin words (English + Devanagari)
    "essential", "primary", "secondary", "chronic", "acute", "severe", "mild", "moderate",
    "stage", "type", "treated", "presentation", "presenting", "review",
    "उच्च", "रक्तचाप", "मधुमेह", "किडनी", "पुरानी", "बीमारी", "रोग", "टाइप", "हृदय",
    "प्रकार", "लक्षण", "दवाइयां", "दवाई", "गंभीर",
    "मरीज़", "रोगी", "नाम", "पिता", "पति", "माता", "आयु", "वर्ष", "महिला", "पुरुष",
    "पंजीकरण", "आईपीडी", "पता", "मकान", "ग्राम", "गांव", "गाँव", "तहसील", "जिला",
    "मोबाइल", "भर्ती", "छुट्टी", "तारीख", "निदान", "दिन", "हफ़्ते", "सप्ताह", "महीने",
    "बुखार", "खांसी", "चक्कर", "पेट", "दर्द", "दमा", "निमोनिया", "मलेरिया", "टीबी",
    "फेफड़ों", "पेशाब", "संक्रमण", "रेबीज़", "सीओपीडी", "काला", "अज़ार", "ओपीडी", "पर्चा",
    "डिस्चार्ज", "सारांश", "मंदिर", "मस्जिद", "गुरुद्वारा", "गुरुद्वारे", "पंचायत", "भवन",
    "पास", "पीछे", "सामने",
})


def _trim_doctor_span(text: str, start: int, end: int) -> int:
    """Trim trailing non-name verbs like 'reviewed' from a matched Dr. span."""
    seg = text[start:end]
    # Keep degree suffix intact if present
    paren_idx = seg.find("(")
    head = seg[:paren_idx] if paren_idx != -1 else seg
    tail = seg[paren_idx:] if paren_idx != -1 else ""
    parts = head.split()
    while len(parts) > 2 and parts[-1].lower().rstrip(".,;:") in _DOC_TRAILING_STOP:
        parts.pop()
    rebuilt = " ".join(parts) + (" " + tail.strip() if tail.strip() else "")
    return start + len(rebuilt.rstrip())


def find_protected_spans(text: str) -> list[tuple[int, int, str]]:
    """Return merged non-overlapping (start, end, kind) spans that must NOT be redacted."""
    spans: list[tuple[int, int, str]] = []
    for m in _DOC_LATIN_RE.finditer(text):
        end = _trim_doctor_span(text, m.start(), m.end())
        spans.append((m.start(), end, "doctor"))
    for m in _DOC_DEVA_RE.finditer(text):
        spans.append((m.start(), m.end(), "doctor"))
    for m in _EPONYM_RE.finditer(text):
        spans.append((m.start(), m.end(), "eponym"))
    for m in _KHCO_RE.finditer(text):
        spans.append((m.start(), m.end(), "history"))
    for m in _CO_CLAUSE_RE.finditer(text):
        body = m.group(1).strip()
        words = {w.strip(".,:;()").lower() for w in body.split()[:4]}
        # Only protect C/O if it looks like a medical complaint, NOT "C/O Relative Name"
        if words & _COMPLAINT_CUE_WORDS or re.search(r"\bx\s*\d+\s*(?:d|days?|wks?|weeks?|months?)\b", body, re.I):
            spans.append((m.start(), m.end(), "complaint"))
    for m in _HOSPITAL_WARD_RE.finditer(text):
        # Protect hospital ward if it has a parenthetical department OR is NOT in an address line
        line_start = text.rfind("\n", 0, m.start()) + 1
        line_prefix = text[line_start:m.start()]
        if "(" in m.group(0) or not _ADDRESS_CONTEXT_HINT_RE.search(line_prefix):
            spans.append((m.start(), m.end(), "ward"))
    for m in _FACILITY_RE.finditer(text):
        spans.append((m.start(), m.end(), "hospital"))
    for m in _FACILITY_DEVA_RE.finditer(text):
        spans.append((m.start(), m.end(), "hospital"))
    for m in _DIAGNOSIS_LINE_RE.finditer(text):
        spans.append((m.start(), m.end(), "diagnosis"))
    for m in _DOSE_FREQ_VITAL_RE.finditer(text):
        spans.append((m.start(), m.end(), "clinical_val"))

    if not spans:
        return []
    spans.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    merged: list[tuple[int, int, str]] = [spans[0]]
    for s, e, k in spans[1:]:
        ps, pe, pk = merged[-1]
        if s < pe:
            if e > pe:
                merged[-1] = (ps, e, pk)
        else:
            merged.append((s, e, k))
    return merged


def overlaps_protected(start: int, end: int, protected: list[tuple[int, int, str]]) -> bool:
    for ps, pe, _ in protected:
        if start < pe and end > ps:
            return True
    return False
