"""Train the lightweight Averaged Perceptron name classifier on independent synthetic Indian data."""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from raksha.context import find_protected_spans, overlaps_protected
from raksha.ner_model import _TOKEN_RE, extract_token_features, is_eligible_name_token

# Pan-Indian synthetic name bank (strictly distinct from dev/ names; purely for training phonotactic & context weights)
_FIRST_LATIN = [
    "Aarav", "Vivaan", "Aditya", "Vihaan", "Arjun", "Sai", "Reyansh", "Ayaan", "Krishna", "Ishaan",
    "Rohan", "Karthik", "Siddharth", "Pranav", "Nikhil", "Gaurav", "Manish", "Pankaj", "Sandeep", "Rakesh",
    "Ananya", "Diya", "Pari", "Aadhya", "Anvi", "Myra", "Meera", "Priya", "Pooja", "Sneha",
    "Divya", "Nandini", "Lakshmi", "Bhavna", "Swati", "Shruti", "Pallavi", "Rashmi", "Komal", "Preeti",
    "Farhan", "Imran", "Sohail", "Tariq", "Nadeem", "Bilal", "Danish", "Rizwan", "Wasim", "Aamir",
    "Ayesha", "Sana", "Hina", "Nadia", "Zoya", "Rubina", "Shabnam", "Tabassum", "Farheen", "Saima",
    "Gurpreet", "Manpreet", "Harjinder", "Balwinder", "Navdeep", "Amrit", "Simran", "Ravinder",
    "Vikramaditya", "Harshvardhan", "Subramanian", "Meenakshi", "Padmanabhan", "Venkatesh", "Chaitanya",
]
_LAST_LATIN = [
    "Agarwal", "Bansal", "Chopra", "Deshmukh", "Garg", "Iyer", "Jain", "Joshi", "Kapoor", "Kulkarni",
    "Mehta", "Menon", "Nair", "Pillai", "Rao", "Reddy", "Saxena", "Sen", "Sethi", "Sinha",
    "Srivastava", "Tripathi", "Trivedi", "Upadhyay", "Varma", "Chakraborty", "Chatterjee", "Mukherjee",
    "Banerjee", "Deshpande", "Ranganathan", "Krishnamurthy", "Rizvi", "Siddiqui", "Hussain", "Sheikh", "Pathan", "Mirza",
    "Gill", "Sandhu", "Dhillon", "Grewal", "Bedi", "Ahluwalia", "Thakur", "Rawat", "Bisht", "Negi",
]
_FIRST_DEVA = [
    "आरव", "आदित्य", "अर्जुन", "रोहन", "कार्तिक", "सिद्धार्थ", "प्रणव", "गौरव", "मनीष", "पंकज",
    "मीरा", "प्रिया", "पूजा", "स्नेहा", "दिव्या", "नंदिनी", "लक्ष्मी", "भावना", "स्वाति", "श्रुति",
    "फरहान", "इमरान", "सोहेल", "तारिक", "बिलाल", "आयशा", "सना", "ज़ोया", "रुबीना", "शबनम",
    "गुरप्रीत", "मनप्रीत", "सिमरन", "राजेश्वरी", "प्रभाकर", "देवेंद्र", "कौशल्या", "सावित्री",
]
_LAST_DEVA = [
    "अग्रवाल", "बंसल", "चोपड़ा", "देशमुख", "गर्ग", "जोशी", "कपूर", "कुलकर्णी", "मेहता", "सक्सेना",
    "सेन", "सिन्हा", "त्रिपाठी", "त्रिवेदी", "उपाध्याय", "भट्टाचार्य", "रिज़वी", "हुसैन", "पठान",
    "गिल", "संधू", "ठाकुर", "रावत", "बिष्ट", "शुक्ला", "द्विवेदी", "चतुर्वेदी",
]

_POS_TEMPLATES_LATIN = [
    "Patient Name: {name} Age: 44/M",
    "OPD note for {name}. C/O fever x 3 days.",
    "Consent witnessed by {name}, phone 9876543210.",
    "18:40 - {name} (attendant, bed 12), mob 9812345678",
    "called by {name} 98111-22334",
    "raised by {name}",
    "{name} ji ka BP 130/84",
    "{name} sahab ko bukhar hai",
    "Report of {name} 38 Y / F",
    "Attendant: {name}, S/o {rel}",
    "Referral: {name} referred for follow-up.",
    "{first}, W/o {rel}, discharged in stable condition.",
]
_POS_TEMPLATES_DEVA = [
    "मरीज़ का नाम: {name} आयु: 42 वर्ष",
    "नाम: {name}",
    "पिता का नाम: {rel}",
    "पति का नाम: {rel}",
    "{name} को 4 दिन से बुखार है।",
    "परिचर: {name}",
]
_NEG_TEMPLATES = [
    "DENGUE MANAGEMENT PROTOCOL (Version 3.1). Platelet count below 20000 /uL requires admission to Ward 5 (Medicine).",
    "Dr. Ramesh Srivastava (MD Medicine) reviewed the patient. Continue Tab Paracetamol 650 mg 1-1-1 x 5 days.",
    "Dr. Vandana Kulshrestha prescribed Tab Metformin 500 mg 1-0-1 and Tab Amlodipine 5 mg 0-0-1.",
    "Diagnosis: Addison's disease (E27.1); Parkinson's disease (G20); Bell's palsy (G51.0); Crohn's disease (K50.9).",
    "Presenting complaints: C/O fever for 6 days, generalised weakness. K/C/O DM2 x 8 yrs.",
    "Haemoglobin 14.0 g/dL | Random Blood Sugar 245 mg/dL | Serum Creatinine 2.5 mg/dL | TSH 3.5 mIU/L.",
    "Procedure: Laparoscopic cholecystectomy, Appendicectomy, Cataract surgery, Haemodialysis session.",
    "Sanjeevani Multispeciality Hospital, Lucknow. District Hospital Hardoi. Codes follow ICD-10 and LOINC.",
    "ASHA workers should follow up discharged patients on day 3. Oxygen given en route.",
    "Arogya Seva Sadan, Sitapur. Review after 2 weeks with Dr. Imtiaz Ahmed (MS Surgery).",
]


def build_training_corpus(seed: int = 20261126) -> list[tuple[str, set[tuple[int, int]]]]:
    rng = random.Random(seed)
    examples: list[tuple[str, set[tuple[int, int]]]] = []
    for _ in range(300):
        fn = rng.choice(_FIRST_LATIN)
        ln = rng.choice(_LAST_LATIN)
        full = f"{fn} {ln}"
        rel = f"{rng.choice(_FIRST_LATIN)} {rng.choice(_LAST_LATIN)}"
        tmpl = rng.choice(_POS_TEMPLATES_LATIN)
        sent = tmpl.format(name=full, first=fn, rel=rel)
        gold: set[tuple[int, int]] = set()
        for target in (full, rel, fn):
            if target and target in sent:
                idx = sent.find(target)
                while idx != -1:
                    for m in _TOKEN_RE.finditer(sent[idx:idx + len(target)]):
                        gold.add((idx + m.start(), idx + m.end()))
                    idx = sent.find(target, idx + len(target))
        examples.append((sent, gold))

    for _ in range(180):
        fn = rng.choice(_FIRST_DEVA)
        ln = rng.choice(_LAST_DEVA)
        full = f"{fn} {ln}"
        rel = f"{rng.choice(_FIRST_DEVA)} {rng.choice(_LAST_DEVA)}"
        tmpl = rng.choice(_POS_TEMPLATES_DEVA)
        sent = tmpl.format(name=full, rel=rel)
        gold = set()
        for target in (full, rel):
            if target in sent:
                idx = sent.find(target)
                while idx != -1:
                    for m in _TOKEN_RE.finditer(sent[idx:idx + len(target)]):
                        gold.add((idx + m.start(), idx + m.end()))
                    idx = sent.find(target, idx + len(target))
        examples.append((sent, gold))

    for neg in _NEG_TEMPLATES:
        for _ in range(12):
            examples.append((neg, set()))

    rng.shuffle(examples)
    return examples


def train_averaged_perceptron(epochs: int = 8) -> dict[str, float]:
    corpus = build_training_corpus()
    weights: dict[str, float] = {}
    totals: dict[str, float] = {}
    step = 0

    for _ in range(epochs):
        for text, gold_spans in corpus:
            protected = find_protected_spans(text)
            tokens = [(m.group(0), m.start(), m.end()) for m in _TOKEN_RE.finditer(text)]
            for idx, (tok, s, e) in enumerate(tokens):
                if not is_eligible_name_token(tok) or overlaps_protected(s, e, protected):
                    continue
                y = 1.0 if (s, e) in gold_spans else -1.0
                feats = extract_token_features(tokens, idx, text)
                score = sum(weights.get(k, 0.0) * v for k, v in feats.items())
                pred = 1.0 if score >= 0.0 else -1.0
                step += 1
                if pred != y:
                    for k, v in feats.items():
                        weights[k] = weights.get(k, 0.0) + y * v
                        totals[k] = totals.get(k, 0.0) + step * y * v

    # Averaged weights
    avg: dict[str, float] = {}
    for k, w in weights.items():
        val = w - totals.get(k, 0.0) / max(1, step)
        if abs(val) >= 0.05:
            avg[k] = round(val, 4)
    return avg


def main() -> None:
    avg_weights = train_averaged_perceptron()
    out_path = Path(__file__).resolve().parent.parent / "raksha" / "ner_weights.json"
    out_path.write_text(
        json.dumps({"threshold": 1.6, "weights": avg_weights}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Trained {len(avg_weights)} features -> {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
