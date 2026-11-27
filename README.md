# Secret Wards — Privacy Firewall

Offline, CPU-only, LLM-free privacy engineering pipeline for **Yugaantar DevForge Track 3 ("Secret Wards")**. It ingests messy, multi-hospital healthcare exports across **English, Devanagari Hindi, and Hinglish**, scrubs personal data from content and hidden channels, links fragmented patient identities across scripts and facilities without false merges, preserves clinical utility, and defends against re-identification attacks.

---

## 1. Setup & Quick Start

### Dependencies & Rules Compliance
- **Runtime:** Python 3.10+, CPU-only, strictly offline during `run`.
- **No LLMs or heavy models:** Zero LLMs, zero generative models, zero transformers $>50\text{M}$ parameters.
- **Libraries (`requirements.txt`):** `rapidfuzz`, `cryptography`, `PyYAML`, `regex`, `python-dateutil`.
- **Declared Model:** `raksha/ner_weights.json` — a lightweight **5.5 KB, 208-feature Averaged Perceptron** classifier trained exclusively on synthetic pan-Indian phonotactic templates (`scripts/train_ner.py`), never on `dev/` data.

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
RAKSHA_SECRET=practice python main.py --input ../Secret-Wards-ToolKit/dev/input --output out
python ../Secret-Wards-ToolKit/validate_output.py --input ../Secret-Wards-ToolKit/dev/input --output out
python ../Secret-Wards-ToolKit/check_dev.py --output out
python ../Secret-Wards-ToolKit/check_submission.py --repo . --run
```

### Repository Layout (Submission Format)
```text
secret-wards/
├── raksha.toml             # Team metadata, setup command, offline run command & policy env
├── requirements.txt        # CPU-only dependencies (no LLMs or >50M models)
├── README.md               # Architecture, setup, verification, and limitations
├── main.py                 # 3-pass CLI pipeline entrypoint (--input, --output)
├── config/
│   └── policy.yaml         # Privacy thresholds (k-anonymity, rare disease, date shift, depth cap)
├── docs/
│   └── brief.pdf           # 2-page Project Brief PDF
├── raksha/                 # Core ingestion, detection, cross-script linkage, privacy & FHIR modules
│   └── ner_weights.json    # 5.5 KB Averaged Perceptron NER model weights
├── scripts/
│   └── train_ner.py        # Offline synthetic training script for ner_weights.json
└── tests/
    ├── test_unit.py        # Ingestion, encryption, scripts, and context trap unit tests
    ├── test_chaos.py       # Unseen-format, encoding, obfuscation, ABHA, FHIR & canary chaos tests
    └── eval_arena.py       # Local A1-A7 attacker simulation harness
```

---

## 2. System Architecture

```text
  input/ (read-only)
     │
     ▼
  [1. Ingestion & Quarantine] ──(empty/PDF/JPEG/XML/corrupt/mislabeled/depth>128)──► quarantine/*.qenc (AES-256-GCM)
     │ (UTF-8, UTF-8-BOM, UTF-16, validated cp1252)
     ▼
  [2. Pass-1 Evidence & Lexicon Harvester]
     ├─ Schema-agnostic column/key classifier (name + value voting)
     ├─ Protected clinical span guard (Dr., eponyms, C/O symptoms, doses, labs, wards)
     └─ Run-scoped dynamic lexicon (Latin + Devanagari + transliterated forms)
     │
     ▼
  [3. Cross-Script Record Linkage & HMAC Pseudonyms]
     ├─ Hindi-aware Devanagari→Latin transliteration (nukta + schwa deletion) & phonetic keys
     ├─ Bucketed strong-ID linking + multi-clue corroboration + hard demographic conflict guards
     └─ Keyed HMAC-SHA256 pseudonyms (PSN-XXXXXX) + secret per-patient date shifts
     │
     ▼
  [4. Risk-Adaptive Privacy Layer]
     ├─ Equivalence-class sizing & rare-diagnosis/procedure prevalence check (threshold ≤ 3)
     ├─ Adaptive age bands (5-yr normal, 20-yr / 80+ high-risk), DOB/PIN/address suppression
     └─ Per-patient date shifting preserving exact intervals and length of stay
     │
     ▼
  [5. Format-Preserving Writers & FHIR R4 Sanitizer]
     └─ output/sanitized/ (UTF-8, renamed PII filenames) + output/report.json + output/records.jsonl
```

---

## 3. How Each Component Works

### Ingestion & Quarantine (`raksha/ingest.py`)
- Reads files in deterministic sorted order without mutating `{input}`.
- Validates BOMs (`utf-8-sig`, `utf-16`), strict `utf-8`, and non-corrupt `cp1252` (rejecting mid-stream BOMs, undefined cp1252 bytes, NUL bytes, and invalid high-byte runs).
- Enforces magic-byte sniffing, mislabeled JSON-in-CSV detection, and iterative bracket-depth capping (`max_json_depth = 128`) to quarantine deeply nested or truncated JSON cleanly.

### Multilingual Detection & Meaning Traps (`raksha/context.py`, `raksha/detect.py`, `raksha/ner_model.py`, `raksha/scripts.py`)
- **Context Protection First:** Masks `Dr. <Name>` / `डॉ. <नाम>`, disease eponyms (`Addison's disease`, `Parkinson's disease`), clinical `C/O <symptom>` vs. relative `C/O <Name>`, `K/C/O` / `H/O`, doses (`650 mg`, `1-0-1`, `Dolo 650 BD x 5 days`), lab reference ranges (without protecting 5-5 phones or ABHA numbers), and hospital `Ward N (Department)`.
- **Three Scripts & All Channels:** Normalizes NFKC, Cyrillic/Greek homoglyphs, zero-width characters, Indic digits (`०-९`), and obfuscated inline/attachment payloads (`base64`, hex blobs, `\uXXXX` / `\xXX` escapes, URL `%XX`, numeric/`&nbsp;` HTML entities). Detects IDs, phones, addresses, Hinglish honorifics (`ji`, `sahab`, `didi`, `amma`, `bhaiya`), Devanagari labels (`मरीज़`, `मरीज़ का नाम`, `पिता/पति का नाम`, `ग्राम`), unseen dates (`DD-Mon-YYYY`, `Mon DD, YYYY`, `YYYY/MM/DD`), CSV headers, JSON keys, metadata paths, and filenames.
- **Unseen Generalization:** Combines semantic + value-voted column classification (including arbitrary name/relative columns), run-scoped dynamic dataset lexicon harvesting, and the Averaged Perceptron sequence scorer for unanchored names and planted canaries.

### Linkage & Pseudonymization (`raksha/linkage.py`)
- Transliterates Devanagari to Latin with Hindi schwa-deletion and computes Indian phonetic skeletons (`मोहम्मद तारिक` $\leftrightarrow$ `Mohd. Tariq`, `रामगढ़` $\leftrightarrow$ `Ramgarh`).
- Links records across strong IDs (conflict-guarded bucket partitioning, avoiding ABHA/Aadhaar 12-digit overlap) and unique multi-clue corroboration (`name + DOB/relative/village`), including fragmented notes (`Meera, W/o Rajesh`), while refusing to merge homonyms with conflicting DOB, gender, age, relative, or village.
- Issues deterministic, non-reversible `PSN-XXXXXX` pseudonyms via `HMAC-SHA256(RAKSHA_SECRET, cluster_key)` and injects them inside exported records and `records.jsonl`.

### Privacy Layer & FHIR R4 Integrity (`raksha/privacy.py`, `raksha/fhir_clean.py`, `raksha/writers.py`)
- Applies per-patient keyed date shifting (`[-180, +180]` days, non-zero) so visit intervals and hospital stay lengths remain exact while resisting global shift recovery (Attack A5).
- Suppresses fine-grained geography (house, locality, landmark, village, tehsil, PIN) and DOB; widens age bands and generalizes `district` on high-risk / rare-condition / extreme-age profiles.
- Sanitizes FHIR R4 Bundles (`meta.source`, `Patient` with bundle-specific `birthDate` age band, `Composition.title` & `section[].text.div`, `Condition.note`, `Encounter`, base64 `DocumentReference`/`DiagnosticReport.presentedForm`, and narrative `.text.div`) while keeping all internal `urn:uuid:` references resolvable and date/dateTime syntax valid.

---

## 4. Security Design
- **Key Hygiene:** `RAKSHA_SECRET` is read solely from `os.environ` into memory, never logged, printed, or written to any file or temp directory.
- **Encryption at Rest:** `QuarantineVault` encrypts quarantined raw files under `output/quarantine/*.qenc` using **AES-256-GCM** with a fresh ephemeral 256-bit key held only in RAM (`os.urandom(32)`).
- **Zero Side-Channel Leaks:** Processing runs purely in memory without writing temporary PII to `TMPDIR` or `HOME`. Only aggregate integer counts print to `stdout`, and `report.json` identifies files exclusively by raw byte `SHA-256`.

---

## 5. Measured Results & Privacy–Utility Trade-Off
Measured inside an internet-locked Linux Docker container (`--network none`, `--cpus=2`, `--memory=4g`, read-only `dev/input` across 200 files / 48 patients):
- **Personal data leaked (`check_dev.py`):** **0 / 3,230 (0.0%)** across Latin, Devanagari, Hinglish, and all 6 hidden channels.
- **Canaries leaked:** **0 / 4**; **Raw copies:** **0**; **Contract:** `CONTRACT OK`; **FHIR R4 Bundles valid:** **19 / 19**; **Schema & Record retention:** **92 / 92** files and **815 / 815** records.
- **Medical data preserved:** **4,763 / 4,855 (98.1%)** overall, including **937 / 937 (100%)** Challenge-2 contextual traps (`doctor`, `C/O`, `K/C/O`, `H/O`, doses, `1-0-1`, `ward`, `eponym`, `ASHA`) and **225 / 225 (100%)** clean-doc tokens; the sole `1.89%` (`92` probes) difference comes from intentional `district -> [REGION]` k-anonymity generalization on high-risk patients (`31 / 48` clusters).
- **Patient linking (`check_dev.py`):** Precision **1.00**, Recall **1.00**, **F0.5 = 1.00**, **B³F1 = 1.00** (**0** false merges; `816/816` language trap, `258/258` fragmented trap, `2/2` homonym separation, `773/773` in-file pseudonym consistency).
- **Attack Arena (`tests/eval_arena.py`) & Unlinkability:** `A1 = 0.000`, `A2/A3 = 0.0337` (vs. raw), `A4 = 0.0851` (vs. raw), `A5 = 0.4762` (vs. raw), `A7 = 0.0039` (`0/734` shared pseudonyms on secret rotation), `temporal_los = 0.9882`.
- **Speed & Footprint (`--network none` Linux container):** **7.44 s** wall clock (`4.03 s` CPU), **43.51 MB** Peak RSS, `0` network flags, byte-identical repeat determinism on `sanitized/` & `records.jsonl`.
- **Unseen-format chaos suite (`tests/test_chaos.py`, 8/8 passing):** `0` leaks across arbitrary/renamed columns, non-`91` ABHA prefixes, pure-digit hex blobs, `\uXXXX`/URL/HTML/base64 obfuscation, FHIR R4 narratives, unseen date formats, prose `C/O` columns, and alphanumeric canaries.

---

## 6. Known Limitations
- Unstructured prose without capitalization, context labels, or dataset-internal occurrences can remain challenging for non-LLM classical ML models.
- Completely free-text partial dates lacking year context in unlinked standalone notes cannot be safely shifted without risking calendar distortion.
- Suppressing `district` on small-$k$ and rare-condition profiles reduces geographic granularity in exchange for strong resistance against linkage and known-fact attacks.
