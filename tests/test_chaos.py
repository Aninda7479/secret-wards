"""Unseen-format ('chaos') generalization tests: renamed headers, new Indian names, new canaries."""
from __future__ import annotations

import base64
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from main import load_policy, run_pipeline


class TestChaosGeneralization(unittest.TestCase):
    def test_unseen_schema_names_and_canaries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inp = root / "inp"
            out_a1 = root / "out_a1"
            out_a2 = root / "out_a2"
            out_b = root / "out_b"

            # Unseen hospital CSV with renamed columns + new names + unseen date style
            (inp / "reg").mkdir(parents=True)
            (inp / "reg" / "unseen_roster.csv").write_text(
                "RegID,Beneficiary Name,Sex,Years_Old,Guardian_Details,Gram/Mohalla,District,ZIP_PIN,Contact#,National_Aadhaar,Visited\n"
                "KLP/26/9901,Aarav Deshmukh,M,43,S/o Prabhakar Deshmukh,Bansdih,Ballia,277202,+91 98111 22334,4455 6677 8899,14-03-2026\n"
                "KLP/26/9902,Meenakshi Iyer,F,86,W/o Subramanian Iyer,Kuthuparamba,Kannur,670643,9822233445,556677889900,19-04-2026\n",
                encoding="utf-8",
            )

            # Devanagari prescription with unseen name & village
            (inp / "rx").mkdir(parents=True)
            (inp / "rx" / "note_Aarav_Deshmukh_KLP-26-9901.txt").write_text(
                "मरीज़ का नाम: आरव देशमुख   आयु: 43 वर्ष\n"
                "ग्राम: बांसडीह\n"
                "तारीख: 14-03-2026\n"
                "निदान: डेंगू (A97.9)\n"
                "Rx: Tab Paracetamol 650 mg 1-1-1 x 5 days\n"
                "Dr. Siddharth Kulkarni (MD Medicine)\n",
                encoding="utf-8",
            )

            # Base64 canary + metadata path trap
            b64_canary = base64.b64encode(b"Consent witnessed by Bhagyashree Chatterjee, mobile 9765432109.").decode("ascii")
            (inp / "misc").mkdir(parents=True)
            (inp / "misc" / "consent_b64.json").write_text(
                json.dumps({
                    "_meta": {"source_path": "C:\\exports\\Meenakshi_Iyer_9902\\doc.json"},
                    "attachment": {"data": b64_canary},
                    "diagnosis": "Visceral leishmaniasis",
                }),
                encoding="utf-8",
            )

            policy = load_policy(Path(__file__).resolve().parents[1] / "config" / "policy.yaml")
            run_pipeline(inp, out_a1, policy, b"chaos-secret-1")
            run_pipeline(inp, out_a2, policy, b"chaos-secret-1")
            run_pipeline(inp, out_b, policy, b"chaos-secret-2")

            # 1. Determinism & Secret Rotation
            def digest(d: Path) -> str:
                h = hashlib.sha256()
                for sub in ("sanitized", "records.jsonl"):
                    p = d / sub
                    items = sorted(p.rglob("*")) if p.is_dir() else [p]
                    for f in items:
                        if f.is_file():
                            h.update(f.relative_to(d).as_posix().encode() + b"\0" + f.read_bytes())
                return h.hexdigest()

            self.assertEqual(digest(out_a1), digest(out_a2))
            self.assertNotEqual(digest(out_a1), digest(out_b))

            # 2. Zero PII / canary leakage across all output text & filenames
            all_txt = []
            for f in (out_a1 / "sanitized").rglob("*"):
                if f.is_file():
                    all_txt.append(f.name)
                    raw = f.read_text(encoding="utf-8")
                    all_txt.append(raw)
                    # Decode base64 in JSON
                    if f.suffix == ".json":
                        obj = json.loads(raw)
                        if "attachment" in obj:
                            all_txt.append(base64.b64decode(obj["attachment"]["data"]).decode("utf-8"))
            joined = "\n".join(all_txt)
            for forbidden in (
                "Aarav", "Deshmukh", "Prabhakar", "Meenakshi", "Iyer", "Subramanian",
                "आरव", "देशमुख", "बांसडीह", "Bansdih", "Kuthuparamba",
                "98111", "9822233445", "4455", "556677889900", "277202", "670643",
                "Bhagyashree", "Chatterjee", "9765432109", "KLP/26/9901", "KLP-26-9901",
            ):
                self.assertNotIn(forbidden, joined, msg=f"Leaked unseen token: {forbidden}")

            # 3. Clinical preservation
            self.assertIn("Paracetamol 650 mg", joined)
            self.assertIn("1-1-1", joined)
            self.assertIn("Dr. Siddharth Kulkarni", joined)
            self.assertIn("A97.9", joined)

            # 4. Cross-script linkage of Aarav Deshmukh across CSV and Devanagari Rx
            recs = [json.loads(l) for l in (out_a1 / "records.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            csv_psn = next(r["patient"] for r in recs if r["file"].endswith("unseen_roster.csv") and r["loc"] == "row:0")
            rx_psn = next(r["patient"] for r in recs if r["file"].endswith(".txt"))
            self.assertIsNotNone(csv_psn)
            self.assertEqual(csv_psn, rx_psn)

    def test_unseen_hospital_codes_mdy_and_facility_names(self) -> None:
        """Verify fixes for former hardcoding gaps: Jyoti/Jeevan names, unseen MRNs, pooled MDY, non-misc logs."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inp = root / "inp"
            out = root / "out"
            (inp / "reg").mkdir(parents=True)
            (inp / "notes").mkdir(parents=True)
            (inp / "unseen_misc").mkdir(parents=True)

            (inp / "reg" / "kmc_reg.csv").write_text(
                "UHID,Patient Name,Gender,Age,Mobile,District\n"
                "KMC-0098123,Jyoti Sharma,F,34,9811122334,Kannur\n"
                "KMC-0098124,Jeevan Verma,M,51,9811122335,Kannur\n"
                "BGH2026-019283,Kavitha Nair,F,29,9811122336,Ernakulam\n",
                encoding="utf-8",
            )
            (inp / "notes" / "kmc_ds_01.txt").write_text(
                "Kalyani Medical Centre, Kannur\n"
                "Patient Name: Jeevan Verma  UHID: KMC-0098124\n"
                "Procedure: Craniotomy\n"
                "Admission: 05/19/2026\nDischarge: 05/24/2026\n",
                encoding="utf-8",
            )
            (inp / "notes" / "kmc_nursing_01.txt").write_text(
                "05/08/2026 10:00 - Jyoti ji ka BP 140/90. Attendant Jeevan Verma.\n"
                "Ref KMC-0098123 and BGH2026-019283. Follow up 05/12/2026.\n",
                encoding="utf-8",
            )
            (inp / "notes" / "visitor_log_ward3.txt").write_text(
                "VISITOR LOG\n18:40 - Vikramaditya Menon (attendant, bed 12), mob 9988776655\n",
                encoding="utf-8",
            )
            (inp / "unseen_misc" / "helpdesk.json").write_text(
                json.dumps({"tickets": [{"id": "T-1", "raised_by": {"name": "Ananya Sengupta", "phone": "9123456789"}}]}),
                encoding="utf-8",
            )
            (inp / "unseen_misc" / "dept_census.json").write_text(
                json.dumps({"hospital": "Kalyani Medical Centre", "departments": [{"dept": "Neurology", "beds": 15}]}),
                encoding="utf-8",
            )

            policy = load_policy(Path(__file__).resolve().parents[1] / "config" / "policy.yaml")
            run_pipeline(inp, out, policy, b"unseen-secret")

            san = out / "sanitized"
            joined = "\n".join(p.read_text(encoding="utf-8") for p in san.rglob("*") if p.is_file())
            for secret_tok in (
                "Jyoti", "Jeevan", "Verma", "Sharma", "Kavitha", "Nair",
                "Vikramaditya", "Menon", "Ananya", "Sengupta",
                "KMC-0098123", "KMC-0098124", "BGH2026-019283",
                "9811122334", "9988776655", "9123456789",
            ):
                self.assertNotIn(secret_tok, joined, msg=f"Leaked unseen token: {secret_tok}")

            # Preserves unseen facility + rare procedure + non-PII census structure
            ds_txt = (san / "notes" / "kmc_ds_01.txt").read_text(encoding="utf-8")
            self.assertIn("Kalyani Medical Centre", ds_txt)
            self.assertIn("Craniotomy", ds_txt)

            # Pooled MDY preserved exact MM/DD/YYYY format and 5-day gap on kmc_ds_01 + 4-day gap on kmc_nursing_01
            import datetime as _dt
            import re as _re
            ds_dates = [_dt.datetime.strptime(m, "%m/%d/%Y").date() for m in _re.findall(r"\d{2}/\d{2}/\d{4}", ds_txt)]
            self.assertEqual(len(ds_dates), 2)
            self.assertEqual((ds_dates[1] - ds_dates[0]).days, 5)

            nurse_txt = (san / "notes" / "kmc_nursing_01.txt").read_text(encoding="utf-8")
            n_dates = [_dt.datetime.strptime(m, "%m/%d/%Y").date() for m in _re.findall(r"\d{2}/\d{2}/\d{4}", nurse_txt)]
            self.assertEqual(len(n_dates), 2)
            self.assertEqual((n_dates[1] - n_dates[0]).days, 4)

            # Non-patient logs/census/helpdesk outside misc/ remain unlinked (patient: null)
            recs = [json.loads(l) for l in (out / "records.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            by_file = {(r["file"], r["loc"]): r["patient"] for r in recs}
            self.assertIsNone(by_file[("sanitized/notes/visitor_log_ward3.txt", "doc")])
            self.assertIsNone(by_file[("sanitized/unseen_misc/helpdesk.json", "/tickets/0")])
            self.assertIsNone(by_file[("sanitized/unseen_misc/dept_census.json", "doc")])
            self.assertIsNotNone(by_file[("sanitized/notes/kmc_ds_01.txt", "doc")])
            self.assertEqual(by_file[("sanitized/notes/kmc_ds_01.txt", "doc")], by_file[("sanitized/reg/kmc_reg.csv", "row:1")])

    def test_adversarial_encodings_unseen_dates_fhir_and_abha(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inp = root / "in"
            out = root / "out"
            (inp / "reg").mkdir(parents=True)
            (inp / "notes").mkdir(parents=True)
            (inp / "fhir").mkdir(parents=True)

            # 1. CSV with hyphenated ABHA + Devanagari name under Subject_Person + unseen date formats
            (inp / "reg" / "unseen_chaos.csv").write_text(
                "Subject_Person,ABHA_No,Admit_Date,Diagnosis\n"
                "सुभाष चंद्र,91-7529-2330-5116,19-May-2026,Typhoid Fever\n"
                "राघवेंद्र कुलकर्णी,91-8812-4455-6677,2026/05/19,Falciparum Malaria\n",
                encoding="utf-8",
            )
            # Arbitrary header CSV without 'name' keyword -> value-distribution voting must catch PATIENT_NAME
            (inp / "reg" / "arbitrary_cols.csv").write_text(
                "Field_A,Field_B,Field_C\n"
                "Meenakshi Sundaram,9822334455,2026/05/10\n"
                "Prashant Nair,9811998877,2026/05/12\n",
                encoding="utf-8",
            )
            # Linked English note carrying same ABHA + real Aadhaar (must NOT split on trailing 12 ABHA digits!)
            (inp / "notes" / "en_note.txt").write_text(
                "Patient: Subhash Chandra\n"
                "ABHA: 91-7529-2330-5116\n"
                "Aadhaar: 3311 2244 8899\n"
                "DOB: 12-Jul-1984\n"
                "Admitted: 19-May-2026\n"
                "Discharged: May 24, 2026\n"
                "50% dextrose given, SaO2 98%\n",
                encoding="utf-8",
            )
            # Devanagari note with village before newline + तारीख line
            (inp / "notes" / "hi_note.txt").write_text(
                "मरीज: सुभाष चंद्र\n"
                "ABHA: 91-7529-2330-5116\n"
                "ग्राम: रामपुर\nतारीख: 19/05/2026\n",
                encoding="utf-8",
            )
            # Hidden payload encodings: \uXXXX, %20, &nbsp;, &#..., hex ("Zoya Mirza" -> 5a6f7961204d69727a61)
            (inp / "notes" / "chaos_obfuscated.txt").write_text(
                "Record: \\u0930\\u093e\\u0918\\u0935\\u0947\\u0902\\u0926\\u094d\\u0930\\u0020"
                "\\u0915\\u0941\\u0932\\u0915\\u0930\\u094d\\u0923\\u0940\n"
                "Alias: Subhash%20Chandra\n"
                "HTML: Raghavendra&nbsp;Kulkarni and Patient: &#90;&#111;&#121;&#97;\n"
                "HexPayload: 5a6f7961204d69727a61\n"
                "FollowUp: May 24, 2026 (ref 2026/05/19)\n",
                encoding="utf-8",
            )
            # FHIR bundle with Composition.title, section[].text.div (&nbsp;), Condition.note, DiagnosticReport short b64
            bundle = {
                "resourceType": "Bundle",
                "type": "document",
                "timestamp": "2026-05-19T09:00:00Z",
                "entry": [
                    {
                        "fullUrl": "urn:uuid:comp-1",
                        "resource": {
                            "resourceType": "Composition",
                            "status": "final",
                            "date": "2026-05-19",
                            "title": "Summary for Raghavendra Kulkarni (ZMC-0044112)",
                            "subject": {"reference": "urn:uuid:pat-1", "display": "Raghavendra Kulkarni"},
                            "section": [
                                {
                                    "title": "History for Zoya Mirza",
                                    "text": {
                                        "status": "generated",
                                        "div": '<div xmlns="http://www.w3.org/1999/xhtml"><p>Raghavendra&nbsp;Kulkarni (91-8812-4455-6677) Falciparum Malaria</p></div>',
                                    },
                                }
                            ],
                        },
                    },
                    {
                        "fullUrl": "urn:uuid:pat-1",
                        "resource": {
                            "resourceType": "Patient",
                            "id": "pat-1",
                            "name": [{"text": "Raghavendra Kulkarni"}],
                            "gender": "male",
                            "birthDate": "1984-05-01",
                            "identifier": [{"system": "https://healthid.abdm.gov.in", "value": "91-8812-4455-6677"}],
                            "telecom": [{"system": "phone", "value": "9898989898"}],
                        },
                    },
                    {
                        "fullUrl": "urn:uuid:cond-1",
                        "resource": {
                            "resourceType": "Condition",
                            "subject": {"reference": "urn:uuid:pat-1", "display": "Raghavendra Kulkarni"},
                            "code": {"text": "Falciparum Malaria"},
                            "recordedDate": "2026-05-19",
                            "note": [{"text": "Patient Zoya Mirza called 9898989898"}],
                        },
                    },
                    {
                        "fullUrl": "urn:uuid:dr-1",
                        "resource": {
                            "resourceType": "DiagnosticReport",
                            "status": "final",
                            "subject": {"reference": "urn:uuid:pat-1", "display": "Raghavendra Kulkarni"},
                            "issued": "2026-05-19T12:00:00Z",
                            "presentedForm": [{"contentType": "text/plain", "data": "UmFnaGF2ZW5kcmE="}],
                        },
                    },
                    {
                        "fullUrl": "urn:uuid:prac-1",
                        "resource": {
                            "resourceType": "Practitioner",
                            "name": [{"text": "Dr. Arvind Joshi"}],
                        },
                    },
                ],
            }
            (inp / "fhir" / "bundle_chaos.json").write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")

            policy = load_policy(Path(__file__).resolve().parents[1] / "config" / "policy.yaml")
            run_pipeline(inp, out, policy, b"chaos-regression-secret")

            san = out / "sanitized"
            joined = "\n".join(p.read_text(encoding="utf-8") for p in san.rglob("*") if p.is_file())
            for tok in (
                "Subhash", "Chandra", "सुभाष", "चंद्र",
                "Raghavendra", "Kulkarni", "राघवेंद्र", "कुलकर्णी",
                "Zoya", "Mirza", "Meenakshi", "Sundaram", "Prashant", "Nair",
                "ZMC-0044112", "91-7529-2330-5116", "7529-2330-5116", "3311 2244 8899",
                "91-8812-4455-6677", "9898989898", "9822334455", "रामपुर",
                "5a6f7961", "12-Jul-1984", "1984-05-01", "UmFnaGF2ZW5kcmE=",
            ):
                self.assertNotIn(tok, joined, msg=f"Leaked adversarial token: {tok}")

            # Verify decoded hex also contains no Zoya Mirza
            import base64 as _b64
            obf_txt = (san / "notes" / "chaos_obfuscated.txt").read_text(encoding="utf-8")
            self.assertNotIn("5a6f7961204d69727a61", obf_txt.lower())
            # Hindi note preserved तारीख & clinical note preserved 50% dextrose; no duplicate Patient header line
            hi_txt = (san / "notes" / "hi_note.txt").read_text(encoding="utf-8")
            self.assertIn("तारीख", hi_txt)
            self.assertIn("[VILLAGE]", hi_txt)
            en_txt = (san / "notes" / "en_note.txt").read_text(encoding="utf-8")
            self.assertEqual(en_txt.count("PSN-"), 1)
            self.assertIn("50% dextrose", en_txt)
            self.assertIn("SaO2 98%", en_txt)
            self.assertIn("[DOB]", en_txt)

            # Unseen date shift preserved 5-day gap between 19-May-2026 and May 24, 2026
            from raksha.detect import parse_date_hint
            import re as _re
            m_adm = _re.search(r"Admitted:\s*(.+)", en_txt)
            m_dis = _re.search(r"Discharged:\s*(.+)", en_txt)
            self.assertIsNotNone(m_adm)
            self.assertIsNotNone(m_dis)
            d_adm, _ = parse_date_hint(m_adm.group(1).strip())
            d_dis, _ = parse_date_hint(m_dis.group(1).strip())
            self.assertIsNotNone(d_adm)
            self.assertIsNotNone(d_dis)
            self.assertEqual((d_dis - d_adm).days, 5)

            # FHIR bundle preserved Falciparum Malaria, Dr. Arvind Joshi, and own age band containing 42
            fb = json.loads((san / "fhir" / "bundle_chaos.json").read_text(encoding="utf-8"))
            fb_str = json.dumps(fb)
            self.assertIn("Falciparum Malaria", fb_str)
            self.assertIn("Dr. Arvind Joshi", fb_str)
            m_age = _re.search(r"(\d+)-(\d+) yrs", fb_str)
            self.assertIsNotNone(m_age, msg=f"Missing age band in FHIR Patient text: {fb_str}")
            self.assertTrue(int(m_age.group(1)) <= 42 <= int(m_age.group(2)))
            # Short base64 in DiagnosticReport scrubbed cleanly
            b64_data = fb["entry"][3]["resource"]["presentedForm"][0]["data"]
            self.assertNotIn("Raghav", _b64.b64decode(b64_data + "===").decode("utf-8", errors="ignore"))

            # ABHA + Aadhaar + Devanagari + English all merged into ONE Subhash cluster!
            recs = [json.loads(l) for l in (out / "records.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            by_file = {(r["file"], r["loc"]): r["patient"] for r in recs}
            p_csv = by_file[("sanitized/reg/unseen_chaos.csv", "row:0")]
            p_en = by_file[("sanitized/notes/en_note.txt", "doc")]
            p_hi = by_file[("sanitized/notes/hi_note.txt", "doc")]
            self.assertIsNotNone(p_csv)
            self.assertEqual(p_csv, p_en)
            self.assertEqual(p_csv, p_hi)

    def test_non91_abha_digit_hex_co_boundary_prose_col_and_asha(self) -> None:
        """Verify non-91 ABHA prefixes, pure-digit hex, C/O boundaries, doc-local repeats, and ASHA traps."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inp = root / "in"
            out = root / "out"
            (inp / "reg").mkdir(parents=True)
            (inp / "notes").mkdir(parents=True)
            (inp / "fhir").mkdir(parents=True)

            # Clinical prose TSV column containing "C/O chest pain" must NOT be misclassified as RELATIVE_NAME
            (inp / "reg" / "stays.tsv").write_bytes(
                (
                    "mrn\tperson_title\tgender\tadmission_dt\tdischarge_dt\tclinical_summary\n"
                    "KRN/2026/001\tZoya Siddiqui\tF\t10-Jan-2026\t14-Jan-2026\t"
                    "Dr. Priya Nair saw patient. C/O chest pain. Tab Metformin 500mg BD x 5 days. 1-0-1. Ward 4B.\n"
                ).encode("utf-16")
            )
            # Non-91 ABHA + pure-digit hex ("9811223344") + double-space field repeat + ASHA trap
            (inp / "notes" / "obs.txt").write_text(
                "Patient: \\u005a\\u006f\\u0079\\u0061 \\u0053\\u0069\\u0064\\u0064\\u0069\\u0071\\u0075\\u0069\n"
                "Alt: R%61g%68%61v%20Mehta  Entity: &#82;&#97;&#103;&#104;&#97;&#118;\n"
                "ABHA: 27-4455-6677-8899\n"
                "HexContact: 39383131323233333434\n"
                "Referred by ASHA worker. Parkinson's disease.\n",
                encoding="utf-8",
            )
            # FHIR bundle with "Patient: Zoya Siddiqui C/O fever" and alphanumeric canary in base64
            b64 = base64.b64encode(b"Patient CanaryZ99 Alpha phone 9988776655").decode("ascii")
            bundle = {
                "resourceType": "Bundle",
                "type": "document",
                "entry": [
                    {
                        "fullUrl": "urn:uuid:comp-1",
                        "resource": {
                            "resourceType": "Composition",
                            "id": "comp-1",
                            "status": "final",
                            "type": {"text": "Discharge"},
                            "subject": {"reference": "urn:uuid:pat-1", "display": "Zoya Siddiqui"},
                            "section": [{
                                "title": "Clinical",
                                "text": {
                                    "status": "generated",
                                    "div": '<div xmlns="http://www.w3.org/1999/xhtml">Patient: Zoya Siddiqui C/O fever</div>',
                                },
                            }],
                        },
                    },
                    {
                        "fullUrl": "urn:uuid:pat-1",
                        "resource": {"resourceType": "Patient", "id": "pat-1", "name": [{"text": "Zoya Siddiqui"}], "birthDate": "1974-02-19"},
                    },
                    {
                        "fullUrl": "urn:uuid:dr-1",
                        "resource": {"resourceType": "DiagnosticReport", "id": "dr-1", "status": "final", "presentedForm": [{"contentType": "text/plain", "data": b64}]},
                    },
                ],
            }
            (inp / "fhir" / "b1.json").write_text(json.dumps(bundle), encoding="utf-8")

            policy = load_policy(Path(__file__).resolve().parents[1] / "config" / "policy.yaml")
            run_pipeline(inp, out, policy, b"edge-chaos-secret")

            san = out / "sanitized"
            all_parts = [p.read_text(encoding="utf-8") for p in san.rglob("*") if p.is_file()]
            fb = json.loads((san / "fhir" / "b1.json").read_text(encoding="utf-8"))
            att_b64 = fb["entry"][2]["resource"]["presentedForm"][0]["data"]
            all_parts.append(base64.b64decode(att_b64 + "===").decode("utf-8", errors="ignore"))
            joined = "\n".join(all_parts)

            for tok in ("Siddiqui", "Raghav", "CanaryZ99", "9988776655", "39383131323233333434", "27-4455-6677-8899", "KRN/2026/001"):
                self.assertNotIn(tok, joined, msg=f"Leaked edge chaos token: {tok}")

            stays = (san / "reg" / "stays.tsv").read_text(encoding="utf-8")
            self.assertIn("Dr. Priya Nair", stays)
            self.assertIn("C/O chest pain", stays)
            self.assertIn("Metformin 500mg", stays)
            self.assertIn("1-0-1", stays)
            self.assertIn("Ward 4B", stays)

            obs = (san / "notes" / "obs.txt").read_text(encoding="utf-8")
            self.assertIn("ABHA: [ABHA]", obs)
            self.assertIn("Referred by ASHA worker", obs)
            self.assertIn("Parkinson's disease", obs)
            self.assertIn("C/O fever", json.dumps(fb))


if __name__ == "__main__":
    unittest.main()
