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


if __name__ == "__main__":
    unittest.main()
