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


if __name__ == "__main__":
    unittest.main()
