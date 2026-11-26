"""Unit tests for Raksha Privacy Firewall components."""
from __future__ import annotations

import base64
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from main import load_policy, run_pipeline
from raksha.context import find_protected_spans
from raksha.detect import DatasetLexicon, TextScrubber
from raksha.ingest import QuarantineVault, ingest_file
from raksha.linkage import hmac_date_shift, hmac_pseudonym
from raksha.ner_model import ClassicalNameClassifier
from raksha.scripts import name_phonetic_signature, transliterate_to_latin


class TestScriptsAndContext(unittest.TestCase):
    def test_cross_script_phonetics(self) -> None:
        self.assertEqual(name_phonetic_signature("मोहम्मद तारिक"), name_phonetic_signature("Mohd. Tariq"))
        self.assertEqual(name_phonetic_signature("प्रभा गोखले"), name_phonetic_signature("Prabha Gokhale"))
        self.assertEqual(name_phonetic_signature("रामगढ़"), name_phonetic_signature("Ramgarh"))

    def test_meaning_traps_preserved(self) -> None:
        text = (
            "Patient Name: Nikhil Rawat\n"
            "OPD: C/O fever for 4 days, body ache\n"
            "Address (attendant): C/O Pranav Rawat, Ward 8\n"
            "Ward: 4 (Medicine)\n"
            "History: K/C/O Parkinson's disease and Addison's disease.\n"
            "Rx: Tab Ramipril 5 mg 0-0-1 x 14 days, Dolo 650 BD x 5 days.\n"
            "Labs: RBS 145 mg/dL (70-140).\n"
            "Dr. Arvind Kulkarni reviewed the patient.\n"
        )
        lex = DatasetLexicon(full_names_norm={"nikhil rawat", "pranav rawat"}, given_names_norm={"nikhil", "pranav"})
        scrubber = TextScrubber(lex, ClassicalNameClassifier.load_default(), patient_pseudonym="PSN-ABC123", date_shift_days=10)
        cleaned = scrubber.scrub_text(text)

        self.assertNotIn("Nikhil Rawat", cleaned)
        self.assertNotIn("Pranav Rawat", cleaned)
        self.assertIn("Dr. Arvind Kulkarni", cleaned)
        self.assertIn("C/O fever for 4 days", cleaned)
        self.assertIn("Parkinson's disease", cleaned)
        self.assertIn("Addison's disease", cleaned)
        self.assertIn("Ramipril 5 mg", cleaned)
        self.assertIn("0-0-1", cleaned)
        self.assertIn("Dolo 650 BD x 5 days", cleaned)
        self.assertIn("70-140", cleaned)
        self.assertIn("Ward: 4 (Medicine)", cleaned)


class TestIngestionAndVault(unittest.TestCase):
    def test_quarantine_and_encryption(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vault = QuarantineVault(Path(tmp) / "q")
            bad_bytes = b"OPD note for Nikhil Rawat. \xff\xfe\xc3( Mobile 9811122334.\n"
            ing1 = ingest_file("misc/corrupt.txt", bad_bytes, vault=vault)
            self.assertEqual(ing1.kind, "quarantined")
            self.assertEqual(ing1.reason, "corrupt_bytes")
            # Encrypted blob must NOT contain plaintext PII
            qfiles = list((Path(tmp) / "q").glob("*.qenc"))
            self.assertEqual(len(qfiles), 1)
            blob = qfiles[0].read_bytes()
            self.assertNotIn(b"Nikhil", blob)
            self.assertNotIn(b"9811122334", blob)

            deep = '{"a":' * 200 + '1' + '}' * 200
            ing2 = ingest_file("misc/deep.json", deep.encode("utf-8"), max_json_depth=128)
            self.assertEqual(ing2.kind, "quarantined")
            self.assertEqual(ing2.reason, "excessive_nesting")

            mislabeled = b'{"patient": "Pranav Deshmukh"}'
            ing3 = ingest_file("misc/mislabeled.csv", mislabeled)
            self.assertEqual(ing3.kind, "quarantined")
            self.assertEqual(ing3.reason, "mislabeled_format")

    def test_hmac_determinism_and_rotation(self) -> None:
        p1 = hmac_pseudonym(b"secA", "mrn:123")
        p2 = hmac_pseudonym(b"secA", "mrn:123")
        p3 = hmac_pseudonym(b"secB", "mrn:123")
        self.assertEqual(p1, p2)
        self.assertNotEqual(p1, p3)
        s1 = hmac_date_shift(b"secA", "mrn:123")
        s2 = hmac_date_shift(b"secB", "mrn:123")
        self.assertNotEqual(s1, 0)
        self.assertNotEqual(s1, s2)


if __name__ == "__main__":
    unittest.main()
