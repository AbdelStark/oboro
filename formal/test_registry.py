"""Regression cases for evidence promotion and incomplete registries."""
import json
import unittest

from check import ROOT, check_registry


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.registry = json.loads((ROOT / "formal/obligations.json").read_text())
        self.first = self.registry["obligations"][0]

    def test_promotion_requires_a_proof_build(self):
        self.first["status"] = "mechanized"
        with self.assertRaisesRegex(ValueError, "proof build"):
            check_registry(self.registry)

    def test_theorem_reference_requires_a_proof_build(self):
        self.first["theorem"] = "Unbuilt.claim"
        with self.assertRaisesRegex(ValueError, "proof build"):
            check_registry(self.registry)

    def test_open_obligations_require_premises_and_finite_checks(self):
        for key in ("premises", "finite_checks"):
            with self.subTest(key=key):
                previous = self.first[key]
                self.first[key] = []
                with self.assertRaisesRegex(ValueError, "missing open-obligation evidence"):
                    check_registry(self.registry)
                self.first[key] = previous

    def test_repeated_obligation_cannot_replace_another(self):
        self.registry["obligations"][1]["id"] = self.first["id"]
        with self.assertRaisesRegex(ValueError, "duplicated"):
            check_registry(self.registry)

    def test_finite_source_must_run(self):
        self.first["finite_checks"] = ["formal/README.md"]
        with self.assertRaisesRegex(ValueError, "executed check"):
            check_registry(self.registry)

    def test_missing_finite_evidence_is_rejected(self):
        self.first["finite_checks"] = ["formal/missing-evidence"]
        with self.assertRaisesRegex(ValueError, "missing repository source"):
            check_registry(self.registry)
