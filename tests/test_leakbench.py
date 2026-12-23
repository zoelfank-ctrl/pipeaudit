"""Tests for the LeakBench S stratum generator and runner."""

import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from benchmark.leakbench import catalog, generator, runner
from pipeaudit import semantics


class TestCatalog(unittest.TestCase):
    def test_counts_and_ids(self):
        self.assertEqual(len(catalog.DATASETS), 20)
        self.assertEqual(len(catalog.PATTERNS), 20)
        self.assertEqual(len({d.id for d in catalog.DATASETS}), 20)
        self.assertEqual(len({p.name for p in catalog.PATTERNS}), 20)
        self.assertEqual(len({p.id for p in catalog.PATTERNS}), 20)

    def test_expected_defects_use_registered_operators_and_families(self):
        for p in catalog.PATTERNS:
            for op, fam in p.expected:
                self.assertIn(fam, semantics.FAMILY_LABELS, (p.name, fam))
                spec = semantics.get_spec(op)
                self.assertIsNotNone(spec, (p.name, op))
                # duplicate_rows is derived by the static pass (contamination through
                # replicated rows), so the operator's own family differs for such patterns
                self.assertTrue(
                    fam == spec.family or fam == "duplicate_rows", (p.name, op)
                )

    def test_all_patterns_have_renderers(self):
        from benchmark.leakbench.patterns import RENDERERS

        self.assertEqual(set(RENDERERS), {p.name for p in catalog.PATTERNS})

    def test_families_cover_every_detected_family(self):
        fams = {p.family for p in catalog.PATTERNS} | {f for p in catalog.PATTERNS for _, f in p.expected}
        self.assertTrue(
            {
                "full_data_scaling",
                "full_data_decomposition",
                "full_data_feature_selection",
                "full_data_imputation",
                "target_encoding",
                "full_data_model_fit",
                "duplicate_rows",
            }.issubset(fams)
        )


class TestGeneratorAndRunner(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.patterns = ["scaler_full_fit", "oversample_before_split"]
        self.datasets = ["iris", "syn_small_sample"]

    def test_generate_manifest_and_determinism(self):
        out = os.path.join(self.tmp, "cases")
        entries = generator.generate(out, datasets=self.datasets, patterns=self.patterns, quiet=True)
        self.assertEqual(len(entries), 4)
        self.assertTrue(os.path.exists(os.path.join(out, "manifest.jsonl")))
        for e in entries:
            for rel in e["files"].values():
                self.assertTrue(os.path.exists(os.path.join(out, rel)), rel)
        manifest = generator.load_manifest(out)
        self.assertEqual([e["case_id"] for e in manifest], [e["case_id"] for e in entries])
        # deterministic output
        out2 = os.path.join(self.tmp, "cases2")
        generator.generate(out2, datasets=self.datasets, patterns=self.patterns, quiet=True)
        for e in entries:
            for rel in e["files"].values():
                with open(os.path.join(out, rel), "rb") as f1, open(os.path.join(out2, rel), "rb") as f2:
                    self.assertEqual(f1.read(), f2.read())

    def test_run_smoke(self):
        out = os.path.join(self.tmp, "cases")
        generator.generate(out, datasets=self.datasets, patterns=self.patterns, quiet=True)
        summary = runner.run_benchmark(
            out,
            seeds=[0],
            workers=1,
            out_path=os.path.join(self.tmp, "res.json"),
            md_path=os.path.join(self.tmp, "res.md"),
            verbose=False,
        )
        self.assertEqual(summary["cases"], 4)
        self.assertEqual(summary["errors"], [])
        det = summary["detection"]
        self.assertEqual(det["case_level"]["detected"], 4)
        self.assertEqual(det["defect_level"]["fp"], 0)
        self.assertEqual(det["clean_control"]["flagged_cases"], 0)
        by_family = det["by_family"]
        self.assertEqual(by_family["duplicate_rows"]["cases"], 2)
        self.assertEqual(by_family["duplicate_rows"]["detected_cases"], 2)
        # oversample-before-split changes the evaluation rows -> not comparable
        self.assertEqual(by_family["duplicate_rows"]["magnitude"]["cases"], 0)
        self.assertEqual(by_family["full_data_scaling"]["magnitude"]["cases"], 2)
        self.assertEqual(by_family["full_data_scaling"]["magnitude"]["exact_rate"], 1.0)
        # files written
        with open(os.path.join(self.tmp, "res.json"), encoding="utf-8") as f:
            data = json.load(f)
        self.assertEqual(data["cases"], 4)
        with open(os.path.join(self.tmp, "res.md"), encoding="utf-8") as f:
            self.assertIn("LeakBench S stratum", f.read())

    def test_magnitude_stats_excludes_non_comparable(self):
        recs = [
            {"comparable": True, "abs_error": 0.0, "delta_ref": 0.02, "delta_cf": 0.02},
            {"comparable": False, "abs_error": None, "delta_ref": 0.50, "delta_cf": 0.01},
        ]
        st = runner._magnitude_stats(recs)
        self.assertEqual(st["cases"], 1)
        self.assertEqual(st["mean_delta_ref"], 0.02)
        self.assertEqual(st["mean_delta_cf"], 0.02)
        self.assertEqual(st["positive_delta_ref_rate"], 1.0)
        self.assertEqual(st["positive_delta_cf_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
