import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from pipeaudit import semantics


class TestSemantics(unittest.TestCase):
    def test_registry_has_40_plus_operators(self):
        self.assertGreaterEqual(len(semantics.REGISTRY), 40)

    def test_families(self):
        self.assertEqual(semantics.get_spec("StandardScaler").family, "full_data_scaling")
        self.assertEqual(semantics.get_spec("SelectKBest").family, "full_data_feature_selection")
        self.assertEqual(semantics.get_spec("LogisticRegression").family, "full_data_model_fit")
        self.assertIsNone(semantics.get_spec("Normalizer").family)
        self.assertIsNone(semantics.get_spec("DoesNotExist"))

    def test_registry_stats(self):
        stats = semantics.registry_stats()
        self.assertEqual(stats["total"], len(semantics.REGISTRY))
        self.assertIn("row_wise_safe", stats)

    def test_register_custom_operator(self):
        semantics.register_operator("MyFancyScaler", "my_pkg", "full_data_scaling")
        try:
            self.assertEqual(semantics.get_spec("MyFancyScaler").family, "full_data_scaling")
        finally:
            semantics.REGISTRY.pop("MyFancyScaler", None)


if __name__ == "__main__":
    unittest.main()
