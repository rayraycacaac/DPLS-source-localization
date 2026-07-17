import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dpls.synthetic import LOW_RANGE, HIGH_RANGE, SyntheticGeneratorConfig, generate_dual_relation_synthetic


class TestSyntheticGenerator(unittest.TestCase):
    def test_family_split_is_disjoint(self) -> None:
        config = SyntheticGeneratorConfig(topology="karate", simulator="ic", num_event_families=6, cascades_per_family=2, seed=7)
        bundle = generate_dual_relation_synthetic(config)
        family_to_split = {family["family_id"]: family["split"] for family in bundle["families"]}
        for cascade in bundle["cascades"]:
            self.assertEqual(cascade["split"], family_to_split[cascade["family_id"]])

    def test_topic_description_is_neutral(self) -> None:
        config = SyntheticGeneratorConfig(topology="karate", simulator="ic", num_event_families=4, cascades_per_family=1, seed=11)
        bundle = generate_dual_relation_synthetic(config)
        banned = ["high", "low", "affinity", "cross-community", "density"]
        for family in bundle["families"]:
            text = family["topic_description"].lower()
            for word in banned:
                self.assertNotIn(word, text)

    def test_density_quadrants_follow_ranges(self) -> None:
        config = SyntheticGeneratorConfig(topology="karate", simulator="ic", num_event_families=4, cascades_per_family=1, seed=13)
        bundle = generate_dual_relation_synthetic(config)
        for family in bundle["families"]:
            aff_label = family["quadrant"]["affinity"]
            cross_label = family["quadrant"]["cross"]
            aff_value = family["rho_bar_aff"]
            cross_value = family["rho_bar_cross"]
            aff_range = LOW_RANGE if aff_label == "low" else HIGH_RANGE
            cross_range = LOW_RANGE if cross_label == "low" else HIGH_RANGE
            self.assertGreaterEqual(aff_value, aff_range[0])
            self.assertLessEqual(aff_value, aff_range[1])
            self.assertGreaterEqual(cross_value, cross_range[0])
            self.assertLessEqual(cross_value, cross_range[1])

    def test_source_counts_include_ratio_pressure_not_only_ten_percent(self) -> None:
        config = SyntheticGeneratorConfig(topology="karate", simulator="ic", num_event_families=5, cascades_per_family=3, seed=19)
        bundle = generate_dual_relation_synthetic(config)
        counts = sorted({cascade["source_count"] for cascade in bundle["cascades"]})
        self.assertIn(1, counts)
        self.assertIn(2, counts)
        self.assertNotEqual(counts, [max(1, int(round(34 * 0.1)))])

    def test_oracle_calibration_default_off(self) -> None:
        config = SyntheticGeneratorConfig(topology="karate", simulator="ic", num_event_families=2, cascades_per_family=1, seed=23)
        bundle = generate_dual_relation_synthetic(config)
        self.assertEqual(bundle["config"]["lambda_cal"], 0.0)
        self.assertFalse(bundle["config"]["enable_oracle_calibration"])


if __name__ == "__main__":
    unittest.main()
