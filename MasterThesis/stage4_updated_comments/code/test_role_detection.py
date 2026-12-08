"""Run with: python -m unittest discover -s code -p test_role_detection.py"""
import unittest
import networkx as nx
from role_detection import detect_roles


class RoleDetectionTests(unittest.TestCase):
    def boost(self):
        g = nx.Graph()
        g.add_node("J10", value="Input", nets=["supply", "GND"])
        g.add_node("J20", value="Output", nets=["load", "GND"])
        g.add_node("L4", nets=["supply", "node"])
        g.add_node("D8", nets=["node", "load"])
        g.add_node("Q3", nets=["node", "sense", "drive"])
        g.add_node("U9", nets=["drive", "sense", "feedback", "local_vcc"],
                   net_pin_roles={"drive": "GATE", "sense": "CS", "feedback": "FB", "local_vcc": "VCC"})
        return g

    def test_boost_without_vin_vout_pins(self):
        r = detect_roles(self.boost())
        self.assertEqual(r["components"]["U9"]["role"], "controller")
        self.assertEqual(r["nets"]["supply"]["role"], "input")
        self.assertEqual(r["nets"]["load"]["role"], "output")
        self.assertEqual(r["nets"]["node"]["role"], "switching")
        self.assertNotIn("local_vcc", r["nets"])
        self.assertNotIn("GND", r["nets"])

    def test_buck_out_is_switching_not_output(self):
        g = nx.Graph()
        g.add_node("U5", nets=["VIN", "mid"], net_pin_roles={"VIN": "VIN", "mid": "OUT"})
        g.add_node("L7", nets=["mid", "VOUT"])
        r = detect_roles(g)
        self.assertEqual(r["components"]["U5"]["role"], "integrated_regulator")
        self.assertEqual(r["nets"]["mid"]["role"], "switching")
        self.assertEqual(r["nets"]["VOUT"]["role"], "output")

    def test_conflicting_labels_stay_ambiguous(self):
        g = self.boost()
        g.nodes["J20"]["nets"] = ["supply", "GND"]
        self.assertEqual(detect_roles(g)["nets"]["supply"]["role"], "ambiguous")

    def test_explicit_net_wins_and_conflicting_overrides_do_not(self):
        g = self.boost()
        g.nodes["U9"]["placement_output_nets"] = "supply"
        self.assertEqual(detect_roles(g)["nets"]["supply"]["role"], "output")
        g.nodes["U9"]["placement_input_nets"] = "supply"
        self.assertEqual(detect_roles(g)["nets"]["supply"]["role"], "ambiguous")

    def test_unknown_annotations_fail_early(self):
        g = self.boost()
        g.nodes["U9"]["placement_output_nets"] = "typo"
        with self.assertRaises(ValueError):
            detect_roles(g)

    def test_unknown_circuit_warns(self):
        g = nx.Graph()
        g.add_node("U1", nets=["local"], net_pin_roles={"local": "VCC"})
        r = detect_roles(g)
        self.assertEqual(len(r["warnings"]), 2)
        self.assertFalse(r["nets"])


if __name__ == "__main__":
    unittest.main()
