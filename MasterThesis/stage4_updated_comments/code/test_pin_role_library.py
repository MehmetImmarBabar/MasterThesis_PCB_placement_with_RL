"""Run: python -m unittest discover -s code -p 'test_*role*.py'."""
import json
from pathlib import Path
import unittest
import networkx as nx
from pin_role_library import classify_pin, device_profile, load_library, pin_key
from role_detection import detect_roles


class PinLibraryTests(unittest.TestCase):
    def test_all_declared_aliases(self):
        data = json.loads(Path(__file__).with_name("pin_roles.json").read_text())
        for role, entry in data["roles"].items():
            for alias in entry["aliases"]:
                with self.subTest(alias=alias):
                    self.assertEqual(classify_pin(alias), role)

    def test_normalization_and_numbered_channels(self):
        for name, role in {"HDRV2": "gate_drive", "sw_12": "switch_node",
                           "SS/TRK": "soft_start", "~{PGOOD}": "power_good",
                           "ISNS(+)": "current_sense", "SENSE−": "current_sense"}.items():
            self.assertEqual(classify_pin(name), role)
        self.assertNotEqual(pin_key("SENSE+"), pin_key("SENSE-"))

    def test_no_substring_guessing(self):
        for name in ("SWITCH_ENABLE", "OUTRIGGER", "GATEKEEPER", "VIN_SENSE_CUSTOM"):
            self.assertEqual(classify_pin(name), "unknown")
        self.assertEqual(classify_pin("OUT"), "ambiguous_output")
        self.assertEqual(classify_pin("VCC"), "bias_supply")

    def test_profile_matching_is_bounded(self):
        for value, expected in {"LM5155DSSR": "LM5155x", "LM2596S-5": "LM2596",
                                "UC3842AN": "UCx84x", "TPS63070RNMR": "TPS63070",
                                "LTC3780EG#PBF": "LTC3780"}.items():
            self.assertEqual(device_profile(value)[0]["id"], expected)
        for value in ("MYLM2596", "LM25960", "TPS630700", "not a regulator"):
            self.assertIsNone(device_profile(value)[0])

    def test_out_has_device_specific_meaning(self):
        for value, role in (("LM2596S-5", "switch_node"), ("UC3842", "gate_drive"),
                            ("LM317T", "power_output")):
            self.assertEqual(classify_pin("OUT", device_profile(value)[1]), role)

    def test_profile_overrides_do_not_contaminate_other_devices(self):
        classify_pin("OUT", device_profile("LM317")[1])
        self.assertEqual(classify_pin("OUT"), "ambiguous_output")

    def test_multiphase_controller(self):
        g = nx.Graph()
        g.add_node("U1", value="LM5176", nets=["input", "a", "b", "hi", "low", "sense"],
                   net_pin_roles={"input": "VIN", "a": "SW1", "b": "SW2",
                                  "hi": "HDRV1", "low": "LDRV2", "sense": "CS"})
        r = detect_roles(g)
        self.assertEqual(r["components"]["U1"]["role"], "controller")
        self.assertEqual(r["nets"]["a"]["role"], "switching")
        self.assertEqual(r["nets"]["b"]["role"], "switching")
        self.assertNotIn("hi", r["nets"])

    def test_ldo_out_is_output_and_uc3842_out_is_not(self):
        for value, expected in (("LM317T", "output"), ("UC3842", None)):
            g = nx.Graph()
            g.add_node("U1", value=value, nets=["rail", "outnet", "sense"],
                       net_pin_roles={"rail": "VCC", "outnet": "OUT", "sense": "ISENSE"})
            r = detect_roles(g)
            self.assertEqual(r["nets"].get("outnet", {}).get("role"), expected)

    def test_unknown_pins_reported(self):
        g = nx.Graph()
        g.add_node("U1", value="CUSTOM123", nets=["x"], net_pin_roles={"x": "MYSTERY"})
        self.assertEqual(detect_roles(g)["unresolved_pins"], {"U1": ["MYSTERY"]})

    def test_library_is_cached(self):
        self.assertIs(load_library(), load_library())


if __name__ == "__main__":
    unittest.main()
