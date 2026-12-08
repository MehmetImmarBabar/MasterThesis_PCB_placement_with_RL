import contextlib
import io
from types import SimpleNamespace
import unittest
from ppo_full_placement import log_encoder_mode


class EncoderModeLogTests(unittest.TestCase):
    def test_static_training_is_explicitly_labelled(self):
        output=io.StringIO()
        with contextlib.redirect_stdout(output):
            version=log_encoder_mode(SimpleNamespace(include_node_state=False),
                SimpleNamespace(dynamic_nodes=False,encoder_version='static_nodes_v1'))
        self.assertEqual(version,'static_nodes_v1')
        self.assertIn('LEGACY STATIC TRAINING',output.getvalue())
        self.assertIn('run_buck_ppo.py',output.getvalue())

    def test_both_mismatch_directions_fail(self):
        for dynamic in (True,False):
            with self.assertRaises(ValueError):
                log_encoder_mode(SimpleNamespace(include_node_state=not dynamic),
                    SimpleNamespace(dynamic_nodes=dynamic,encoder_version='test'))
