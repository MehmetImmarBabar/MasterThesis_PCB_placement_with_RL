import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
from main_gnn_ppo_20k import write_json


class RunJsonTests(unittest.TestCase):
    def test_transient_windows_lock_is_retried(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)/'summary.json'
            original = Path.replace
            calls = []
            def replace(source,target):
                calls.append(target)
                if len(calls)==1:
                    raise PermissionError('temporary lock')
                return original(source,target)
            with patch.object(Path,'replace',replace), patch('main_gnn_ppo_20k.time.sleep'):
                write_json(path,{'saved':True})
            self.assertEqual(len(calls),2)
            self.assertEqual(json.loads(path.read_text()),{'saved':True})

    def test_numpy_counters_and_nested_arrays(self):
        with TemporaryDirectory(prefix="stage4_json_test_") as directory:
            path = Path(directory) / "summary.json"
            write_json(path, dict(actual_steps=np.int64(20000), updates=np.int32(200),
                                 nested=dict(valid=np.bool_(True), cost=np.float32(0.25),
                                             samples=np.asarray([1, 2]))))
            result = json.loads(path.read_text())
            self.assertEqual(result["actual_steps"], 20000)
            self.assertEqual(result["nested"], dict(valid=True, cost=0.25, samples=[1, 2]))
            self.assertFalse(path.with_suffix(".partial.json").exists())

    def test_unsupported_object_does_not_destroy_previous_summary(self):
        with TemporaryDirectory(prefix="stage4_json_test_") as directory:
            path = Path(directory) / "summary.json"
            write_json(path, {"stage": "saved"})
            with self.assertRaises(TypeError):
                write_json(path, {"bad": object()})
            self.assertEqual(json.loads(path.read_text()), {"stage": "saved"})


if __name__ == "__main__":
    unittest.main()
