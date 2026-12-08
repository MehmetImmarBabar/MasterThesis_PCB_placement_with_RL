import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from circuit_annotations import annotate_nets
from compare_ppo_warm_start import circuit_paths


class BuckWorkflowTests(unittest.TestCase):
    def test_explicit_external_rail_annotation_and_invalid_net(self):
        data=dict(components={'J2':dict(nets={'VDC':'1','GND':'2'})})
        annotate_nets(data,['VDC'],[])
        self.assertEqual(data['components']['J2']['placement_input_nets'],'VDC')
        annotate_nets(data,['VDC'],[])
        self.assertEqual(data['components']['J2']['placement_input_nets'],'VDC')
        with self.assertRaises(ValueError):
            annotate_nets(data,['wrong'],[])

    def test_prepared_circuit_requires_unchanged_source_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            record=dict(input_nets=['VDC'],output_nets=['V_out'])
            for key in ('sch','pcb'):
                path=root/key
                path.write_text('test')
                record[key]=str(path)
                record[key+'_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
            (root/'circuit.json').write_text(json.dumps(record))
            self.assertEqual(circuit_paths(root),record)
            (root/'pcb').write_text('modified')
            with self.assertRaises(ValueError):
                circuit_paths(root)
