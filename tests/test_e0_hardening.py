"""Fail-closed regression checks for the E0 live-data gate (mocked API only)."""
from __future__ import annotations
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import jhtdb_e0_runner as e0

class FakeCube:
    def __init__(self, dataset, endpoint_delta=0.0):
        spec = e0.DATASETS[dataset]
        self.dataset = dataset
        self.metadata = {'datasets': {dataset: {'simulation': {'tlims': {
            'upper': spec['last_time'] + endpoint_delta,
            'lower': 0.0,
            'n': spec['n_times'],
            'isDiscrete': False,
        }}}}}

def make_factory(endpoint_delta=0.0):
    def factory(dataset_title, output_path, auth_token):
        return FakeCube(dataset_title, endpoint_delta=endpoint_delta)
    return factory

def fake_get_data(mode):
    def get_data(cube, variable, timepoint, temporal, spatial, op, points, **kwargs):
        expected = e0.DATASETS[cube.dataset]['last_time']
        if timepoint > expected:
            if mode == 'range':
                raise Exception(f"{timepoint} is not a valid time for '{cube.dataset}': must be in the inclusive range of [0, {expected}]")
            if mode == 'timeout':
                raise RuntimeError('HTTP 504 Gateway Timeout')
            return [np.ones((len(points),3))]
        return [np.ones((len(points),3))]
    return get_data

class E0HardenedTests(unittest.TestCase):
    def check_endpoints(self, mode, delta=0.0):
        with tempfile.TemporaryDirectory() as tmp:
            return e0.run_endpoint_checks(make_factory(delta), fake_get_data(mode), Path(tmp), 'testing')

    def test_valid_out_of_range_errors_pass(self):
        actual = self.check_endpoints('range')
        self.assertEqual([x.status for x in actual], ['PASS','PASS'])

    def test_http_504_must_never_count_as_endpoint_success(self):
        actual = self.check_endpoints('timeout')
        self.assertEqual([x.status for x in actual], ['BLOCKED','BLOCKED'])

    def test_bad_metadata_is_a_failure(self):
        actual = self.check_endpoints('range',delta=0.5)
        self.assertEqual([x.status for x in actual], ['FAIL','FAIL'])

    def test_timestamp_rejection_missing_is_failure(self):
        actual = self.check_endpoints('success')
        self.assertEqual([x.status for x in actual], ['FAIL','FAIL'])

    def test_smoke_requires_returned_time_vector(self):
        def get_data(cube,*args,**kwargs):
            return [np.ones((2,3)) for _ in range(120)]
        with tempfile.TemporaryDirectory() as tmp:
            result=e0.run_smoke(object(), get_data, Path(tmp))
            self.assertEqual(result.status, 'BLOCKED')

    def test_documented_yaw_variable_name(self):
        meta = {'datasets': {'diurnal_windfarm': {'parquet': {'turbine_variables': ['Yaw','RotSpeed','power']}}}}
        self.assertIn('Yaw',e0.yaw_candidates(meta))

class ExtractionGateRegressionTests(unittest.TestCase):
    def test_missing_time_vector_is_rejected(self):
        import pandas as pd
        from query_jhtdb import query_dataset
        sensors = pd.DataFrame([{"dataset":"nbl_windfarm", "sensor_id":"s1", "row":1, "column":1,
                                 "offset_D":-1.0, "x":1., "y":2., "z":90.}])
        def no_times(cube, var, t, temporal, spatial, operator, pts, **kwargs):
            return [np.ones((1, 3), dtype=np.float32) for _ in range(4)]
        with self.assertRaisesRegex(ValueError, "no time vector"):
            query_dataset(object(), no_times, sensors, 1.5, 4, 4)

    def test_time_vector_shift_by_half_second_must_not_pass(self):
        import pandas as pd
        from query_jhtdb import query_dataset
        sensors = pd.DataFrame([{"dataset":"nbl_windfarm", "sensor_id":"s1", "row":1, "column":1,
                                 "offset_D":-1.0, "x":1., "y":2., "z":90.}])
        def shifted_times(cube, var, t, temporal, spatial, operator, pts, **kwargs):
            return (np.ones((4, 1, 3), dtype=np.float32), np.array([.5,1.,1.5,2.]))
        with self.assertRaisesRegex(ValueError, "unexpected time vector"):
            query_dataset(object(), shifted_times, sensors, 1.5, 4, 4)

    def test_endpoint_count_mismatch_rejected_before_query(self):
        import pandas as pd
        from query_jhtdb import query_dataset
        sensors=pd.DataFrame([{"x":1.,"y":2.,"z":90.}])
        with self.assertRaisesRegex(ValueError,"endpoint and expected-times"):
            query_dataset(object(), lambda *a, **kw: None, sensors, 4.0, 4, 4)

    def test_e0_report_requires_full_live_and_hashed_evidence(self):
        from query_jhtdb import require_e0_pass
        import json
        required = ["client_version", "neutral_60s_smoke", "nbl_windfarm_endpoint",
                    "diurnal_windfarm_endpoint", "coordinate_force_centroids", "diurnal_yaw_label"]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            checks=[{"name":name,"status":"PASS","evidence":{}} for name in required]
            f=root/'e0_gate_report.json'
            f.write_text(json.dumps({"mode":"dry-run","gate_status":"PASS","checks":checks}))
            with self.assertRaisesRegex(RuntimeError, "full-e0"):
                require_e0_pass(root)
            f.write_text(json.dumps({"mode":"full-e0","gate_status":"PASS","checks":checks}))
            with self.assertRaisesRegex(RuntimeError, "filename"):
                require_e0_pass(root)

    def test_late_times_strict_no_half_second_shift(self):
        a=np.array([86397.5,86398.0])
        b=np.array([86397.0,86397.5])
        self.assertTrue(np.allclose(a,b))  # Documents previous unsafe default tolerance.
        self.assertFalse(np.allclose(a,b,rtol=0.,atol=1e-6))

if __name__ == '__main__':
    unittest.main()
