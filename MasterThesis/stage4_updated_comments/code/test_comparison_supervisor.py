import sys
import unittest
from comparison_supervisor import wait_for_worker


class SupervisorTests(unittest.TestCase):
    def test_completion_and_failure(self):
        self.assertEqual(wait_for_worker([sys.executable,'-c','pass'],5)['status'],'completed')
        self.assertEqual(wait_for_worker([sys.executable,'-c','raise SystemExit(1)'],5)['status'],'failed')

    def test_deadline_stops_worker(self):
        result = wait_for_worker([sys.executable,'-c','import time; time.sleep(60)'],0.1)
        self.assertEqual(result['status'],'time_limit')
        self.assertIsNotNone(result['exit_code'])
        self.assertLess(result['elapsed_seconds'],5)
