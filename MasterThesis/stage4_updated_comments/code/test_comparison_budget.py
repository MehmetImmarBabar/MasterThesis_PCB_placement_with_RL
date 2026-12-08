import unittest
from compare_learning import training_schedule,balanced_budget


class BudgetTests(unittest.TestCase):
    def test_rollouts_and_batches_divide_target(self):
        for steps in (2,20,1500,5000,5003,20000):
            rollout,batch=training_schedule(steps)
            self.assertEqual(steps%rollout,0)
            self.assertEqual(rollout%batch,0)
            self.assertGreaterEqual(rollout,2)

    def test_incomplete_or_different_updates_not_balanced(self):
        rows=[dict(actual_steps=5000,updates=50)]*6
        self.assertTrue(balanced_budget(rows,6,5000,50))
        self.assertFalse(balanced_budget(rows[:5],6,5000,50))
        self.assertFalse(balanced_budget(rows,6,5000,60))
        self.assertFalse(balanced_budget(rows,6,6000,50))
