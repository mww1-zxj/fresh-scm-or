"""An outbound lot cannot support either a second sale or waste at its source."""
import unittest
import numpy as np
from src.config import AGE_BUCKETS
from src.or_model import ORModel
from src.simulator import Simulator


class TransferBalance(unittest.TestCase):
    def test_dc_cutoff_mixed_remaining_lives(self):
        meta = [dict(cost=10., price=20., shelf_days=2)]
        model = ORModel(meta, horizon=4, allow_transfer=True)
        # Receiver cannot order. Only the second lot survives to the next slot.
        for bucket in range(1, AGE_BUCKETS):
            with self.subTest(bucket=bucket):
                sim = Simulator(meta).reset(np.zeros(3), np.random.default_rng(0))
                sim.lots[0, [0, bucket]] = 20
                demand = np.zeros((4, 3))
                demand[1, :2] = 20
                order, move, _ = model.solve(demand, sim.age_profile(), sim.pending,
                                             dc_cap_by_store=[1500, 0, 1500])
                np.testing.assert_allclose(order, [20, 0, 0], atol=1e-6)
                self.assertAlmostEqual(move[0][0, bucket], 20)
                now = sim.step(demand[0], order, move)
                self.assertAlmostEqual(now['waste'], 20)
                np.testing.assert_allclose(sim.inv, [0, 20, 0], atol=1e-6)
                later = sim.step(demand[1], np.zeros(3), {})
                self.assertAlmostEqual(later['sales'], 40)
                self.assertAlmostEqual(later['shortage'], 0)
                self.assertAlmostEqual(sim.inv.sum(), 0)
