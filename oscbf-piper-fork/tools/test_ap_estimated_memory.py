import unittest
import torch
from ap_estimated_memory import EstimatedMemory


class MemoryTests(unittest.TestCase):
    def fixture(self, w=3, n=2):
        driver = EstimatedMemory(n, 'cpu', window=w)
        rt = torch.tensor([[1., 0., 0.]], dtype=torch.float64).repeat(n, 1)
        up = torch.tensor([[0., 1., 0.]], dtype=torch.float64).repeat(n, 1)
        return driver, rt, up

    def test_known_gradient_and_independent_missing_history(self):
        d, rt, up = self.fixture()
        x = torch.zeros(2, 3, dtype=torch.float64)
        active = torch.ones(2, dtype=torch.bool)
        for k, direction in enumerate(([0,0,0], [.001,0,0], [0,.001,0], [.001,.001,0])):
            motion = torch.tensor([direction, direction], dtype=torch.float64)
            x += motion
            hat = .4 + 2*x[:,0] + 3*x[:,1]
            live = active.clone()
            if k == 2:
                hat[1] = float('nan'); live[1] = False
            result = d.command(k, hat, live, motion, rt, up, active)
        expected = torch.tensor([2., 3.], dtype=torch.float64)
        expected /= expected.norm()
        self.assertTrue(torch.allclose(result[0], expected, atol=.002))
        self.assertEqual(d.count.tolist(), [3, 0])
        self.assertTrue(torch.isfinite(result).all())
        self.assertEqual(result[1].tolist(), [1., 0.])

    def test_stop_and_reentry_clear_memory(self):
        d, rt, up = self.fixture(n=1)
        active = torch.tensor([True]); off = torch.tensor([False])
        v = torch.tensor([.5], dtype=torch.float64)
        motion = torch.tensor([[.001, 0., 0.]], dtype=torch.float64)
        for k in range(5):
            d.command(k, v+k*.01, active, motion, rt, up, active)
        self.assertEqual(d.count.item(), 3)
        d.command(5, v, active, motion, rt, up, off)
        d.command(6, v, active, motion, rt, up, active)
        self.assertEqual(d.count.item(), 0)


if __name__ == '__main__':
    unittest.main()
