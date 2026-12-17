import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import unittest
import quadrature_weak
import rk_recovery
import rk_natural_recovery


class RecoveryChecks(unittest.TestCase):
    def test_quadrature_weak_checks(self):
        self.assertTrue(all(quadrature_weak.verify().values()))

    def test_rk_engineered_checks(self):
        self.assertTrue(all(rk_recovery.verify().values()))

    def test_rk_natural_checks(self):
        self.assertTrue(all(rk_natural_recovery.verify().values()))


if __name__ == '__main__':
    unittest.main()
