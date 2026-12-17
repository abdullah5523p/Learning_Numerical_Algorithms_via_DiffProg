import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import unittest
import quadrature

class QuadratureChecks(unittest.TestCase):
    def test_independent_checks(self):
        self.assertTrue(all(quadrature.verify().values()))

if __name__ == '__main__': unittest.main()
