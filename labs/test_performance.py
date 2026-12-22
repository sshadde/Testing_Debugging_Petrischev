import random
import time
import unittest

from matrix_calculator import multiply, determinant, inverse


def rand_matrix(rows, cols=None, seed=None):
    rng = random.Random(seed)
    cols = cols or rows
    return [[rng.uniform(-5, 5) for _ in range(cols)] for _ in range(rows)]


class TestMultiplyPerformance(unittest.TestCase):
    def _timed_multiply(self, n):
        a = rand_matrix(n, seed=1)
        b = rand_matrix(n, seed=2)
        start = time.perf_counter()
        multiply(a, b)
        return time.perf_counter() - start

    def test_multiply_100x100_completes_within_budget(self):
        elapsed = self._timed_multiply(100)
        self.assertLess(elapsed, 2.0,
                         f"умножение 100x100 заняло {elapsed:.3f} с")

    def test_multiply_time_grows_roughly_as_expected(self):
        t_small = self._timed_multiply(40)
        t_large = self._timed_multiply(80)
        self.assertLess(t_large, t_small * 25 + 0.05,
                         f"рост времени непропорционален: {t_small:.4f}с -> {t_large:.4f}с")


class TestDeterminantStress(unittest.TestCase):
    def _timed_determinant(self, n):
        a = rand_matrix(n, seed=3)
        start = time.perf_counter()
        determinant(a)
        return time.perf_counter() - start

    def test_determinant_up_to_8x8_within_budget(self):
        for n in (4, 6, 8):
            with self.subTest(n=n):
                elapsed = self._timed_determinant(n)
                self.assertLess(elapsed, 1.0,
                                 f"determinant({n}x{n}) занял {elapsed:.3f} с")

    def test_determinant_growth_is_factorial_not_polynomial(self):
        t8 = self._timed_determinant(8)
        t9 = self._timed_determinant(9)
        self.assertGreater(t9, t8 * 3,
                            "рост времени determinant() оказался медленнее ожидаемого факториального")


class TestInversePerformance(unittest.TestCase):
    def test_inverse_7x7_completes_within_budget(self):
        a = rand_matrix(7, seed=4)
        start = time.perf_counter()
        inverse(a)
        elapsed = time.perf_counter() - start
        self.assertLess(elapsed, 2.0,
                         f"inverse(7x7) занял {elapsed:.3f} с")

    @unittest.expectedFailure
    def test_inverse_10x10_known_performance_defect(self):
        a = rand_matrix(10, seed=4)
        start = time.perf_counter()
        inverse(a)
        elapsed = time.perf_counter() - start
        self.assertLess(elapsed, 5.0,
                         f"inverse(10x10) занял {elapsed:.3f} с")


if __name__ == "__main__":
    unittest.main(verbosity=2)