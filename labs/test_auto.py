import unittest

from matrix_calculator import (
    add, subtract, multiply, scalar_multiply, transpose,
    determinant, inverse, MatrixError,
)


def identity(n):
    return [[1 if i == j else 0 for j in range(n)] for i in range(n)]


class TestAddSubtractDataDriven(unittest.TestCase):
    def setUp(self):
        self.cases_add = [
            ([[1, 2]], [[3, 4]], [[4, 6]]),
            ([[0, 0]], [[0, 0]], [[0, 0]]),
            ([[-1, -2]], [[1, 2]], [[0, 0]]),
            ([[1.5, 2.5]], [[0.5, 0.5]], [[2.0, 3.0]]),
        ]

    def test_add_on_dataset(self):
        for a, b, expected in self.cases_add:
            with self.subTest(a=a, b=b):
                self.assertEqual(add(a, b), expected)

    def test_subtract_is_inverse_of_add(self):
        a = [[3, 1], [0, -2]]
        b = [[5, -4], [2, 2]]
        self.assertEqual(subtract(add(a, b), b), a)


class TestScalabilityAcrossSizes(unittest.TestCase):
    def test_identity_multiply_preserves_matrix(self):
        for size in range(1, 6):
            with self.subTest(size=size):
                a = [[i * size + j + 1 for j in range(size)] for i in range(size)]
                self.assertEqual(multiply(a, identity(size)), a)

    def test_determinant_of_identity_is_one(self):
        for n in range(1, 7):
            with self.subTest(n=n):
                self.assertEqual(determinant(identity(n)), 1)


class TestInvariants(unittest.TestCase):
    def test_double_transpose_returns_original(self):
        a = [[1, 2, 3], [4, 5, 6]]
        self.assertEqual(transpose(transpose(a)), a)

    def test_inverse_of_inverse_returns_original(self):
        a = [[4, 7], [2, 6]]
        inv_inv = inverse(inverse(a))
        for i in range(2):
            for j in range(2):
                self.assertAlmostEqual(inv_inv[i][j], a[i][j], places=9)

    def test_product_with_inverse_is_identity(self):
        a = [[4, 7], [2, 6]]
        product = multiply(a, inverse(a))
        for i in range(2):
            for j in range(2):
                self.assertAlmostEqual(product[i][j], identity(2)[i][j], places=9)

    def test_multiply_associativity(self):
        a = [[1, 2, 0], [0, 1, 3], [4, 0, 1]]
        b = [[2, 0, 1], [1, 3, 0], [0, 1, 2]]
        c = [[1, 1, 0], [0, 2, 1], [3, 0, 1]]
        self.assertEqual(multiply(multiply(a, b), c), multiply(a, multiply(b, c)))

    def test_scalar_multiply_by_one_is_identity_operation(self):
        a = [[9, -3], [0, 4]]
        self.assertEqual(scalar_multiply(a, 1), a)


class TestRegressionLargeMatrices(unittest.TestCase):
    def test_determinant_5x5_diagonal(self):
        a = [
            [2, 0, 0, 0, 0],
            [0, 3, 0, 0, 0],
            [0, 0, -1, 0, 0],
            [0, 0, 0, 4, 0],
            [0, 0, 0, 0, 5],
        ]
        self.assertEqual(determinant(a), 2 * 3 * -1 * 4 * 5)

    def test_multiply_4x4_by_identity(self):
        a = [[i + j for j in range(4)] for i in range(4)]
        self.assertEqual(multiply(a, identity(4)), a)


class TestInvalidInputAutomated(unittest.TestCase):
    def setUp(self):
        self.invalid_cases = [
            (add, ([[1, 2]], [[1, 2, 3]])),
            (subtract, ([[1, 2]], [[1]])),
            (multiply, ([[1, 2, 3]], [[1, 2]])),
            (determinant, ([[1, 2, 3], [4, 5, 6]],)),
            (inverse, ([[1, 2, 3], [4, 5, 6]],)),
        ]

    def test_invalid_dimensions_raise_matrix_error(self):
        for func, args in self.invalid_cases:
            with self.subTest(func=func.__name__):
                with self.assertRaises(MatrixError):
                    func(*args)

    def test_inverse_of_singular_matrix_raises(self):
        singular = [[2, 4], [1, 2]]
        with self.assertRaises(MatrixError):
            inverse(singular)

    def test_ragged_matrix_raises_on_shape_check(self):
        with self.assertRaises(MatrixError):
            add([[1, 2], [3]], [[1, 2], [3, 4]])


if __name__ == "__main__":
    unittest.main(verbosity=2)
    