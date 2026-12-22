import unittest
from matrix_calculator import (
    add, subtract, multiply, scalar_multiply, transpose,
    determinant, inverse, MatrixError
)


class TestAddSubtract(unittest.TestCase):
    def test_add_valid_same_shape(self):
        self.assertEqual(add([[1, 2]], [[3, 4]]), [[4, 6]])

    def test_subtract_valid_same_shape(self):
        self.assertEqual(subtract([[5, 5]], [[2, 1]]), [[3, 4]])

    def test_add_incompatible_shapes_raises(self):
        with self.assertRaises(MatrixError):
            add([[1, 2]], [[1, 2, 3]])

    def test_add_1x1(self):
        self.assertEqual(add([[7]], [[3]]), [[10]])


class TestMultiply(unittest.TestCase):
    def test_multiply_valid_2x2(self):
        a = [[1, 2], [3, 4]]
        b = [[5, 6], [7, 8]]
        self.assertEqual(multiply(a, b), [[19, 22], [43, 50]])

    def test_multiply_incompatible_dims_raises(self):
        a = [[1, 2, 3]]
        b = [[1, 2]]
        with self.assertRaises(MatrixError):
            multiply(a, b)

    def test_multiply_by_identity(self):
        a = [[2, 3], [4, 5]]
        identity = [[1, 0], [0, 1]]
        self.assertEqual(multiply(a, identity), a)

    def test_multiply_non_square_valid(self):
        a = [[1, 2, 3]]
        b = [[1], [1], [1]]
        self.assertEqual(multiply(a, b), [[6]])


class TestScalarAndTranspose(unittest.TestCase):
    def test_scalar_multiply_by_zero(self):
        self.assertEqual(scalar_multiply([[1, 2], [3, 4]], 0), [[0, 0], [0, 0]])

    def test_scalar_multiply_negative(self):
        self.assertEqual(scalar_multiply([[1, -2]], -1), [[-1, 2]])

    def test_transpose_square(self):
        self.assertEqual(transpose([[1, 2], [3, 4]]), [[1, 3], [2, 4]])

    def test_transpose_rectangular(self):
        self.assertEqual(transpose([[1, 2, 3]]), [[1], [2], [3]])


class TestDeterminant(unittest.TestCase):
    def test_determinant_1x1(self):
        self.assertEqual(determinant([[5]]), 5)

    def test_determinant_2x2(self):
        self.assertEqual(determinant([[1, 2], [3, 4]]), -2)

    def test_determinant_3x3(self):
        a = [[6, 1, 1], [4, -2, 5], [2, 8, 7]]
        self.assertEqual(determinant(a), -306)

    def test_determinant_non_square_raises(self):
        with self.assertRaises(MatrixError):
            determinant([[1, 2, 3], [4, 5, 6]])

    def test_determinant_zero_matrix(self):
        self.assertEqual(determinant([[0, 0], [0, 0]]), 0)


class TestInverse(unittest.TestCase):
    def test_inverse_valid_2x2(self):
        a = [[4, 7], [2, 6]]
        inv = inverse(a)
        product = multiply(a, inv)
        for i in range(2):
            for j in range(2):
                expected = 1.0 if i == j else 0.0
                self.assertAlmostEqual(product[i][j], expected, places=9)

    def test_inverse_singular_matrix_raises(self):
        singular = [[1, 2], [2, 4]]
        with self.assertRaises(MatrixError):
            inverse(singular)

    def test_inverse_1x1(self):
        self.assertEqual(inverse([[4]]), [[0.25]])

    def test_inverse_non_square_raises(self):
        with self.assertRaises(MatrixError):
            inverse([[1, 2, 3], [4, 5, 6]])


if __name__ == "__main__":
    unittest.main(verbosity=2)
