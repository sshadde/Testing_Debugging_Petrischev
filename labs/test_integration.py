import unittest

from matrix_calculator import (
    add, subtract, multiply, scalar_multiply, transpose,
    determinant, inverse, MatrixError,
)


class TestLinearSystemPipeline(unittest.TestCase):
    """Сценарий: решение системы линейных уравнений A*x = b через x = A^-1 * b.
    Задействует связку inverse() -> multiply()."""

    def test_solve_2x2_system_via_inverse_and_multiply(self):
        A = [[2, 1], [1, 1]]
        b = [[3], [2]]
        x = multiply(inverse(A), b)
        check = multiply(A, x)
        for i in range(2):
            self.assertAlmostEqual(check[i][0], b[i][0], places=9)

    def test_solve_3x3_system(self):
        A = [[3, 2, -1], [2, -2, 4], [-1, 0.5, -1]]
        b = [[1], [-2], [0]]
        x = multiply(inverse(A), b)
        check = multiply(A, x)
        for i in range(3):
            self.assertAlmostEqual(check[i][0], b[i][0], places=6)


class TestWeightedCombinationPipeline(unittest.TestCase):
    """Сценарий: вычисление взвешенной комбинации k1*A + k2*B - k3*C.
    Задействует связку scalar_multiply() -> add() -> subtract()."""

    def test_weighted_combination_matches_manual_calculation(self):
        A = [[1, 2], [3, 4]]
        B = [[5, 6], [7, 8]]
        C = [[1, 1], [1, 1]]
        k1, k2, k3 = 2, 0.5, 3

        result = subtract(add(scalar_multiply(A, k1), scalar_multiply(B, k2)),
                           scalar_multiply(C, k3))

        expected = [
            [2 * 1 + 0.5 * 5 - 3 * 1, 2 * 2 + 0.5 * 6 - 3 * 1],
            [2 * 3 + 0.5 * 7 - 3 * 1, 2 * 4 + 0.5 * 8 - 3 * 1],
        ]
        for i in range(2):
            for j in range(2):
                self.assertAlmostEqual(result[i][j], expected[i][j], places=9)


class TestTransposeMultiplyIdentity(unittest.TestCase):
    """Сценарий: проверка алгебраического тождества (A*B)^T = B^T * A^T.
    Задействует связку multiply() -> transpose()."""

    def test_transpose_of_product_equals_product_of_transposes_reversed(self):
        A = [[1, 2, 3], [4, 5, 6]]
        B = [[7, 8], [9, 10], [11, 12]]

        left = transpose(multiply(A, B))
        right = multiply(transpose(B), transpose(A))

        self.assertEqual(left, right)


class TestDeterminantOfCombinedMatrix(unittest.TestCase):
    """Сценарий: определитель матрицы, полученной как результат цепочки
    сложения/вычитания. Задействует связку add() -> subtract() -> determinant()."""

    def test_determinant_after_combination_pipeline(self):
        A = [[4, 2], [1, 3]]
        B = [[1, 0], [0, 1]]
        C = [[2, 1], [1, 2]]

        combined = subtract(add(A, B), C)
        self.assertEqual(combined, [[3, 1], [0, 2]])
        self.assertEqual(determinant(combined), 6)


class TestErrorAcrossPipeline(unittest.TestCase):
    """Сценарий: несовместимость размерностей, возникшая на раннем шаге
    цепочки вычислений, должна корректно прерывать весь пайплайн
    исключением MatrixError, а не давать неверный числовой результат."""

    def test_incompatible_shapes_stop_pipeline_at_add(self):
        A = [[1, 2], [3, 4]]
        B = [[1, 2, 3]]
        with self.assertRaises(MatrixError):
            combined = add(A, B)
            multiply(combined, A)

    def test_singular_matrix_stops_pipeline_at_inverse(self):
        A = [[2, 4], [1, 2]]
        b = [[1], [1]]
        with self.assertRaises(MatrixError):
            x = multiply(inverse(A), b)

    def test_dimension_mismatch_detected_before_solving_system(self):
        A = [[1, 2], [3, 4]]
        b = [[1], [2], [3]]
        with self.assertRaises(MatrixError):
            multiply(inverse(A), b)


if __name__ == "__main__":
    unittest.main(verbosity=2)