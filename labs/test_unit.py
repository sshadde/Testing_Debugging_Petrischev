import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import matrix_calculator as mc
from matrix_calculator import inverse, print_matrix, MatrixError


class TestShapeHelperUnit(unittest.TestCase):
    def test_shape_of_rectangular_matrix(self):
        self.assertEqual(mc._shape([[1, 2, 3], [4, 5, 6]]), (2, 3))

    def test_shape_of_empty_matrix_is_zero_zero(self):
        self.assertEqual(mc._shape([]), (0, 0))

    def test_shape_raises_on_ragged_rows(self):
        with self.assertRaises(MatrixError):
            mc._shape([[1, 2], [3]])


class TestPrintMatrixOutputUnit(unittest.TestCase):
    def _captured_output(self, matrix):
        buf = io.StringIO()
        with redirect_stdout(buf):
            print_matrix(matrix)
        return buf.getvalue()

    def test_print_matrix_formats_integers_without_decimal_point(self):
        output = self._captured_output([[1, 2], [3, 4]])
        self.assertEqual(output, "1 2\n3 4\n")

    def test_print_matrix_formats_floats_with_four_significant_digits(self):
        output = self._captured_output([[1.23456, 2.0]])
        self.assertEqual(output, "1.235 2\n")

    def test_print_matrix_handles_negative_numbers(self):
        output = self._captured_output([[-1, 2], [3, -4.5]])
        self.assertEqual(output, "-1 2\n3 -4.5\n")


class TestInverseIsolatedFromDeterminant(unittest.TestCase):
    @patch("matrix_calculator.determinant")
    def test_inverse_raises_when_determinant_reports_zero(self, mock_det):
        mock_det.return_value = 0
        a = [[10, 0], [0, 10]]
        with self.assertRaises(MatrixError):
            inverse(a)
        mock_det.assert_called_once_with(a)

    @patch("matrix_calculator.determinant")
    def test_inverse_calls_determinant_expected_number_of_times(self, mock_det):
        mock_det.return_value = 5
        a = [[1, 2], [3, 4]]
        inverse(a)
        self.assertEqual(mock_det.call_count, 1 + 2 * 2)

    @patch("matrix_calculator.determinant")
    def test_inverse_divides_cofactors_by_mocked_determinant(self, mock_det):
        mock_det.return_value = 2
        a = [[1, 2], [3, 4]]
        result = inverse(a)
        for row in result:
            for value in row:
                self.assertAlmostEqual(abs(value), 1.0, places=9)


if __name__ == "__main__":
    unittest.main(verbosity=2)