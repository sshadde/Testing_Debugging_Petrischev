import unittest

from matrix_calculator_gui import MatrixCalculatorApp


class GuiTestCase(unittest.TestCase):
    def setUp(self):
        self.app = MatrixCalculatorApp()
        self.app.update()

    def tearDown(self):
        self.app.destroy()

    def set_matrix(self, entries, values):
        for row_entries, row_values in zip(entries, values):
            for entry, value in zip(row_entries, row_values):
                entry.delete(0, "end")
                entry.insert(0, str(value))

    def click(self, button_key):
        self.app.buttons[button_key].invoke()
        self.app.update()

    def result(self):
        return self.app.result_text.get("1.0", "end").strip()


class TestWindowLayout(unittest.TestCase):
    def setUp(self):
        self.app = MatrixCalculatorApp()
        self.app.update()

    def tearDown(self):
        self.app.destroy()

    def test_window_has_correct_title(self):
        self.assertEqual(self.app.title(), "Матричный калькулятор")

    def test_all_buttons_present(self):
        expected = {"add", "subtract", "multiply", "transpose_a", "determinant_a", "inverse_a"}
        self.assertEqual(set(self.app.buttons.keys()), expected)

    def test_entry_fields_default_to_zero(self):
        for row in self.app.entries_a + self.app.entries_b:
            for entry in row:
                self.assertEqual(entry.get(), "0")


class TestArithmeticButtonsViaUI(GuiTestCase):
    def test_add_button_shows_correct_sum(self):
        self.set_matrix(self.app.entries_a, [[1, 2], [3, 4]])
        self.set_matrix(self.app.entries_b, [[5, 6], [7, 8]])
        self.click("add")
        self.assertEqual(self.result(), "6 8\n10 12")

    def test_subtract_button_shows_correct_difference(self):
        self.set_matrix(self.app.entries_a, [[5, 5], [5, 5]])
        self.set_matrix(self.app.entries_b, [[1, 2], [3, 4]])
        self.click("subtract")
        self.assertEqual(self.result(), "4 3\n2 1")

    def test_multiply_button_shows_correct_product(self):
        self.set_matrix(self.app.entries_a, [[1, 2], [3, 4]])
        self.set_matrix(self.app.entries_b, [[2, 0], [1, 2]])
        self.click("multiply")
        self.assertEqual(self.result(), "4 4\n10 8")

    def test_transpose_button_shows_transposed_matrix(self):
        self.set_matrix(self.app.entries_a, [[1, 2], [3, 4]])
        self.click("transpose_a")
        self.assertEqual(self.result(), "1 3\n2 4")

    def test_determinant_button_shows_correct_value(self):
        self.set_matrix(self.app.entries_a, [[4, 7], [2, 6]])
        self.click("determinant_a")
        self.assertEqual(self.result(), "10")

    def test_inverse_button_shows_correct_matrix(self):
        self.set_matrix(self.app.entries_a, [[2, 0], [0, 2]])
        self.click("inverse_a")
        self.assertEqual(self.result(), "0.5 0\n0 0.5")


class TestErrorHandlingViaUI(GuiTestCase):
    def test_non_numeric_input_shows_error_in_result_field(self):
        self.set_matrix(self.app.entries_a, [["не число", 2], [3, 4]])
        self.set_matrix(self.app.entries_b, [[1, 1], [1, 1]])
        self.click("add")
        self.assertTrue(self.result().startswith("Ошибка:"))

    def test_singular_matrix_inverse_shows_error_in_result_field(self):
        self.set_matrix(self.app.entries_a, [[2, 4], [1, 2]])  # det = 0
        self.click("inverse_a")
        self.assertTrue(self.result().startswith("Ошибка:"))

    def test_app_survives_error_and_accepts_next_valid_action(self):
        self.set_matrix(self.app.entries_a, [["bad", 0], [0, 0]])
        self.click("determinant_a")
        self.assertTrue(self.result().startswith("Ошибка:"))

        self.set_matrix(self.app.entries_a, [[1, 0], [0, 1]])
        self.click("determinant_a")
        self.assertEqual(self.result(), "1")


if __name__ == "__main__":
    unittest.main(verbosity=2)