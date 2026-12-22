import tkinter as tk

from matrix_calculator import (
    add, subtract, multiply, transpose, determinant, inverse, MatrixError,
    _format_value,
)


class MatrixCalculatorApp(tk.Tk):
    def __init__(self, size=2):
        super().__init__()
        self.SIZE = size
        self.title("Матричный калькулятор")

        self.entries_a = self._build_matrix_entries(label="Матрица A", col_offset=0)
        self.entries_b = self._build_matrix_entries(label="Матрица B", col_offset=self.SIZE + 1)

        self.buttons = {}
        actions = [
            ("add", "A + B", self.on_add),
            ("subtract", "A - B", self.on_subtract),
            ("multiply", "A x B", self.on_multiply),
            ("transpose_a", "Aᵀ", self.on_transpose_a),
            ("determinant_a", "det(A)", self.on_determinant_a),
            ("inverse_a", "A⁻¹", self.on_inverse_a),
        ]
        buttons_per_row = 3
        button_row_start = 1 + self.SIZE
        for idx, (key, label, handler) in enumerate(actions):
            btn = tk.Button(self, text=label, command=handler)
            btn.grid(row=button_row_start + idx // buttons_per_row, column=idx % buttons_per_row)
            self.buttons[key] = btn

        button_rows_used = -(-len(actions) // buttons_per_row)
        result_row = button_row_start + button_rows_used
        self.result_text = tk.Text(self, width=40, height=8)
        self.result_text.grid(row=result_row, column=0, columnspan=self.SIZE * 2 + 1)

    def _build_matrix_entries(self, label, col_offset):
        tk.Label(self, text=label).grid(row=0, column=col_offset, columnspan=self.SIZE)
        entries = []
        for i in range(self.SIZE):
            row_entries = []
            for j in range(self.SIZE):
                e = tk.Entry(self, width=6)
                e.grid(row=1 + i, column=col_offset + j)
                e.insert(0, "0")
                row_entries.append(e)
            entries.append(row_entries)
        return entries

    def _read_matrix(self, entries):
        result = []
        for row in entries:
            parsed_row = []
            for entry in row:
                text = entry.get().strip()
                try:
                    parsed_row.append(float(text))
                except ValueError:
                    raise MatrixError(f"Некорректное значение ячейки: '{text}'")
            result.append(parsed_row)
        return result

    def _show_result(self, matrix_or_text):
        self.result_text.delete("1.0", tk.END)
        if isinstance(matrix_or_text, str):
            self.result_text.insert(tk.END, matrix_or_text)
        else:
            for row in matrix_or_text:
                self.result_text.insert(tk.END, " ".join(_format_value(v) for v in row) + "\n")

    def _show_error(self, message):
        self.result_text.delete("1.0", tk.END)
        self.result_text.insert(tk.END, f"Ошибка: {message}")

    def on_add(self):
        self._safe_run(lambda: add(self._read_matrix(self.entries_a), self._read_matrix(self.entries_b)))

    def on_subtract(self):
        self._safe_run(lambda: subtract(self._read_matrix(self.entries_a), self._read_matrix(self.entries_b)))

    def on_multiply(self):
        self._safe_run(lambda: multiply(self._read_matrix(self.entries_a), self._read_matrix(self.entries_b)))

    def on_transpose_a(self):
        self._safe_run(lambda: transpose(self._read_matrix(self.entries_a)))

    def on_determinant_a(self):
        self._safe_run(lambda: f"{determinant(self._read_matrix(self.entries_a)):.6g}")

    def on_inverse_a(self):
        self._safe_run(lambda: inverse(self._read_matrix(self.entries_a)))

    def _safe_run(self, action):
        try:
            self._show_result(action())
        except MatrixError as e:
            self._show_error(str(e))


if __name__ == "__main__":
    app = MatrixCalculatorApp()
    app.mainloop()