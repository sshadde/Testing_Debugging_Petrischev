class MatrixError(ValueError):
    pass

def _shape(m):
    rows = len(m)
    cols = len(m[0]) if rows else 0
    for row in m:
        if len(row) != cols:
            raise MatrixError("Некорректная матрица: строки разной длины")
    return rows, cols


def add(a, b):
    ra, ca = _shape(a)
    rb, cb = _shape(b)
    if (ra, ca) != (rb, cb):
        raise MatrixError("Размерности матриц не совпадают для сложения")
    return [[a[i][j] + b[i][j] for j in range(ca)] for i in range(ra)]


def subtract(a, b):
    ra, ca = _shape(a)
    rb, cb = _shape(b)
    if (ra, ca) != (rb, cb):
        raise MatrixError("Размерности матриц не совпадают для вычитания")
    return [[a[i][j] - b[i][j] for j in range(ca)] for i in range(ra)]


def scalar_multiply(a, k):
    ra, ca = _shape(a)
    return [[a[i][j] * k for j in range(ca)] for i in range(ra)]


def multiply(a, b):
    ra, ca = _shape(a)
    rb, cb = _shape(b)
    if ca != rb:
        raise MatrixError("Число столбцов первой матрицы должно совпадать с числом строк второй")
    result = [[0.0 for _ in range(cb)] for _ in range(ra)]
    for i in range(ra):
        for j in range(cb):
            result[i][j] = sum(a[i][k] * b[k][j] for k in range(ca))
    return result


def transpose(a):
    ra, ca = _shape(a)
    return [[a[i][j] for i in range(ra)] for j in range(ca)]


def determinant(a):
    ra, ca = _shape(a)
    if ra != ca:
        raise MatrixError("Определитель определён только для квадратной матрицы")
    if ra == 0:
        raise MatrixError("Пустая матрица")
    if ra == 1:
        return a[0][0]
    if ra == 2:
        return a[0][0] * a[1][1] - a[0][1] * a[1][0]

    det = 0.0
    for j in range(ca):
        minor = [row[:j] + row[j + 1:] for row in a[1:]]
        cofactor = ((-1) ** j) * a[0][j] * determinant(minor)
        det += cofactor
    return det


def inverse(a):
    ra, ca = _shape(a)
    if ra != ca:
        raise MatrixError("Обратная матрица определена только для квадратной матрицы")
    det = determinant(a)
    if abs(det) < 1e-12:
        raise MatrixError("Матрица вырождена (определитель = 0), обратной не существует")

    n = ra
    if n == 1:
        return [[1.0 / a[0][0]]]

    cofactors = []
    for i in range(n):
        cof_row = []
        for j in range(n):
            minor = [row[:j] + row[j + 1:] for k, row in enumerate(a) if k != i]
            cof_row.append(((-1) ** (i + j)) * determinant(minor))
        cofactors.append(cof_row)

    adjugate = transpose(cofactors)
    return scalar_multiply(adjugate, 1.0 / det)

def _format_value(x):
    if abs(x) < 1e-12:
        x = 0.0
    return f"{x:.4g}"

def print_matrix(a):
    for row in a:
        print(" ".join(_format_value(x) for x in row))

def _demo():
    A = [[1, 2], [3, 4]]
    B = [[5, 6], [7, 8]]
    print("A =")
    print_matrix(A)
    print("B =")
    print_matrix(B)
    print("A + B =")
    print_matrix(add(A, B))
    print("A * B =")
    print_matrix(multiply(A, B))
    print("det(A) =", determinant(A))
    print("A^-1 =")
    print_matrix(inverse(A))


if __name__ == "__main__":
    _demo()
