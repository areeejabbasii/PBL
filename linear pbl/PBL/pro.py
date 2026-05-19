import numpy as np
import matplotlib.pyplot as plt

# Given matrices
A = np.array([[2, 1, 1],
              [-3, -1, 2],
              [-2, 1, 2]], dtype=float)

B = np.array([8, -11, -3], dtype=float)

# -----------------------------
# 1. Gaussian Elimination
# -----------------------------
def gaussian_elimination(A, B):
    A = A.copy()
    B = B.copy()
    n = len(B)

    # Forward elimination
    for i in range(n):
        for j in range(i+1, n):
            ratio = A[j][i] / A[i][i]
            A[j] = A[j] - ratio * A[i]
            B[j] = B[j] - ratio * B[i]

    # Back substitution
    X = np.zeros(n)
    for i in range(n-1, -1, -1):
        X[i] = (B[i] - np.dot(A[i][i+1:], X[i+1:])) / A[i][i]

    return X

# -----------------------------
# 2. Gauss-Jordan Elimination
# -----------------------------
def gauss_jordan(A, B):
    A = A.copy()
    B = B.copy()
    n = len(B)

    for i in range(n):
        # Make pivot = 1
        pivot = A[i][i]
        A[i] = A[i] / pivot
        B[i] = B[i] / pivot

        # Make other rows 0
        for j in range(n):
            if i != j:
                ratio = A[j][i]
                A[j] = A[j] - ratio * A[i]
                B[j] = B[j] - ratio * B[i]

    return B

# -----------------------------
# 3. LU Decomposition
# -----------------------------
def lu_decomposition(A, B):
    n = len(A)
    L = np.zeros((n, n))
    U = np.zeros((n, n))

    for i in range(n):
        L[i][i] = 1

        for j in range(i, n):
            U[i][j] = A[i][j] - sum(L[i][k] * U[k][j] for k in range(i))

        for j in range(i+1, n):
            L[j][i] = (A[j][i] - sum(L[j][k] * U[k][i] for k in range(i))) / U[i][i]

    # Solve LY = B
    Y = np.zeros(n)
    for i in range(n):
        Y[i] = B[i] - sum(L[i][j] * Y[j] for j in range(i))

    # Solve UX = Y
    X = np.zeros(n)
    for i in range(n-1, -1, -1):
        X[i] = (Y[i] - sum(U[i][j] * X[j] for j in range(i+1, n))) / U[i][i]

    return X

# -----------------------------
# Solve using all methods
# -----------------------------
x1 = gaussian_elimination(A, B)
x2 = gauss_jordan(A, B)
x3 = lu_decomposition(A, B)

print("Gaussian:", x1)
print("Gauss-Jordan:", x2)
print("LU Decomposition:", x3)

# -----------------------------
# Visualization
# -----------------------------
labels = ['x', 'y', 'z']
plt.bar(labels, x1)
plt.title("Solution Values (x, y, z)")
plt.show()