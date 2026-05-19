import numpy as np
import time
import streamlit as st
import matplotlib.pyplot as plt

st.title("Linear System Solver (3 Methods)")

# Input system
st.write("### Given System:")
st.latex("2x + y + z = 8")
st.latex("-3x - y + 2z = -11")
st.latex("-2x + y + 2z = -3")

A = np.array([[2, 1, 1],
              [-3, -1, 2],
              [-2, 1, 2]], dtype=float)

B = np.array([8, -11, -3], dtype=float)

# -----------------------------
# Methods
# -----------------------------
def gaussian_elimination(A, B):
    A = A.copy()
    B = B.copy()
    n = len(B)

    for i in range(n):
        for j in range(i+1, n):
            ratio = A[j][i] / A[i][i]
            A[j] -= ratio * A[i]
            B[j] -= ratio * B[i]

    X = np.zeros(n)
    for i in range(n-1, -1, -1):
        X[i] = (B[i] - np.dot(A[i][i+1:], X[i+1:])) / A[i][i]
    return X


def gauss_jordan(A, B):
    A = A.copy()
    B = B.copy()
    n = len(B)

    for i in range(n):
        pivot = A[i][i]
        A[i] /= pivot
        B[i] /= pivot

        for j in range(n):
            if i != j:
                ratio = A[j][i]
                A[j] -= ratio * A[i]
                B[j] -= ratio * B[i]

    return B


def lu_decomposition(A, B):
    n = len(A)
    L = np.zeros((n, n))
    U = np.zeros((n, n))

    for i in range(n):
        L[i][i] = 1

        for j in range(i, n):
            U[i][j] = A[i][j] - sum(L[i][k]*U[k][j] for k in range(i))

        for j in range(i+1, n):
            L[j][i] = (A[j][i] - sum(L[j][k]*U[k][i] for k in range(i))) / U[i][i]

    # Solve LY = B
    Y = np.zeros(n)
    for i in range(n):
        Y[i] = B[i] - sum(L[i][j]*Y[j] for j in range(i))

    # Solve UX = Y
    X = np.zeros(n)
    for i in range(n-1, -1, -1):
        X[i] = (Y[i] - sum(U[i][j]*X[j] for j in range(i+1, n))) / U[i][i]

    return X

# -----------------------------
# Run Button
# -----------------------------
if st.button("Solve System"):

    # Gaussian
    start = time.time()
    x1 = gaussian_elimination(A, B)
    t1 = time.time() - start

    # Gauss-Jordan
    start = time.time()
    x2 = gauss_jordan(A, B)
    t2 = time.time() - start

    # LU
    start = time.time()
    x3 = lu_decomposition(A, B)
    t3 = time.time() - start

    # Results
    st.write("### Solutions:")
    st.write("Gaussian:", x1)
    st.write("Gauss-Jordan:", x2)
    st.write("LU Decomposition:", x3)

    # Execution time
    st.write("### Execution Time (seconds):")
    st.write(f"Gaussian: {t1:.6f}")
    st.write(f"Gauss-Jordan: {t2:.6f}")
    st.write(f"LU: {t3:.6f}")

    # Bar chart (solution values)
    labels = ['x', 'y', 'z']
    fig, ax = plt.subplots()
    ax.bar(labels, x1)
    ax.set_title("Solution Values")
    st.pyplot(fig)

    # Time comparison chart
    fig2, ax2 = plt.subplots()
    methods = ['Gaussian', 'Gauss-Jordan', 'LU']
    times = [t1, t2, t3]
    ax2.bar(methods, times)
    ax2.set_title("Execution Time Comparison")
    st.pyplot(fig2)