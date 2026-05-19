"""
=============================================================================
 Computational Module: Solving Systems of Linear Equations
=============================================================================
 System of Equations:
     2x +  y +  z =   8
    -3x -  y + 2z = -11
    -2x +  y + 2z =  -3

 Methods Implemented:
     1. Gaussian Elimination (with back substitution)
     2. Gauss-Jordan Elimination (reduced row echelon form)
     3. LU Decomposition (Doolittle's method)

 This module solves the system, verifies consistency across all methods,
 visualizes results, and provides a comparative analysis of accuracy
 and efficiency.
=============================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import time
import copy
import sys
from scipy.linalg import lu

# Fix Windows console encoding for Unicode characters
sys.stdout.reconfigure(encoding='utf-8')

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: Mathematical Formulation
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 72)
print("  SOLVING A SYSTEM OF LINEAR EQUATIONS")
print("  Three Methods: Gaussian | Gauss-Jordan | LU Decomposition")
print("=" * 72)

print("\n📐 MATHEMATICAL FORMULATION")
print("-" * 40)
print("  The system of equations:")
print("     2x +  y +  z =   8    ... (i)")
print("    -3x -  y + 2z = -11    ... (ii)")
print("    -2x +  y + 2z =  -3    ... (iii)")
print()
print("  Matrix form  Ax = b:")
print("       ┌              ┐ ┌   ┐   ┌     ┐")
print("       │  2   1   1   │ │ x │   │   8  │")
print("   A = │ -3  -1   2   │ │ y │ = │ -11  │")
print("       │ -2   1   2   │ │ z │   │  -3  │")
print("       └              ┘ └   ┘   └     ┘")

# Define the coefficient matrix A and the constant vector b
A = np.array([
    [ 2,  1,  1],
    [-3, -1,  2],
    [-2,  1,  2]
], dtype=float)

b = np.array([8, -11, -3], dtype=float)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: Method Definitions and Descriptions
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 72)
print("  METHOD DESCRIPTIONS")
print("=" * 72)

descriptions = {
    "Gaussian Elimination": (
        "Gaussian Elimination transforms the augmented matrix [A|b] into an\n"
        "  upper triangular form using elementary row operations (row swapping,\n"
        "  row scaling, and row addition). Once in upper triangular form, the\n"
        "  solution is obtained via back substitution — solving from the last\n"
        "  variable upward.\n\n"
        "  PURPOSE: Systematically reduce a system to a simpler equivalent form\n"
        "  that can be solved efficiently by back substitution."
    ),
    "Gauss-Jordan Elimination": (
        "Gauss-Jordan Elimination extends Gaussian Elimination by continuing\n"
        "  row operations until the augmented matrix reaches Reduced Row Echelon\n"
        "  Form (RREF), where each pivot is 1 and all other entries in pivot\n"
        "  columns are 0. The solution can then be read directly from the last\n"
        "  column — no back substitution is needed.\n\n"
        "  PURPOSE: Fully reduce the system so the solution vector is directly\n"
        "  available from the transformed matrix."
    ),
    "LU Decomposition": (
        "LU Decomposition factors the coefficient matrix A into a product of\n"
        "  a Lower triangular matrix L and an Upper triangular matrix U, such\n"
        "  that A = LU. The system Ax = b becomes LUx = b, which is solved in\n"
        "  two steps:\n"
        "    (1) Forward substitution:  Ly = b  →  solve for y\n"
        "    (2) Back substitution:     Ux = y  →  solve for x\n\n"
        "  PURPOSE: Decompose A once and efficiently solve for multiple right-\n"
        "  hand sides b without repeating the elimination process."
    ),
}

for name, desc in descriptions.items():
    print(f"\n  ▸ {name}:")
    print(f"  {desc}")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3: Implementations
# ─────────────────────────────────────────────────────────────────────────────

def gaussian_elimination(A, b):
    """
    Solve Ax = b using Gaussian Elimination with partial pivoting
    and back substitution.

    Parameters
    ----------
    A : numpy.ndarray  – Coefficient matrix (n x n)
    b : numpy.ndarray  – Right-hand side vector (n,)

    Returns
    -------
    x : numpy.ndarray  – Solution vector (n,)
    """
    n = len(b)
    # Build augmented matrix [A|b]
    Aug = np.hstack([A.copy(), b.reshape(-1, 1)])

    # Forward elimination with partial pivoting
    for col in range(n):
        # Partial pivoting: swap with the row that has the largest
        # absolute value in the current column
        max_row = col + np.argmax(np.abs(Aug[col:, col]))
        Aug[[col, max_row]] = Aug[[max_row, col]]

        if np.abs(Aug[col, col]) < 1e-12:
            raise ValueError("Matrix is singular or nearly singular.")

        # Eliminate entries below the pivot
        for row in range(col + 1, n):
            factor = Aug[row, col] / Aug[col, col]
            Aug[row, col:] -= factor * Aug[col, col:]

    # Back substitution
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (Aug[i, -1] - np.dot(Aug[i, i + 1:n], x[i + 1:n])) / Aug[i, i]

    return x


def gauss_jordan_elimination(A, b):
    """
    Solve Ax = b using Gauss-Jordan Elimination (reduced row echelon form).

    Parameters
    ----------
    A : numpy.ndarray  – Coefficient matrix (n x n)
    b : numpy.ndarray  – Right-hand side vector (n,)

    Returns
    -------
    x : numpy.ndarray  – Solution vector (n,)
    """
    n = len(b)
    # Build augmented matrix [A|b]
    Aug = np.hstack([A.copy(), b.reshape(-1, 1)])

    for col in range(n):
        # Partial pivoting
        max_row = col + np.argmax(np.abs(Aug[col:, col]))
        Aug[[col, max_row]] = Aug[[max_row, col]]

        if np.abs(Aug[col, col]) < 1e-12:
            raise ValueError("Matrix is singular or nearly singular.")

        # Scale pivot row so the pivot becomes 1
        Aug[col] = Aug[col] / Aug[col, col]

        # Eliminate ALL other entries in this column (above and below)
        for row in range(n):
            if row != col:
                factor = Aug[row, col]
                Aug[row] -= factor * Aug[col]

    # Solution is the last column of the RREF matrix
    x = Aug[:, -1]
    return x


def lu_decomposition(A, b):
    """
    Solve Ax = b using LU Decomposition (Doolittle's method).

    Decomposes A = L * U where:
        L is lower triangular with 1s on the diagonal
        U is upper triangular

    Then solves:
        Ly = b  (forward substitution)
        Ux = y  (back substitution)

    Parameters
    ----------
    A : numpy.ndarray  – Coefficient matrix (n x n)
    b : numpy.ndarray  – Right-hand side vector (n,)

    Returns
    -------
    x : numpy.ndarray  – Solution vector (n,)
    L : numpy.ndarray  – Lower triangular matrix
    U : numpy.ndarray  – Upper triangular matrix
    """
    n = len(b)
    L = np.eye(n)       # Lower triangular (1s on diagonal)
    U = A.copy()         # Will become upper triangular

    for col in range(n):
        if np.abs(U[col, col]) < 1e-12:
            raise ValueError("Zero pivot encountered; pivoting required.")

        for row in range(col + 1, n):
            factor = U[row, col] / U[col, col]
            L[row, col] = factor
            U[row, col:] -= factor * U[col, col:]

    # Forward substitution: Ly = b
    y = np.zeros(n)
    for i in range(n):
        y[i] = b[i] - np.dot(L[i, :i], y[:i])

    # Back substitution: Ux = y
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - np.dot(U[i, i + 1:n], x[i + 1:n])) / U[i, i]

    return x, L, U


def lu_decomposition_scipy(A, b):
    """
    Solve Ax = b using scipy.linalg.lu (built-in library method).

    Uses SciPy's optimized LU decomposition with partial pivoting.
    Returns P, L, U such that PA = LU, where:
        P is a permutation matrix (row pivoting)
        L is lower triangular with 1s on the diagonal
        U is upper triangular

    Then solves:
        Ly = Pb  (forward substitution)
        Ux = y   (back substitution)

    Parameters
    ----------
    A : numpy.ndarray  – Coefficient matrix (n x n)
    b : numpy.ndarray  – Right-hand side vector (n,)

    Returns
    -------
    x : numpy.ndarray  – Solution vector (n,)
    P : numpy.ndarray  – Permutation matrix
    L : numpy.ndarray  – Lower triangular matrix
    U : numpy.ndarray  – Upper triangular matrix
    """
    # Perform LU decomposition with partial pivoting
    P, L, U = lu(A)

    # Apply permutation to b: b_perm = P @ b
    b_perm = P @ b

    # Forward substitution: Ly = b_perm
    n = len(b)
    y = np.zeros(n)
    for i in range(n):
        y[i] = b_perm[i] - np.dot(L[i, :i], y[:i])

    # Back substitution: Ux = y
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - np.dot(U[i, i + 1:n], x[i + 1:n])) / U[i, i]

    return x, P, L, U


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4: Compute Solutions
# ─────────────────────────────────────────────────────────────────────────────

print("\n\n" + "=" * 72)
print("  COMPUTED SOLUTIONS")
print("=" * 72)

# --- Gaussian Elimination ---
start = time.perf_counter()
sol_gauss = gaussian_elimination(A.copy(), b.copy())
time_gauss = time.perf_counter() - start

print(f"\n  ▸ Gaussian Elimination:")
print(f"      x = {sol_gauss[0]:.10f}")
print(f"      y = {sol_gauss[1]:.10f}")
print(f"      z = {sol_gauss[2]:.10f}")
print(f"      Time: {time_gauss * 1e6:.2f} µs")

# --- Gauss-Jordan Elimination ---
start = time.perf_counter()
sol_gj = gauss_jordan_elimination(A.copy(), b.copy())
time_gj = time.perf_counter() - start

print(f"\n  ▸ Gauss-Jordan Elimination:")
print(f"      x = {sol_gj[0]:.10f}")
print(f"      y = {sol_gj[1]:.10f}")
print(f"      z = {sol_gj[2]:.10f}")
print(f"      Time: {time_gj * 1e6:.2f} µs")

# --- LU Decomposition ---
start = time.perf_counter()
sol_lu, L_mat, U_mat = lu_decomposition(A.copy(), b.copy())
time_lu = time.perf_counter() - start

print(f"\n  ▸ LU Decomposition:")
print(f"      x = {sol_lu[0]:.10f}")
print(f"      y = {sol_lu[1]:.10f}")
print(f"      z = {sol_lu[2]:.10f}")
print(f"      Time: {time_lu * 1e6:.2f} µs")

# Show L and U matrices
print(f"\n      L (Lower Triangular):")
for row in L_mat:
    print(f"        [{', '.join(f'{v:8.4f}' for v in row)}]")
print(f"\n      U (Upper Triangular):")
for row in U_mat:
    print(f"        [{', '.join(f'{v:8.4f}' for v in row)}]")

# Verify A = L * U
print(f"\n      Verification  A = L × U:")
LU_product = L_mat @ U_mat
for row in LU_product:
    print(f"        [{', '.join(f'{v:8.4f}' for v in row)}]")


# --- LU Decomposition (SciPy Built-in) ---
start = time.perf_counter()
sol_scipy, P_mat, L_scipy, U_scipy = lu_decomposition_scipy(A.copy(), b.copy())
time_scipy = time.perf_counter() - start

print(f"\n  ▸ LU Decomposition (SciPy - scipy.linalg.lu):")
print(f"      x = {sol_scipy[0]:.10f}")
print(f"      y = {sol_scipy[1]:.10f}")
print(f"      z = {sol_scipy[2]:.10f}")
print(f"      Time: {time_scipy * 1e6:.2f} µs")

# Show P, L and U matrices
print(f"\n      P (Permutation Matrix):")
for row in P_mat:
    print(f"        [{', '.join(f'{v:8.4f}' for v in row)}]")
print(f"\n      L (Lower Triangular):")
for row in L_scipy:
    print(f"        [{', '.join(f'{v:8.4f}' for v in row)}]")
print(f"\n      U (Upper Triangular):")
for row in U_scipy:
    print(f"        [{', '.join(f'{v:8.4f}' for v in row)}]")

# Verify PA = L * U
print(f"\n      Verification  PA = L × U:")
PA_product = P_mat @ A
LU_product_scipy = L_scipy @ U_scipy
for row in LU_product_scipy:
    print(f"        [{', '.join(f'{v:8.4f}' for v in row)}]")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5: Verification — Consistency Check
# ─────────────────────────────────────────────────────────────────────────────

print("\n\n" + "=" * 72)
print("  VERIFICATION — CONSISTENCY CHECK")
print("=" * 72)

# Check residuals: ||Ax - b||
residual_gauss = np.linalg.norm(A @ sol_gauss - b)
residual_gj    = np.linalg.norm(A @ sol_gj    - b)
residual_lu    = np.linalg.norm(A @ sol_lu     - b)
residual_scipy = np.linalg.norm(A @ sol_scipy  - b)

print(f"\n  Residual ||Ax − b|| (should be ≈ 0):")
print(f"      Gaussian Elimination:      {residual_gauss:.2e}")
print(f"      Gauss-Jordan Elimination:  {residual_gj:.2e}")
print(f"      LU Decomposition:          {residual_lu:.2e}")
print(f"      LU Decomposition (SciPy):  {residual_scipy:.2e}")

# Cross-method comparison
diff_gauss_gj = np.linalg.norm(sol_gauss - sol_gj)
diff_gauss_lu = np.linalg.norm(sol_gauss - sol_lu)
diff_gj_lu    = np.linalg.norm(sol_gj    - sol_lu)
diff_lu_scipy = np.linalg.norm(sol_lu    - sol_scipy)

print(f"\n  Inter-method difference ||x₁ − x₂||:")
print(f"      Gaussian vs Gauss-Jordan:  {diff_gauss_gj:.2e}")
print(f"      Gaussian vs LU:            {diff_gauss_lu:.2e}")
print(f"      Gauss-Jordan vs LU:        {diff_gj_lu:.2e}")
print(f"      LU vs LU (SciPy):          {diff_lu_scipy:.2e}")

# Compare with NumPy's built-in solver
sol_numpy = np.linalg.solve(A, b)
print(f"\n  NumPy Reference Solution (np.linalg.solve):")
print(f"      x = {sol_numpy[0]:.10f}")
print(f"      y = {sol_numpy[1]:.10f}")
print(f"      z = {sol_numpy[2]:.10f}")

all_consistent = (diff_gauss_gj < 1e-10) and (diff_gauss_lu < 1e-10)
print(f"\n  ✅ All three methods produce CONSISTENT results: {all_consistent}")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6: Visualization — Bar Chart
# ─────────────────────────────────────────────────────────────────────────────

print("\n\n" + "=" * 72)
print("  VISUALIZATION")
print("=" * 72)

variables = ['x', 'y', 'z']
x_pos = np.arange(len(variables))
bar_width = 0.18

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

# --- Chart 1: Solution values comparison ---
ax1 = axes[0]
bars1 = ax1.bar(x_pos - 1.5*bar_width,  sol_gauss, bar_width,
                label='Gaussian Elimination',    color='#4C72B0', edgecolor='white', linewidth=0.5)
bars2 = ax1.bar(x_pos - 0.5*bar_width,  sol_gj,    bar_width,
                label='Gauss-Jordan Elimination', color='#55A868', edgecolor='white', linewidth=0.5)
bars3 = ax1.bar(x_pos + 0.5*bar_width,  sol_lu,    bar_width,
                label='LU Decomposition',         color='#C44E52', edgecolor='white', linewidth=0.5)
bars4 = ax1.bar(x_pos + 1.5*bar_width,  sol_scipy, bar_width,
                label='LU (SciPy)',               color='#DD8452', edgecolor='white', linewidth=0.5)

ax1.set_xlabel('Variable', fontsize=11, fontweight='bold')
ax1.set_ylabel('Value', fontsize=11, fontweight='bold')
ax1.set_title('Solution Comparison Across Methods', fontsize=13, fontweight='bold')
ax1.set_xticks(x_pos)
ax1.set_xticklabels(variables, fontsize=11)
ax1.legend(fontsize=8, loc='upper left')
ax1.grid(axis='y', alpha=0.3)
ax1.axhline(y=0, color='gray', linewidth=0.5)

# Add value labels on bars
for bars in [bars1, bars2, bars3, bars4]:
    for bar in bars:
        height = bar.get_height()
        ax1.annotate(f'{height:.2f}',
                     xy=(bar.get_x() + bar.get_width() / 2, height),
                     xytext=(0, 3), textcoords="offset points",
                     ha='center', va='bottom', fontsize=7, fontweight='bold')

# --- Chart 2: Execution time comparison ---
ax2 = axes[1]
methods = ['Gaussian\nElimination', 'Gauss-Jordan\nElimination', 'LU\nDecomposition', 'LU\n(SciPy)']
times = [time_gauss * 1e6, time_gj * 1e6, time_lu * 1e6, time_scipy * 1e6]
colors = ['#4C72B0', '#55A868', '#C44E52', '#DD8452']

bars_time = ax2.bar(methods, times, color=colors, edgecolor='white', linewidth=0.5, width=0.6)
ax2.set_ylabel('Time (µs)', fontsize=11, fontweight='bold')
ax2.set_title('Execution Time Comparison', fontsize=13, fontweight='bold')
ax2.grid(axis='y', alpha=0.3)

for bar, t in zip(bars_time, times):
    ax2.annotate(f'{t:.1f} µs',
                 xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                 xytext=(0, 3), textcoords="offset points",
                 ha='center', va='bottom', fontsize=8, fontweight='bold')

plt.tight_layout()
plt.savefig(r'c:\Users\HP\OneDrive\Desktop\linear pbl\solution_comparison.png',
            dpi=150, bbox_inches='tight')
plt.close()
print("  ✅ Bar chart saved as 'solution_comparison.png'")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7: Comparative Analysis
# ─────────────────────────────────────────────────────────────────────────────

print("\n\n" + "=" * 72)
print("  COMPARATIVE ANALYSIS")
print("=" * 72)

print("""
  ┌──────────────────────┬───────────────┬───────────────┬───────────────┐
  │  Criterion           │  Gaussian     │  Gauss-Jordan │  LU Decomp.  │
  ├──────────────────────┼───────────────┼───────────────┼───────────────┤
  │  Time Complexity     │  O(n³)        │  O(n³)        │  O(n³)       │
  │  (asymptotic)        │  ~ ⅔ n³       │  ~ n³         │  ~ ⅔ n³      │
  ├──────────────────────┼───────────────┼───────────────┼───────────────┤
  │  Operations Count    │  Fewer        │  Most         │  Fewer       │
  │  (constant factor)   │  (half elim.) │  (full elim.) │  (factorize) │
  ├──────────────────────┼───────────────┼───────────────┼───────────────┤
  │  Back Substitution   │  Required     │  Not needed   │  Fwd + Back  │
  ├──────────────────────┼───────────────┼───────────────┼───────────────┤
  │  Reusability for     │  Must redo    │  Must redo    │  Only redo   │
  │  new RHS vector b    │  everything   │  everything   │  Ly=b, Ux=y  │
  ├──────────────────────┼───────────────┼───────────────┼───────────────┤
  │  Numerical Stability │  Good (with   │  Good (with   │  Moderate    │
  │                      │  pivoting)    │  pivoting)    │  (no pivot)  │
  ├──────────────────────┼───────────────┼───────────────┼───────────────┤
  │  Memory Usage        │  O(n²)        │  O(n²)        │  O(n²)       │
  │                      │  (augmented)  │  (augmented)  │  (L + U)     │
  └──────────────────────┴───────────────┴───────────────┴───────────────┘
""")

print(f"  Measured Execution Times:")
print(f"      Gaussian Elimination:      {time_gauss * 1e6:>8.2f} µs")
print(f"      Gauss-Jordan Elimination:  {time_gj    * 1e6:>8.2f} µs")
print(f"      LU Decomposition:          {time_lu    * 1e6:>8.2f} µs")
print(f"      LU Decomposition (SciPy):  {time_scipy * 1e6:>8.2f} µs")

print(f"\n  Residual Errors (||Ax − b||):")
print(f"      Gaussian Elimination:      {residual_gauss:.2e}")
print(f"      Gauss-Jordan Elimination:  {residual_gj:.2e}")
print(f"      LU Decomposition:          {residual_lu:.2e}")
print(f"      LU Decomposition (SciPy):  {residual_scipy:.2e}")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 8: Final Evaluation — Best Method for Software Implementation
# ─────────────────────────────────────────────────────────────────────────────

print("\n\n" + "=" * 72)
print("  EVALUATION — BEST METHOD FOR SOFTWARE IMPLEMENTATION")
print("=" * 72)

print("""
  After comparative analysis, LU Decomposition is the most suitable
  method for software implementation. The justification is as follows:

  1. REUSABILITY:
     Once the matrix A is decomposed into L and U, solving for any new
     right-hand side vector b requires only O(n²) operations (forward
     and back substitution), compared to the full O(n³) elimination
     required by both Gaussian and Gauss-Jordan methods. This is critical
     in applications such as circuit simulation, finite element analysis,
     and iterative solvers where the same system structure is solved
     repeatedly with different inputs.

  2. EFFICIENCY:
     The decomposition step itself is O(⅔ n³), comparable to Gaussian
     elimination. However, subsequent solves are significantly cheaper,
     making LU decomposition the clear winner when multiple solves are
     needed.

  3. MODULARITY:
     LU Decomposition naturally separates the factorization phase from
     the solve phase, leading to cleaner, more modular code. Libraries
     like NumPy (scipy.linalg.lu), LAPACK, and MATLAB all use LU-based
     solvers as their default method for dense linear systems.

  4. ACCURACY:
     All three methods produced identical results with negligible
     residual error. With the addition of partial pivoting (PA = LU),
     LU Decomposition achieves the same numerical stability as Gaussian
     Elimination.

  CONCLUSION:
     For general-purpose software engineering applications, LU
     Decomposition offers the best balance of computational efficiency,
     code modularity, and reusability — making it the recommended choice
     for production systems.
""")

print("=" * 72)
print("  ✅  ALL TASKS COMPLETED SUCCESSFULLY")
print("=" * 72)
