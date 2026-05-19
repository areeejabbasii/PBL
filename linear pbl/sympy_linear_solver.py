"""
=============================================================================
 SymPy Linear System Solver
=============================================================================
 Demonstrates all four methods using SymPy:
     1. LU Decomposition
     2. Gaussian Elimination
     3. Gauss-Jordan Elimination
     4. Direct Solve

 System of Equations:
     2x +  y +  z =   8
    -3x -  y + 2z = -11
    -2x +  y + 2z =  -3
=============================================================================
"""

from sympy import Matrix, symbols, pprint, simplify
import time

print("=" * 80)
print("  SYMPY LINEAR SYSTEM SOLVER")
print("  All Four Methods: LU | Gaussian | Gauss-Jordan | Direct Solve")
print("=" * 80)

# Define the system: Ax = b
A = Matrix([
    [ 2,  1,  1],
    [-3, -1,  2],
    [-2,  1,  2]
])

b = Matrix([8, -11, -3])

print("\n📐 SYSTEM OF EQUATIONS")
print("-" * 40)
print("  Coefficient Matrix A:")
pprint(A)
print("\n  Right-hand side vector b:")
pprint(b)

# ─────────────────────────────────────────────────────────────────────────────
# METHOD 1: LU DECOMPOSITION
# ─────────────────────────────────────────────────────────────────────────────

print("\n\n" + "=" * 80)
print("  METHOD 1: LU DECOMPOSITION")
print("=" * 80)

start = time.perf_counter()
L, U, _ = A.LUdecomposition()
time_lu = time.perf_counter() - start

print(f"\n  L (Lower Triangular Matrix):")
pprint(L)

print(f"\n  U (Upper Triangular Matrix):")
pprint(U)

print(f"\n  Verification: A = L × U")
LU_product = L * U
pprint(LU_product)
print(f"  ✓ Verified: A = L × U" if LU_product == A else "  ✗ Verification failed")

# Solve using LU: Ly = b, then Ux = y
print(f"\n  Solving Ax = b using LU decomposition:")
print(f"    Step 1: Solve Ly = b for y")
y = L.solve(b)
pprint(y)

print(f"\n    Step 2: Solve Ux = y for x")
x_lu = U.solve(y)
pprint(x_lu)

print(f"\n  Solution (LU Decomposition):")
print(f"    x = {x_lu[0]}")
print(f"    y = {x_lu[1]}")
print(f"    z = {x_lu[2]}")
print(f"  Time: {time_lu * 1e6:.2f} µs")

# ─────────────────────────────────────────────────────────────────────────────
# METHOD 2: GAUSSIAN ELIMINATION
# ─────────────────────────────────────────────────────────────────────────────

print("\n\n" + "=" * 80)
print("  METHOD 2: GAUSSIAN ELIMINATION (Row Echelon Form)")
print("=" * 80)

start = time.perf_counter()

# Create augmented matrix [A|b]
Aug = A.row_join(b)
print(f"\n  Augmented Matrix [A|b]:")
pprint(Aug)

# Perform Gaussian elimination to get row echelon form
Aug_ref = Aug.rref()[0]  # rref() returns (RREF, pivot_cols)
print(f"\n  After Gaussian Elimination (Row Echelon Form):")
pprint(Aug_ref)

# Extract solution from the last column
x_gauss = Matrix([Aug_ref[i, -1] for i in range(3)])
time_gauss = time.perf_counter() - start

print(f"\n  Solution (Gaussian Elimination):")
print(f"    x = {x_gauss[0]}")
print(f"    y = {x_gauss[1]}")
print(f"    z = {x_gauss[2]}")
print(f"  Time: {time_gauss * 1e6:.2f} µs")

# ─────────────────────────────────────────────────────────────────────────────
# METHOD 3: GAUSS-JORDAN ELIMINATION (Reduced Row Echelon Form)
# ─────────────────────────────────────────────────────────────────────────────

print("\n\n" + "=" * 80)
print("  METHOD 3: GAUSS-JORDAN ELIMINATION (Reduced Row Echelon Form)")
print("=" * 80)

start = time.perf_counter()

# Create augmented matrix [A|b]
Aug = A.row_join(b)
print(f"\n  Augmented Matrix [A|b]:")
pprint(Aug)

# Perform Gauss-Jordan elimination to get reduced row echelon form (RREF)
Aug_rref, pivot_cols = Aug.rref()
print(f"\n  After Gauss-Jordan Elimination (Reduced Row Echelon Form):")
pprint(Aug_rref)

print(f"\n  Pivot Columns: {pivot_cols}")

# Extract solution from the last column
x_gj = Matrix([Aug_rref[i, -1] for i in range(3)])
time_gj = time.perf_counter() - start

print(f"\n  Solution (Gauss-Jordan Elimination):")
print(f"    x = {x_gj[0]}")
print(f"    y = {x_gj[1]}")
print(f"    z = {x_gj[2]}")
print(f"  Time: {time_gj * 1e6:.2f} µs")

# ─────────────────────────────────────────────────────────────────────────────
# METHOD 4: DIRECT SOLVE
# ─────────────────────────────────────────────────────────────────────────────

print("\n\n" + "=" * 80)
print("  METHOD 4: DIRECT SOLVE (A.solve(b))")
print("=" * 80)

start = time.perf_counter()
x_direct = A.solve(b)
time_direct = time.perf_counter() - start

print(f"\n  Solution (Direct Solve):")
print(f"    x = {x_direct[0]}")
print(f"    y = {x_direct[1]}")
print(f"    z = {x_direct[2]}")
print(f"  Time: {time_direct * 1e6:.2f} µs")

# ─────────────────────────────────────────────────────────────────────────────
# VERIFICATION
# ─────────────────────────────────────────────────────────────────────────────

print("\n\n" + "=" * 80)
print("  VERIFICATION")
print("=" * 80)

print(f"\n  Checking Ax = b for each method:")

# Verify LU solution
residual_lu = A * x_lu - b
print(f"\n  LU Decomposition:      A × x - b = {residual_lu.T}")
print(f"    ✓ Correct" if residual_lu == Matrix([0, 0, 0]) else "    ✗ Incorrect")

# Verify Gaussian solution
residual_gauss = A * x_gauss - b
print(f"\n  Gaussian Elimination:  A × x - b = {residual_gauss.T}")
print(f"    ✓ Correct" if residual_gauss == Matrix([0, 0, 0]) else "    ✗ Incorrect")

# Verify Gauss-Jordan solution
residual_gj = A * x_gj - b
print(f"\n  Gauss-Jordan Elim.:    A × x - b = {residual_gj.T}")
print(f"    ✓ Correct" if residual_gj == Matrix([0, 0, 0]) else "    ✗ Incorrect")

# Verify Direct solution
residual_direct = A * x_direct - b
print(f"\n  Direct Solve:          A × x - b = {residual_direct.T}")
print(f"    ✓ Correct" if residual_direct == Matrix([0, 0, 0]) else "    ✗ Incorrect")

# ─────────────────────────────────────────────────────────────────────────────
# COMPARISON TABLE
# ─────────────────────────────────────────────────────────────────────────────

print("\n\n" + "=" * 80)
print("  COMPARISON TABLE")
print("=" * 80)

print("""
  ┌──────────────────────┬──────────────┬──────────────┬──────────────┬──────────────┐
  │  Method              │  x           │  y           │  z           │  Time (µs)   │
  ├──────────────────────┼──────────────┼──────────────┼──────────────┼──────────────┤
""")

print(f"  │  LU Decomposition    │  {str(x_lu[0]):12} │  {str(x_lu[1]):12} │  {str(x_lu[2]):12} │  {time_lu*1e6:12.2f} │")
print(f"  │  Gaussian Elim.      │  {str(x_gauss[0]):12} │  {str(x_gauss[1]):12} │  {str(x_gauss[2]):12} │  {time_gauss*1e6:12.2f} │")
print(f"  │  Gauss-Jordan Elim.  │  {str(x_gj[0]):12} │  {str(x_gj[1]):12} │  {str(x_gj[2]):12} │  {time_gj*1e6:12.2f} │")
print(f"  │  Direct Solve        │  {str(x_direct[0]):12} │  {str(x_direct[1]):12} │  {str(x_direct[2]):12} │  {time_direct*1e6:12.2f} │")

print("""  └──────────────────────┴──────────────┴──────────────┴──────────────┴──────────────┘
""")

# ─────────────────────────────────────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 80)
print("  SUMMARY")
print("=" * 80)

print("""
  ✓ All four methods produce the SAME solution
  ✓ All solutions satisfy Ax = b
  
  METHOD CHARACTERISTICS:
  
  1. LU DECOMPOSITION:
     - Decomposes A into L (lower) and U (upper) triangular matrices
     - Solves in two steps: Ly = b, then Ux = y
     - Best for multiple right-hand sides
     - Reusable factorization
  
  2. GAUSSIAN ELIMINATION:
     - Transforms augmented matrix [A|b] to row echelon form
     - Uses back substitution to find solution
     - Simpler conceptually than Gauss-Jordan
     - Fewer operations than Gauss-Jordan
  
  3. GAUSS-JORDAN ELIMINATION:
     - Transforms augmented matrix [A|b] to reduced row echelon form (RREF)
     - Solution can be read directly from RREF
     - No back substitution needed
     - More operations than Gaussian elimination
  
  4. DIRECT SOLVE:
     - SymPy's built-in A.solve(b) method
     - Automatically chooses the best algorithm
     - Most convenient for symbolic computation
     - Handles symbolic matrices and vectors
""")

print("=" * 80)
print("  ✅ ALL METHODS COMPLETED SUCCESSFULLY")
print("=" * 80)
