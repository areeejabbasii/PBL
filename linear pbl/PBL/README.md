# README — Line-by-Line Explanation of `pro.py`

## Overview

This Python program solves the following system of 3 linear equations using **three different methods**, then visualizes the result:

```
 2x +  y +  z =   8
-3x -  y + 2z = -11
-2x +  y + 2z =  -3
```

---

## Line-by-Line Explanation

### Lines 1–2: Importing Libraries

```python
import numpy as np
import matplotlib.pyplot as plt
```

| Line | Explanation |
|------|-------------|
| `import numpy as np` | Imports the **NumPy** library and gives it the short alias `np`. NumPy provides support for arrays, matrices, and mathematical operations like dot products. |
| `import matplotlib.pyplot as plt` | Imports the **pyplot** module from **Matplotlib** and gives it the alias `plt`. This is used to create charts and graphs (we use it for the bar chart at the end). |

---

### Lines 4–9: Defining the System of Equations

```python
A = np.array([[2, 1, 1],
              [-3, -1, 2],
              [-2, 1, 2]], dtype=float)

B = np.array([8, -11, -3], dtype=float)
```

| Line | Explanation |
|------|-------------|
| `A = np.array([[2, 1, 1], ...], dtype=float)` | Creates the **coefficient matrix A** as a 3x3 NumPy array. Each row corresponds to one equation's coefficients. `dtype=float` ensures all values are stored as decimal numbers (not integers), which is required for division operations later. |
| Row `[2, 1, 1]` | Coefficients of the 1st equation: **2x + 1y + 1z = 8** |
| Row `[-3, -1, 2]` | Coefficients of the 2nd equation: **-3x - 1y + 2z = -11** |
| Row `[-2, 1, 2]` | Coefficients of the 3rd equation: **-2x + 1y + 2z = -3** |
| `B = np.array([8, -11, -3], dtype=float)` | Creates the **constants vector B** (the right-hand side of each equation). These are the values after the `=` sign. |

**Mathematical representation: Ax = B**

```
[  2   1   1 ] [ x ]   [   8 ]
[ -3  -1   2 ] [ y ] = [ -11 ]
[ -2   1   2 ] [ z ]   [  -3 ]
```

---

### Lines 13–31: Method 1 — Gaussian Elimination

```python
def gaussian_elimination(A, B):
```

| Line | Explanation |
|------|-------------|
| `def gaussian_elimination(A, B):` | Defines a function that takes the coefficient matrix `A` and constants vector `B` as inputs and returns the solution vector. |

```python
    A = A.copy()
    B = B.copy()
    n = len(B)
```

| Line | Explanation |
|------|-------------|
| `A = A.copy()` | Creates a **copy** of matrix A so the original matrix is not modified (Python passes arrays by reference, so without `.copy()` the original would be altered). |
| `B = B.copy()` | Same — creates a copy of vector B to protect the original. |
| `n = len(B)` | Gets the number of equations/variables. Here `n = 3` (3 equations, 3 unknowns). |

#### Forward Elimination (Lines 20–24)

```python
    for i in range(n):
        for j in range(i+1, n):
            ratio = A[j][i] / A[i][i]
            A[j] = A[j] - ratio * A[i]
            B[j] = B[j] - ratio * B[i]
```

| Line | Explanation |
|------|-------------|
| `for i in range(n):` | Outer loop — iterates through each **pivot column** (column 0, 1, 2). The pivot is the diagonal element `A[i][i]`. |
| `for j in range(i+1, n):` | Inner loop — iterates through all rows **below** the current pivot row. These are the rows we want to eliminate (make zeros in column `i`). |
| `ratio = A[j][i] / A[i][i]` | Calculates the **elimination factor**: how many times the pivot row must be subtracted from row `j` to make `A[j][i]` become zero. For example, if `A[j][i] = -3` and `A[i][i] = 2`, ratio = -3/2 = -1.5. |
| `A[j] = A[j] - ratio * A[i]` | Subtracts `ratio * (pivot row)` from row `j`. This makes the entry in column `i` of row `j` become **zero**, creating the upper triangular form. |
| `B[j] = B[j] - ratio * B[i]` | Applies the **same operation** to the constants vector B (since what we do to the left side must also be done to the right side). |

**After forward elimination, the matrix looks like:**
```
[ a  b  c ]     [ d ]
[ 0  e  f ]  =  [ g ]    (Upper Triangular Form)
[ 0  0  h ]     [ k ]
```

#### Back Substitution (Lines 27–30)

```python
    X = np.zeros(n)
    for i in range(n-1, -1, -1):
        X[i] = (B[i] - np.dot(A[i][i+1:], X[i+1:])) / A[i][i]
```

| Line | Explanation |
|------|-------------|
| `X = np.zeros(n)` | Creates a solution vector `[0, 0, 0]` to store the results. |
| `for i in range(n-1, -1, -1):` | Loops **backwards** from the last row to the first (i = 2, 1, 0). We solve from the bottom up because the last equation has only one unknown. |
| `np.dot(A[i][i+1:], X[i+1:])` | Calculates the **dot product** of already-known variable values with their coefficients. For the last row (i=2), this is empty (no unknowns to the right). For i=1, it uses the already-computed `X[2]`. |
| `X[i] = (B[i] - ...) / A[i][i]` | Solves for `X[i]` by isolating it: subtract the known terms from B[i], then divide by the coefficient of `X[i]`. |

```python
    return X
```

| Line | Explanation |
|------|-------------|
| `return X` | Returns the solution vector `[x, y, z]`. |

---

### Lines 36–54: Method 2 — Gauss-Jordan Elimination

```python
def gauss_jordan(A, B):
    A = A.copy()
    B = B.copy()
    n = len(B)
```

| Line | Explanation |
|------|-------------|
| `def gauss_jordan(A, B):` | Defines the Gauss-Jordan function. This method extends Gaussian Elimination to produce **Reduced Row Echelon Form (RREF)** — meaning we eliminate entries both **above and below** each pivot, not just below. |
| `A = A.copy()` / `B = B.copy()` | Makes copies to protect original data. |
| `n = len(B)` | Number of variables = 3. |

```python
    for i in range(n):
        pivot = A[i][i]
        A[i] = A[i] / pivot
        B[i] = B[i] / pivot
```

| Line | Explanation |
|------|-------------|
| `for i in range(n):` | Loops through each row/column (pivot position). |
| `pivot = A[i][i]` | Gets the **diagonal element** (the pivot value). |
| `A[i] = A[i] / pivot` | Divides the **entire row** by the pivot so the pivot becomes **1**. This is called **scaling**. |
| `B[i] = B[i] / pivot` | Applies the same division to B (keeping the equation balanced). |

```python
        for j in range(n):
            if i != j:
                ratio = A[j][i]
                A[j] = A[j] - ratio * A[i]
                B[j] = B[j] - ratio * B[i]
```

| Line | Explanation |
|------|-------------|
| `for j in range(n):` | Loops through **ALL** rows (not just below — this is the key difference from Gaussian Elimination). |
| `if i != j:` | Skips the pivot row itself (we don't eliminate the pivot from its own row). |
| `ratio = A[j][i]` | The value in column `i` of row `j` — this is what we want to make zero. |
| `A[j] = A[j] - ratio * A[i]` | Eliminates the entry by subtracting the appropriate multiple of the pivot row. |
| `B[j] = B[j] - ratio * B[i]` | Same operation on B. |

```python
    return B
```

| Line | Explanation |
|------|-------------|
| `return B` | After Gauss-Jordan, the matrix A becomes the **identity matrix** `[[1,0,0],[0,1,0],[0,0,1]]`, so B directly contains the solution `[x, y, z]`. No back substitution needed! |

---

### Lines 59–82: Method 3 — LU Decomposition

```python
def lu_decomposition(A, B):
    n = len(A)
    L = np.zeros((n, n))
    U = np.zeros((n, n))
```

| Line | Explanation |
|------|-------------|
| `def lu_decomposition(A, B):` | Defines the LU Decomposition function using **Doolittle's method**. It decomposes A into L x U where L is **lower triangular** and U is **upper triangular**. |
| `n = len(A)` | Number of variables = 3. |
| `L = np.zeros((n, n))` | Creates a 3x3 matrix of zeros for **L** (lower triangular). |
| `U = np.zeros((n, n))` | Creates a 3x3 matrix of zeros for **U** (upper triangular). |

#### Building L and U (Lines 65–72)

```python
    for i in range(n):
        L[i][i] = 1
```

| Line | Explanation |
|------|-------------|
| `for i in range(n):` | Loops through each row. |
| `L[i][i] = 1` | Sets the **diagonal** of L to 1. In Doolittle's method, L always has 1s on its diagonal. |

```python
        for j in range(i, n):
            U[i][j] = A[i][j] - sum(L[i][k] * U[k][j] for k in range(i))
```

| Line | Explanation |
|------|-------------|
| `for j in range(i, n):` | Computes the **upper triangular** entries of U (from column `i` to the last column). |
| `U[i][j] = A[i][j] - sum(...)` | Formula: `U[i][j] = A[i][j] - SUM(L[i][k] * U[k][j])` for k = 0 to i-1. This subtracts the contributions of previously computed L and U values. |

```python
        for j in range(i+1, n):
            L[j][i] = (A[j][i] - sum(L[j][k] * U[k][i] for k in range(i))) / U[i][i]
```

| Line | Explanation |
|------|-------------|
| `for j in range(i+1, n):` | Computes the **lower triangular** entries of L (rows below the diagonal). |
| `L[j][i] = (A[j][i] - sum(...)) / U[i][i]` | Formula: `L[j][i] = (A[j][i] - SUM(L[j][k] * U[k][i])) / U[i][i]`. This calculates the multipliers needed to reconstruct A. |

#### Forward Substitution: Solve Ly = B (Lines 75–77)

```python
    Y = np.zeros(n)
    for i in range(n):
        Y[i] = B[i] - sum(L[i][j] * Y[j] for j in range(i))
```

| Line | Explanation |
|------|-------------|
| `Y = np.zeros(n)` | Creates an intermediate solution vector `Y = [0, 0, 0]`. |
| `for i in range(n):` | Loops **forward** (top to bottom): i = 0, 1, 2. |
| `Y[i] = B[i] - sum(L[i][j] * Y[j] ...)` | Solves `Ly = B` by forward substitution. Since L is lower triangular, each `Y[i]` depends only on previously computed values `Y[0]...Y[i-1]`. |

#### Back Substitution: Solve Ux = Y (Lines 80–82)

```python
    X = np.zeros(n)
    for i in range(n-1, -1, -1):
        X[i] = (Y[i] - sum(U[i][j] * X[j] for j in range(i+1, n))) / U[i][i]
```

| Line | Explanation |
|------|-------------|
| `X = np.zeros(n)` | Creates the final solution vector. |
| `for i in range(n-1, -1, -1):` | Loops **backward** (bottom to top): i = 2, 1, 0. |
| `X[i] = (Y[i] - sum(...)) / U[i][i]` | Solves `Ux = Y` by back substitution. Since U is upper triangular, each `X[i]` depends only on already-computed values `X[i+1]...X[n-1]`. |

```python
    return X
```

| Line | Explanation |
|------|-------------|
| `return X` | Returns the final solution `[x, y, z]`. |

---

### Lines 87–92: Solving and Printing Results

```python
x1 = gaussian_elimination(A, B)
x2 = gauss_jordan(A, B)
x3 = lu_decomposition(A, B)

print("Gaussian:", x1)
print("Gauss-Jordan:", x2)
print("LU Decomposition:", x3)
```

| Line | Explanation |
|------|-------------|
| `x1 = gaussian_elimination(A, B)` | Calls Method 1 and stores the solution in `x1`. |
| `x2 = gauss_jordan(A, B)` | Calls Method 2 and stores the solution in `x2`. |
| `x3 = lu_decomposition(A, B)` | Calls Method 3 and stores the solution in `x3`. |
| `print("Gaussian:", x1)` | Prints the solution from Gaussian Elimination. |
| `print("Gauss-Jordan:", x2)` | Prints the solution from Gauss-Jordan. |
| `print("LU Decomposition:", x3)` | Prints the solution from LU Decomposition. |

**Expected output:** All three print `[2.72727273, 2.63636364, -0.09090909]` (i.e., x=30/11, y=29/11, z=-1/11).

---

### Lines 97–102: Visualization with Bar Chart

```python
labels = ['x', 'y', 'z']
plt.bar(labels, x1)
plt.title("Solution Values (x, y, z)")
plt.show()
```

| Line | Explanation |
|------|-------------|
| `labels = ['x', 'y', 'z']` | Creates a list of variable names for the x-axis of the bar chart. |
| `plt.bar(labels, x1)` | Creates a **bar chart** where each bar represents a variable (x, y, z) and its height is the solution value from Gaussian Elimination. |
| `plt.title("Solution Values (x, y, z)")` | Sets the **title** of the chart. |
| `plt.show()` | Displays the chart window on screen. The program pauses here until the user closes the chart window. |

---

## Summary of the Three Methods

| Method | How It Works | Back Substitution? |
|--------|-------------|-------------------|
| **Gaussian Elimination** | Converts to upper triangular form (zeros below diagonal) | Yes — solves bottom-up |
| **Gauss-Jordan** | Converts to identity matrix (zeros above AND below diagonal) | No — solution is read directly |
| **LU Decomposition** | Splits A into L x U, then solves Ly=B and Ux=Y separately | Forward + Back substitution |

## Final Solution

```
x = 30/11 = 2.7273
y = 29/11 = 2.6364
z = -1/11 = -0.0909
```
