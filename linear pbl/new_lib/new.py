"""
=============================================================================
 SymPy Linear System Solver Library
=============================================================================
 Comprehensive library for solving linear systems using SymPy
 
 Methods Implemented:
     1. LU Decomposition
     2. Gaussian Elimination
     3. Gauss-Jordan Elimination
     4. Direct Solve
=============================================================================
"""

from sympy import Matrix, symbols, pprint, simplify
import time


class LinearSystemSolver:
    """
    A comprehensive linear system solver using SymPy.
    Supports multiple solution methods for Ax = b systems.
    """
    
    def __init__(self, A, b):
        """
        Initialize the solver with coefficient matrix A and vector b.
        
        Parameters
        ----------
        A : sympy.Matrix or list of lists
            Coefficient matrix (n x n)
        b : sympy.Matrix or list
            Right-hand side vector (n,)
        """
        self.A = Matrix(A) if not isinstance(A, Matrix) else A
        self.b = Matrix(b) if not isinstance(b, Matrix) else b
        
        if self.b.shape[0] != self.A.shape[0]:
            raise ValueError("Dimension mismatch: A and b must have compatible dimensions")
        
        self.n = self.A.shape[0]
        self.solutions = {}
        self.times = {}
    
    def solve_lu_decomposition(self, verbose=False):
        """
        Solve Ax = b using LU Decomposition.
        
        Decomposes A = L × U where:
            L is lower triangular with 1s on diagonal
            U is upper triangular
        
        Then solves:
            Ly = b  (forward substitution)
            Ux = y  (back substitution)
        
        Parameters
        ----------
        verbose : bool
            If True, print intermediate steps
        
        Returns
        -------
        x : sympy.Matrix
            Solution vector
        L : sympy.Matrix
            Lower triangular matrix
        U : sympy.Matrix
            Upper triangular matrix
        """
        start = time.perf_counter()
        
        if verbose:
            print("\n" + "="*70)
            print("  LU DECOMPOSITION METHOD")
            print("="*70)
        
        # Perform LU decomposition
        L, U, _ = self.A.LUdecomposition()
        
        if verbose:
            print("\n  L (Lower Triangular Matrix):")
            pprint(L)
            print("\n  U (Upper Triangular Matrix):")
            pprint(U)
            print("\n  Verification: A = L × U")
            pprint(L * U)
        
        # Step 1: Solve Ly = b for y
        y = L.solve(self.b)
        
        if verbose:
            print("\n  Step 1: Solve Ly = b")
            print("  y =")
            pprint(y)
        
        # Step 2: Solve Ux = y for x
        x = U.solve(y)
        
        if verbose:
            print("\n  Step 2: Solve Ux = y")
            print("  x =")
            pprint(x)
        
        elapsed = time.perf_counter() - start
        self.solutions['lu'] = x
        self.times['lu'] = elapsed
        
        if verbose:
            print(f"\n  Time: {elapsed * 1e6:.2f} µs")
        
        return x, L, U
    
    def solve_gaussian_elimination(self, verbose=False):
        """
        Solve Ax = b using Gaussian Elimination.
        
        Transforms augmented matrix [A|b] to row echelon form (REF)
        using elementary row operations, then uses back substitution.
        
        Parameters
        ----------
        verbose : bool
            If True, print intermediate steps
        
        Returns
        -------
        x : sympy.Matrix
            Solution vector
        """
        start = time.perf_counter()
        
        if verbose:
            print("\n" + "="*70)
            print("  GAUSSIAN ELIMINATION METHOD")
            print("="*70)
        
        # Create augmented matrix [A|b]
        Aug = self.A.row_join(self.b)
        
        if verbose:
            print("\n  Augmented Matrix [A|b]:")
            pprint(Aug)
        
        # Perform row reduction to row echelon form (REF)
        # rref() returns (RREF, pivot_cols), we use rref()[0] for the matrix
        Aug_ref = Aug.rref()[0]
        
        if verbose:
            print("\n  After Gaussian Elimination (Row Echelon Form):")
            pprint(Aug_ref)
        
        # Extract solution from the last column
        x = Matrix([Aug_ref[i, -1] for i in range(self.n)])
        
        if verbose:
            print("\n  Solution x:")
            pprint(x)
        
        elapsed = time.perf_counter() - start
        self.solutions['gaussian'] = x
        self.times['gaussian'] = elapsed
        
        if verbose:
            print(f"\n  Time: {elapsed * 1e6:.2f} µs")
        
        return x
    
    def solve_gauss_jordan(self, verbose=False):
        """
        Solve Ax = b using Gauss-Jordan Elimination.
        
        Transforms augmented matrix [A|b] to reduced row echelon form (RREF).
        The solution can be read directly from the RREF without back substitution.
        
        Parameters
        ----------
        verbose : bool
            If True, print intermediate steps
        
        Returns
        -------
        x : sympy.Matrix
            Solution vector
        A_rref : sympy.Matrix
            Reduced row echelon form of augmented matrix
        pivot_cols : tuple
            Indices of pivot columns
        """
        start = time.perf_counter()
        
        if verbose:
            print("\n" + "="*70)
            print("  GAUSS-JORDAN ELIMINATION METHOD")
            print("="*70)
        
        # Create augmented matrix [A|b]
        Aug = self.A.row_join(self.b)
        
        if verbose:
            print("\n  Augmented Matrix [A|b]:")
            pprint(Aug)
        
        # Perform Gauss-Jordan elimination to get RREF
        Aug_rref, pivot_cols = Aug.rref()
        
        if verbose:
            print("\n  After Gauss-Jordan Elimination (Reduced Row Echelon Form):")
            pprint(Aug_rref)
            print(f"\n  Pivot Columns: {pivot_cols}")
        
        # Extract solution from the last column
        x = Matrix([Aug_rref[i, -1] for i in range(self.n)])
        
        if verbose:
            print("\n  Solution x:")
            pprint(x)
        
        elapsed = time.perf_counter() - start
        self.solutions['gauss_jordan'] = x
        self.times['gauss_jordan'] = elapsed
        
        if verbose:
            print(f"\n  Time: {elapsed * 1e6:.2f} µs")
        
        return x, Aug_rref, pivot_cols
    
    def solve_direct(self, verbose=False):
        """
        Solve Ax = b using SymPy's direct solve method.
        
        Uses A.solve(b) which automatically chooses the best algorithm.
        
        Parameters
        ----------
        verbose : bool
            If True, print intermediate steps
        
        Returns
        -------
        x : sympy.Matrix
            Solution vector
        """
        start = time.perf_counter()
        
        if verbose:
            print("\n" + "="*70)
            print("  DIRECT SOLVE METHOD (A.solve(b))")
            print("="*70)
        
        x = self.A.solve(self.b)
        
        if verbose:
            print("\n  Solution x:")
            pprint(x)
        
        elapsed = time.perf_counter() - start
        self.solutions['direct'] = x
        self.times['direct'] = elapsed
        
        if verbose:
            print(f"\n  Time: {elapsed * 1e6:.2f} µs")
        
        return x
    
    def solve_all(self, verbose=False):
        """
        Solve using all four methods and compare results.
        
        Parameters
        ----------
        verbose : bool
            If True, print detailed information for each method
        
        Returns
        -------
        results : dict
            Dictionary containing solutions from all methods
        """
        results = {}
        
        # LU Decomposition
        x_lu, L, U = self.solve_lu_decomposition(verbose=verbose)
        results['lu'] = {'solution': x_lu, 'L': L, 'U': U}
        
        # Gaussian Elimination
        x_gauss = self.solve_gaussian_elimination(verbose=verbose)
        results['gaussian'] = {'solution': x_gauss}
        
        # Gauss-Jordan Elimination
        x_gj, Aug_rref, pivot_cols = self.solve_gauss_jordan(verbose=verbose)
        results['gauss_jordan'] = {'solution': x_gj, 'RREF': Aug_rref, 'pivot_cols': pivot_cols}
        
        # Direct Solve
        x_direct = self.solve_direct(verbose=verbose)
        results['direct'] = {'solution': x_direct}
        
        return results
    
    def verify_solutions(self, verbose=False):
        """
        Verify that all computed solutions satisfy Ax = b.
        
        Parameters
        ----------
        verbose : bool
            If True, print verification details
        
        Returns
        -------
        all_correct : bool
            True if all solutions are correct
        """
        if verbose:
            print("\n" + "="*70)
            print("  VERIFICATION")
            print("="*70)
        
        all_correct = True
        
        for method, x in self.solutions.items():
            residual = self.A * x - self.b
            is_correct = residual == Matrix([0] * self.n)
            
            if verbose:
                print(f"\n  {method.upper()}:")
                print(f"    A × x - b = {residual.T}")
                print(f"    {'✓ Correct' if is_correct else '✗ Incorrect'}")
            
            all_correct = all_correct and is_correct
        
        return all_correct
    
    def compare_solutions(self, verbose=False):
        """
        Compare solutions from all methods.
        
        Parameters
        ----------
        verbose : bool
            If True, print comparison details
        
        Returns
        -------
        comparison : dict
            Dictionary with comparison results
        """
        if verbose:
            print("\n" + "="*70)
            print("  SOLUTION COMPARISON")
            print("="*70)
        
        comparison = {}
        
        if verbose:
            print("\n  Solutions from each method:")
            for method, x in self.solutions.items():
                print(f"\n  {method.upper()}:")
                pprint(x)
        
        # Check if all solutions are equal
        if len(self.solutions) > 1:
            first_solution = list(self.solutions.values())[0]
            all_equal = all(x == first_solution for x in self.solutions.values())
            comparison['all_equal'] = all_equal
            
            if verbose:
                print(f"\n  All solutions equal: {'✓ Yes' if all_equal else '✗ No'}")
        
        # Execution times
        if verbose:
            print("\n  Execution Times:")
            for method, t in self.times.items():
                print(f"    {method.upper()}: {t * 1e6:.2f} µs")
        
        comparison['times'] = self.times
        return comparison
    
    def print_summary(self):
        """Print a comprehensive summary of all solutions and comparisons."""
        print("\n" + "="*70)
        print("  SUMMARY")
        print("="*70)
        
        print("\n  System: Ax = b")
        print("\n  A =")
        pprint(self.A)
        print("\n  b =")
        pprint(self.b)
        
        print("\n  Solutions:")
        for method, x in self.solutions.items():
            print(f"\n  {method.upper()}:")
            pprint(x)
        
        print("\n  Execution Times:")
        for method, t in self.times.items():
            print(f"    {method.upper()}: {t * 1e6:.2f} µs")
        
        print("\n" + "="*70)


# ─────────────────────────────────────────────────────────────────────────────
# EXAMPLE USAGE
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("="*70)
    print("  SYMPY LINEAR SYSTEM SOLVER - EXAMPLE")
    print("="*70)
    
    # Define the system: Ax = b
    # 2x +  y +  z =   8
    # -3x -  y + 2z = -11
    # -2x +  y + 2z =  -3
    
    A = Matrix([
        [ 2,  1,  1],
        [-3, -1,  2],
        [-2,  1,  2]
    ])
    
    b = Matrix([8, -11, -3])
    
    # Create solver instance
    solver = LinearSystemSolver(A, b)
    
    # Solve using all methods with verbose output
    results = solver.solve_all(verbose=True)
    
    # Verify solutions
    solver.verify_solutions(verbose=True)
    
    # Compare solutions
    solver.compare_solutions(verbose=True)
    
    # Print summary
    solver.print_summary()
    
    print("\n" + "="*70)
    print("  ✅ ALL METHODS COMPLETED SUCCESSFULLY")
    print("="*70)
