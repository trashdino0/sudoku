"""Solve Sudoku puzzles with a mixed-integer linear program.

The board is encoded as 729 binary variables ``x[r, c, v]``: one per row,
column, and value. 324 equality constraints enforce one value per cell and one
of each value per row, column, and 3x3 box. The starting clues are appended as
extra equality rows, and SciPy's HiGHS-backed ``milp`` solver finds a feasible
assignment.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

SAMPLE_PUZZLE = (
    "530070000600195000098000060800060003400803001700020006060000280000419005000080079"
)


def get_sudoku_matrix():
    """Constructs the 324 x 729 master constraint matrix (A)."""
    A = np.zeros((324, 729), dtype=float)
    matrix_row = 0

    # Constraint 1: One number per cell (81 rows)
    for r in range(9):
        for c in range(9):
            for v in range(9):
                A[matrix_row, r * 81 + c * 9 + v] = 1
            matrix_row += 1

    # Constraint 2: One of each number per row (81 rows)
    for r in range(9):
        for v in range(9):
            for c in range(9):
                A[matrix_row, r * 81 + c * 9 + v] = 1
            matrix_row += 1

    # Constraint 3: One of each number per col (81 rows)
    for c in range(9):
        for v in range(9):
            for r in range(9):
                A[matrix_row, r * 81 + c * 9 + v] = 1
            matrix_row += 1

    # Constraint 4: One of each number per 3x3 box (81 rows)
    for br in range(3):
        for bc in range(3):
            for v in range(9):
                for r in range(br * 3, (br + 1) * 3):
                    for c in range(bc * 3, (bc + 1) * 3):
                        A[matrix_row, r * 81 + c * 9 + v] = 1
                matrix_row += 1

    return A


def parse_board(text):
    """Parse an 81-cell puzzle; ``0`` and ``.`` are blanks."""
    cells = [ch for ch in text if ch.isdigit() or ch == "."]
    if len(cells) != 81:
        raise ValueError(f"expected 81 cells, found {len(cells)}")
    return [
        [0 if ch == "." else int(ch) for ch in cells[i * 9 : (i + 1) * 9]]
        for i in range(9)
    ]


def solve_sudoku_ilp(board):
    """Return the solved 9x9 board, or ``None`` if the puzzle is infeasible."""
    # 1. Get the base rules matrix
    A = get_sudoku_matrix()
    b = np.ones(324)

    # 2. Inject the starting clues as extra matrix rows
    clue_A = []
    clue_b = []
    for r in range(9):
        for c in range(9):
            val = board[r][c]
            if val != 0:
                row = np.zeros(729)
                row[r * 81 + c * 9 + (val - 1)] = 1
                clue_A.append(row)
                clue_b.append(1)

    if clue_A:
        A = np.vstack((A, np.array(clue_A)))
        b = np.append(b, np.ones(len(clue_b)))

    # 3. Define the constraints for the Mixed-Integer Linear Programming solver
    # We want A*x == b exactly
    constraints = LinearConstraint(A, lb=b, ub=b)

    # Every variable must be bounded between 0 and 1
    bounds = Bounds(0, 1)

    # CRITICAL STEP: Tell the solver that all 729 variables MUST be integers (1)
    integrality = np.ones(729)

    # Objective function is zero because we just need any valid/feasible solution
    c = np.zeros(729)

    # 4. Run the matrix optimization solver
    res = milp(c=c, constraints=constraints, bounds=bounds, integrality=integrality)

    if not res.success:
        return None

    # 5. Extract and map the optimized vector back to the 2D board
    x = np.round(res.x)
    solved_board = [[0 for _ in range(9)] for _ in range(9)]
    for r in range(9):
        for c in range(9):
            for v in range(9):
                if x[r * 81 + c * 9 + v] == 1:
                    solved_board[r][c] = v + 1

    return solved_board


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    source = args[0] if args else SAMPLE_PUZZLE

    path = Path(source)
    text = path.read_text(encoding="utf-8") if path.is_file() else source

    try:
        board = parse_board(text)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    solution = solve_sudoku_ilp(board)
    if solution is None:
        print("No solution found for this puzzle.", file=sys.stderr)
        return 1

    for row in solution:
        print(" ".join(map(str, row)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
