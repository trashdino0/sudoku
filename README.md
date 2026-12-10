# Sudoku MILP Solver

Solves 9x9 Sudoku puzzles by formulating them as a mixed-integer linear program
and handing them to [SciPy](https://scipy.org/)'s `milp` (HiGHS) solver.

## How it works

Each possible placement is a binary variable `x[r, c, v]` — 729 variables in
total. The solver is subject to 324 equality constraints:

- one value per cell (81),
- one of each value per row (81),
- one of each value per column (81),
- one of each value per 3x3 box (81).

The starting clues are appended as extra equality rows. The objective is zero,
so any feasible assignment is a valid solution. It is a deliberately small
declarative model: no search, backtracking, or heuristics.

## Requirements

- Python 3.10+
- NumPy
- SciPy 1.9+ (for `scipy.optimize.milp`)

```bash
pip install -r requirements.txt
```

## Usage

Solve the built-in sample:

```bash
python sudoku.py
```

Solve a puzzle from a file (81 cells, whitespace ignored, `0` or `.` for blanks):

```bash
python sudoku.py puzzle.txt
```

Pass the grid directly:

```bash
python sudoku.py 530070000600195000098000060800060003400803001700020006060000280000419005000080079
```

Output for the sample:

```text
5 3 4 6 7 8 9 1 2
6 7 2 1 9 5 3 4 8
1 9 8 3 4 2 5 6 7
8 5 9 7 6 1 4 2 3
4 2 6 8 5 3 7 9 1
7 1 3 9 2 4 8 5 6
9 6 1 5 3 7 2 8 4
2 8 7 4 1 9 6 3 5
3 4 5 2 8 6 1 7 9
```

## Using it as a module

```python
from sudoku import parse_board, solve_sudoku_ilp

board = parse_board("530070000600195000098000060800060003400803001700020006060000280000419005000080079")
solution = solve_sudoku_ilp(board)
```

`solve_sudoku_ilp` returns `None` when no solution exists.

## License

MIT
