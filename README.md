# Nonogram solver

Original solver for the make.fun nonogram bounty. Node 22, no dependencies.

## How it works
- Each line (row/column) is solved with forward/backward dynamic
  programming over its block clues: a cell is forced filled/empty only if
  it is so in every placement consistent with the known cells. No
  placement enumeration, so long lines with many short blocks stay fast.
- Lines are propagated to a fixed point (rows and columns feeding each
  other), then deterministic backtracking: at each node, probe the cells
  of the least-constrained line (try both values, keep common forced
  cells, force the other value on contradiction), then branch on the
  median unknown cell of that line, filled first.
- Budgets are counted in search nodes/probes, never by wall clock, so
  two runs produce identical output. Every instance is always answered
  in valid format, even if its search budget is exhausted.

## Run
```
MAKEFUN_INPUT_DIR=<input> MAKEFUN_OUTPUT_DIR=<output> node main.ts
```
