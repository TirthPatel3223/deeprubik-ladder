# Code from before the refactor of 2026-12-21

One script per experiment, each with its own options. The package `deeprubik` replaces them; `docs/architecture.md` says which command
does what each script did.

| Folder | What it is |
|---|---|
| `scripts/` | all 52 scripts, exactly as they were |
| `scripts/queues/` | the command files that ran them one after another (they were in `scripts/runs/`) |
| `scratch/` | one test of a 1,000-move scramble |
| `unused_functions.py` | the few functions of the package that nothing called any more |
| `visualization/network_inputs/` | the script that made `visualization/network_inputs/data.json` |

They import the old packages `core` and `puzzles`, which are in git at commit `cb2f719`. To run one again, check that commit out beside
the project and use the script there:

    git worktree add ../Cube_Solving_Pipeline_old cb2f719

The networks and tables in `data/` were made by this code and are read by the new one.
