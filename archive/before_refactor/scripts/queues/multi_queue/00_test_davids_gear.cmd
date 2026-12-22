rem Teacher test, existing teacher: David's Gear Cube's designer ladder (data/auto/davids_gear_cube/auto_r7), 50 states scrambled 2,000-5,000 moves.
python -u scripts/accept.py --tables puzzles/davids_gear/tables.json --ladder-file data/auto/davids_gear_cube/auto_r7/ladder.json --n 50 --seed 2026 --out data/universal/teacher_tests/davids_gear.json
