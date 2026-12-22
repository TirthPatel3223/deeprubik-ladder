rem Teacher test, existing teacher: the hand-made Maltese ladder (data/ladders/learned_r7) on 50 random states scrambled 2,000-5,000 moves, every solution replayed. About 10 min.
python -u scripts/accept.py --puzzle maltese --ladder learned --n 50 --seed 2026 --out data/universal/teacher_tests/maltese.json
