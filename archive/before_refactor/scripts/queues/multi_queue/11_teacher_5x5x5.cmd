rem 5x5x5 teacher (unlocked export): design, build, 3 learned rungs (L, M, M), acceptance test on 50 states scrambled 2,000-5,000 moves. Expected 4-6 h; the 2^119 rung is the largest yet.
python -u scripts/auto.py --geometry data/corpus/pg/pg_5x5x5.json --out data/corpus/ladders/pg_5x5x5 --accept-n 50 --accept-seed 2026
