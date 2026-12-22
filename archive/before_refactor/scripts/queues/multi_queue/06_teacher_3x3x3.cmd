rem 3x3x3 teacher: trains its learned rungs (sized by rule) and is accepted on 50 states scrambled 2,000-5,000 moves. Expected 1.5-2.5 h.
python -u scripts/auto.py --geometry data/corpus/pg/pg_3x3x3.json --out data/corpus/ladders/pg_3x3x3 --accept-n 50 --accept-seed 2026
