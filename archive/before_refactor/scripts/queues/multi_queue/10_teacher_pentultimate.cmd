rem Pentultimate teacher: design, build, 2 learned rungs (S, L), acceptance test on 50 states scrambled 2,000-5,000 moves. Expected 2-3 h.
python -u scripts/auto.py --geometry data/corpus/pg/pg_pentultimate.json --out data/corpus/ladders/pg_pentultimate --accept-n 50 --accept-seed 2026
