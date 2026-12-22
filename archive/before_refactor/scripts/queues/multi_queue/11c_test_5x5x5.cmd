rem The 5x5x5 teacher's 50-state test again (2,000-5,000-move scrambles, seed 2026), after the edge rung's retraining (its fingerprint changes if the network was replaced).
python -u scripts/accept.py --geometry data/corpus/pg/pg_5x5x5.json --ladder-file data/corpus/ladders/pg_5x5x5/ladder.json --n 50 --seed 2026 --out data/corpus/ladders/pg_5x5x5/acceptance.json
