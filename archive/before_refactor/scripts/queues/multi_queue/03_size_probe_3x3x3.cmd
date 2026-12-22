rem Sizing rule check 1: the 3x3x3's first learned rung (~2^26 cosets, class S) at 256x2 and at 1000x4, 30 min each, no repairs. Result: data/universal/size_probe/pg_3x3x3/summary.json.
python -u scripts/size_probe.py --puzzle pg_3x3x3 --sizes 256x2,1000x4 --minutes 30
