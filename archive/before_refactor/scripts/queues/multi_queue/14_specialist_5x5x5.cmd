rem Anchor specialist: the 5x5x5 alone, 2.75 M, 120 min (116 tokens: micro-batches of about 1,700).
python -u scripts/distil_multi.py --tasks pg_5x5x5 --minutes 120 --screen-minutes 60 --tag spec_5x5x5_192x4 --require-teachers
