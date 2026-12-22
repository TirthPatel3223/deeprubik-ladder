rem Anchor specialist re-run: Tangram Extreme alone, 2.75 M, 60 min of TRAINING (job 12 counted its 17-min mid-run screen as training time, so it trained about 43 min; fixed in distil_multi.py on 2026-12-01). Kept beside job 12's result.
python -u scripts/distil_multi.py --tasks tangram_extreme --minutes 60 --screen-minutes 30 --tag spec_tangram_192x4_60train --require-teachers
