@echo off
rem Overnight run (user, 2026-12-08): pilot puzzles, 16.8 M (384x6) from scratch, V and the Q head trained together;
rem on-policy replay buffer of the fast search's own states (docs/search_distribution.md) from 60 training min;
rem lr 2.5e-4 after 1,000 warm-up steps, cosine decay to 5% over 480 training min; fast-search final screen.
rem Pause: create data\universal\multi\pilot_384x6_frontier.pause. Resume: run this file again (same command, no --fresh).
rem Afterwards: the 64 / 32-scramble fast-search comparison with the control (pre-seeded in frontier_eval.json).
python -u scripts/distil_multi.py --tasks pilot --stop clock --minutes 480 --diag-minutes 20 --screen-minutes 100000 --d 384 --layers 6 --micro-tokens 80000 --slow-puzzles davids_gear,tangram_extreme,maltese --tag pilot_384x6_frontier --lr 2.5e-4 --warmup 1000 --lr-min 0.05 --require-teachers --mix quota --steer bits --q-weight 1 --q-abs-weight 1 --search-pool frontier --student-search q --student-width 1024 --student-rerank 2 --student-start 60 --student-puzzles davids_gear,tangram_extreme,pg_3x3x3,pg_helicopter --student-budget davids_gear:60,tangram_extreme:30,pg_3x3x3:15,pg_helicopter:15 --student-search-seconds 8 --student-per-step 64 --own-buffer 500000 --own-pool 100000 --own-min 50000 --student-share 0.5 --screen-search q --round-minutes 15
if exist data\universal\multi\pilot_384x6_frontier.json python -u data/universal/queue_multi/qsearch_eval.py data/universal/multi/frontier_eval.json search frontier=data/universal/multi/pilot_384x6_frontier.resume.pt
