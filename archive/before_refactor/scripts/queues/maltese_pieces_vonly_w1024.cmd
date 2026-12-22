@echo off
rem Width 1,024 and 600 s per state (the 176 s limit timed out at width 4,096). Test searches only for the 2.75 M V-only network as it was paused at 382 min (step 115,000): a copy of its resume
rem file under its own tag, with --minutes below the time already trained, so no training step runs and the original
rem run (pieces_vonly_192x4_480min) can still be continued to 480 min. 16 deep scrambles (seed 1), V on every child.
cd /d C:\Users\tirth\OneDrive\Desktop\Projects\Cube_Solving_Pipeline
python -u scripts/probe_qhead.py --puzzle maltese --teacher ladder --teacher-config data/whole/maltese/distil_2000x4.best.pt --budget 250 --rung-keys --minutes 382 --d 192 --layers 4 --heads 8 --pieces --generators --no-q --v-batch 2048 --lr 5e-4 --lr-decay cosine --pool 400000 --round-minutes 5 --diag-every 30 --kappas "" --b-states 16 --b-width 1024 --b-time 600 --tag pieces_vonly_192x4_382min_w1024 >> data\universal\probe\maltese\pieces_vonly_192x4_382min_w1024.log 2>&1
