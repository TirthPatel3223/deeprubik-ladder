@echo off
rem Stage 2: the Q head on top of the 2.75 M piece-token V network (382 min, 16/16 at 451.8 with V on every child,
rem width 1,024). Encoder and V frozen; the targets are the network's own V of every child plus the move's cost
rem (--self-teacher), so a search that lets Q pick the children for V should match the search with V on every child.
rem Labelling with the network's own V runs at about 155 states a second, hence small pools. 2 hours, then searches
rem on the 16 deep scrambles at width 1,024 with Q picking 1, 2 or 4 x the width of children for V.
rem The 'A teacher' search (V on every child, width 1,024, 600 s) is seeded from pieces_vonly_192x4_382min_w1024.json.
rem Pause: create data\universal\probe\maltese\qhead_self_192x4_120min.pause; run this file again to continue.
cd /d C:\Users\tirth\OneDrive\Desktop\Projects\Cube_Solving_Pipeline
python -u scripts/probe_qhead.py --puzzle maltese --teacher ladder --teacher-config data/whole/maltese/distil_2000x4.best.pt --budget 250 --rung-keys --init data/universal/probe/maltese/pieces_vonly_192x4_382min_w1024.pt --self-teacher --d 192 --layers 4 --heads 8 --pieces --generators --dec-layers 2 --d-dec 96 --dec-heads 4 --minutes 120 --lr 5e-4 --lr-decay cosine --pool 30000 --round-minutes 12 --search-scrambles 2 --search-cap 20000 --eval-states 1000 --diag-every 30 --width 1024 --time 600 --kappas 1,2,4 --b-states 0 --tag qhead_self_192x4_120min >> data\universal\probe\maltese\qhead_self_192x4_120min.log 2>&1
