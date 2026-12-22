@echo off
rem Stage 2 again, with the ladder as the teacher and every label used for exactly one gradient step (--once): fresh
rem pools of 100,000 positions, each gone through once and dropped, plus the positions of a new teacher search every
rem 3 pools. The ladder labels about 11,000 positions a second with every move, so about 27 M fresh positions in
rem 90 min. The 2.75 M V network's encoder and V stay frozen; only the Q head trains. Same searches as
rem maltese_qhead_self.cmd (width 1,024; Q picks 1, 2, 4 x 1,024 children for V).
rem Pause: create data\universal\probe\maltese\qhead_ladder_once_192x4_90min.pause; run this file again to continue.
cd /d C:\Users\tirth\OneDrive\Desktop\Projects\Cube_Solving_Pipeline
python -u scripts/probe_qhead.py --puzzle maltese --teacher ladder --teacher-config data/whole/maltese/distil_2000x4.best.pt --budget 250 --rung-keys --init data/universal/probe/maltese/pieces_vonly_192x4_382min_w1024.pt --freeze-encoder --d 192 --layers 4 --heads 8 --pieces --generators --dec-layers 2 --d-dec 96 --dec-heads 4 --minutes 90 --lr 5e-4 --lr-decay cosine --once --pool 100000 --search-every 3 --round-minutes 10 --search-scrambles 4 --eval-states 1000 --diag-every 15 --width 1024 --time 600 --kappas 1,2,4 --b-states 0 --tag qhead_ladder_once_192x4_90min >> data\universal\probe\maltese\qhead_ladder_once_192x4_90min.log 2>&1
