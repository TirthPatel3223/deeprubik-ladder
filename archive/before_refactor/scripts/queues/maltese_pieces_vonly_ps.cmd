@echo off
rem As maltese_pieces_vonly_large.cmd (2.75 M parameters, V only, 2,048 states a step, 8 hours), plus --phase-scale:
rem each stage's V error is measured in that stage's own average move cost, so the cheap corner moves (cost 1) are
rem not drowned out by the expensive macro stages. Pause: create
rem data\universal\probe\maltese\pieces_vonly_ps_192x4_480min.pause; delete it and run this file again to continue.
cd /d C:\Users\tirth\OneDrive\Desktop\Projects\Cube_Solving_Pipeline
python -u scripts/probe_qhead.py --puzzle maltese --teacher ladder --teacher-config data/whole/maltese/distil_2000x4.best.pt --budget 250 --rung-keys --minutes 480 --d 192 --layers 4 --heads 8 --pieces --generators --no-q --phase-scale --v-batch 2048 --lr 5e-4 --lr-decay cosine --pool 400000 --round-minutes 5 --diag-every 30 --kappas "" --b-states 16 --b-width 4096 --b-time 176 --tag pieces_vonly_ps_192x4_480min >> data\universal\probe\maltese\pieces_vonly_ps_192x4_480min.log 2>&1
