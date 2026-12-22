@echo off
rem Phase one, V only, at 1.9 M parameters (width 192, 4 layers, 8 heads): run if the 0.33 M network fails the 16
rem test states. 2,048 states a step, 8 hours. Pause: create
rem data\universal\probe\maltese\pieces_vonly_192x4_480min.pause; delete it and run this file again to continue.
cd /d C:\Users\tirth\OneDrive\Desktop\Projects\Cube_Solving_Pipeline
python -u scripts/probe_qhead.py --puzzle maltese --teacher ladder --teacher-config data/whole/maltese/distil_2000x4.best.pt --budget 250 --rung-keys --minutes 480 --d 192 --layers 4 --heads 8 --pieces --generators --no-q --v-batch 2048 --lr 5e-4 --lr-decay cosine --pool 400000 --round-minutes 5 --diag-every 30 --kappas "" --b-states 16 --b-width 4096 --b-time 176 --tag pieces_vonly_192x4_480min >> data\universal\probe\maltese\pieces_vonly_192x4_480min.log 2>&1
