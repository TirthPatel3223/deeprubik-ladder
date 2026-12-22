@echo off
rem Phase one, V only (--no-q): the small piece-token network learns the cost-to-go from the ladder on 8,192 states
rem a step (half pool states, half their children) for 180 min, checked by V on every child; the test searches
rem value every child. Pause: create data\universal\probe\maltese\pieces_vonly_96x2_180min.pause; delete it and run
rem this file again to continue.
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /d C:\Users\tirth\OneDrive\Desktop\Projects\Cube_Solving_Pipeline
python -u scripts/probe_qhead.py --puzzle maltese --teacher ladder --teacher-config data/whole/maltese/distil_2000x4.best.pt --budget 250 --rung-keys --minutes 180 --d 96 --layers 2 --heads 4 --pieces --generators --no-q --v-batch 8192 --lr 1e-3 --lr-decay cosine --pool 400000 --round-minutes 3 --diag-every 15 --kappas "" --b-states 16 --b-width 4096 --b-time 176 --tag pieces_vonly_96x2_180min >> data\universal\probe\maltese\pieces_vonly_96x2_180min.log 2>&1
