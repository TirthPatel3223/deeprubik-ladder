@echo off
rem The new recipe (--v-batch): the small piece-token network on the Maltese for 60 min, against the 3.2 M whole network's 60-min test
rem (16/16 at 416.6 quarter turns). Pause: create data\universal\probe\maltese\pieces_small_vb_96x2_60min.pause;
rem delete it and run this file again to continue.
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /d C:\Users\tirth\OneDrive\Desktop\Projects\Cube_Solving_Pipeline
python -u scripts/probe_qhead.py --puzzle maltese --teacher ladder --teacher-config data/whole/maltese/distil_2000x4.best.pt --budget 250 --rung-keys --minutes 60 --d 96 --layers 2 --heads 4 --d-effect 32 --hidden 128 --rank-weight 0.2 --rank-tau 0.15 --lr-decay cosine --diag-every 10 --kappas 1 --b-states 0 --v-batch 4096 --pool 400000 --pieces --generators --dec-layers 2 --d-dec 96 --dec-heads 4 --tag pieces_small_vb_96x2_60min >> data\universal\probe\maltese\pieces_small_vb_96x2_60min.log 2>&1


