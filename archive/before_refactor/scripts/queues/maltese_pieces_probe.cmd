@echo off
rem The Maltese piece-token probe (docs/universal_network.md, section 3.3b), the same settings as the sticker probes.
rem Pause: create data\universal\probe\maltese\pieces_full_192x4_120min.pause; run this file again to continue
rem (delete the .pause file first).
cd /d C:\Users\tirth\OneDrive\Desktop\Projects\Cube_Solving_Pipeline
set COMMON=--puzzle maltese --teacher ladder --teacher-config data/whole/maltese/distil_2000x4.best.pt --budget 250 --rung-keys --minutes 120 --d 192 --layers 4 --heads 8 --d-effect 32 --hidden 128 --rank-weight 0.2 --rank-tau 0.15 --lr-decay cosine --diag-every 10 --home --kappas 1 --b-states 0
python -u scripts/probe_qhead.py %COMMON% --pieces --generators --dec-layers 2 --tag pieces_full_192x4_120min >> data\universal\probe\maltese\pieces_full_192x4_120min.log 2>&1
