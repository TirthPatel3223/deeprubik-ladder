@echo off
rem Three Maltese architecture probes in turn. Pause: create data\universal\probe\maltese\<tag>.pause
rem (the running probe saves and exits, and so does this batch). Run this batch again to continue.
cd /d C:\Users\tirth\OneDrive\Desktop\Projects\Cube_Solving_Pipeline
set COMMON=--puzzle maltese --teacher ladder --teacher-config data/whole/maltese/distil_2000x4.best.pt --budget 250 --rung-keys --minutes 120 --d 192 --layers 4 --heads 8 --d-effect 32 --hidden 128 --rank-weight 0.2 --rank-tau 0.15 --lr-decay cosine --diag-every 10 --home --kappas 1 --b-states 0
set OUT=data\universal\probe\maltese
for %%T in (arch_full arch_gen arch_base) do (
  if exist %OUT%\*.pause goto :paused
  if not exist %OUT%\%%T_192x4_120min.json call :run %%T
)
if exist %OUT%\*.pause goto :paused
echo all done
goto :eof
:run
set EXTRA=
if "%1"=="arch_full" set EXTRA=--generators --dec-layers 2
if "%1"=="arch_gen" set EXTRA=--generators
python -u scripts/probe_qhead.py %COMMON% %EXTRA% --tag %1_192x4_120min >> %OUT%\%1_192x4_120min.log 2>&1
goto :eof
:paused
echo paused
