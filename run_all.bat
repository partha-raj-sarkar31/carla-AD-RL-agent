@echo off
REM run_all.bat -- unattended batch. CARLA must already be running (see plan, step 2.1).
REM 1) EDIT the next line so it points at YOUR virtual-environment activate script.
call D:\CarlaPaper\venv\Scripts\activate.bat
REM The batch lives in the repo root, so cd to its own folder:
cd /d %~dp0
REM 2) Episodes per condition (decided from the smoke test, see plan step 2.3)
set N=5
REM Priority order: if time runs out, the first conditions are the ones the paper needs most.
for %%C in (E1 E2 A4 A2 A3 A1 A5) do (
  echo ===== %%C =====
  python run_eval.py --cond %%C --episodes %N%
)
python analyze.py
echo DONE
pause
