@echo off
chcp 65001 >nul
cd /d "%~dp0"
py -3 -m clean_baseline.run_thesis_stability_experiments %*
pause
