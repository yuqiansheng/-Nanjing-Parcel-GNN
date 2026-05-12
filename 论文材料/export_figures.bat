@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

set "DRAWIO=C:\Program Files\draw.io\draw.io.exe"
set "DRAWIO_DIR=论文材料\论文初稿\drawio_figures"
set "CHARTS_DIR=论文材料\论文初稿\charts"
set "IMGS_DIR=论文材料\论文初稿\SEU-Overleaf-南京地块论文\imgs"

echo ============================================
echo   Thesis Figure Export Script
echo ============================================
echo.

:: ── 1. Export all drawio files to PDF ──
echo [1/3] Exporting drawio files to PDF...
for %%f in ("%DRAWIO_DIR%\*.drawio") do (
    set "name=%%~nf"
    echo   Exporting: !name!
    "%DRAWIO%" -x -f pdf --crop -o "%IMGS_DIR%\%%~nf.pdf" "%%f"
    if errorlevel 1 (
        echo   ERROR: Failed to export !name!
    ) else (
        echo   OK: %%~nf.pdf
    )
)
echo.

:: ── 2. Rename drawio PDFs to imgs naming convention ──
echo [2/3] Renaming drawio PDFs to match imgs/ naming...
cd /d "%IMGS_DIR%"

if exist "图1-1_研究总体框架图.pdf"   ren "图1-1_研究总体框架图.pdf"   "fig-1-1-framework.pdf"
if exist "图1-2_任务一与任务二对比示意图.pdf" ren "图1-2_任务一与任务二对比示意图.pdf" "fig-1-2-tasks.pdf"
if exist "图2-1_原始数据组织图.pdf"   ren "图2-1_原始数据组织图.pdf"   "fig-2-1-data-sources.pdf"
if exist "图2-2_特征构建流程图.pdf"   ren "图2-2_特征构建流程图.pdf"   "fig-2-2-feature-flow.pdf"
if exist "图2-3_异构图结构示意图.pdf"   ren "图2-3_异构图结构示意图.pdf"   "fig-2-3-hetero-graph.pdf"
if exist "图2-4_任务一输入输出示意图.pdf" ren "图2-4_任务一输入输出示意图.pdf" "fig-2-4-task1.pdf"
if exist "图2-5_任务二mask与补全示意图.pdf" ren "图2-5_任务二mask与补全示意图.pdf" "fig-2-5-task2-mask.pdf"
if exist "图3-1_Baseline方法分类图.pdf" ren "图3-1_Baseline方法分类图.pdf" "fig-3-1-baselines.pdf"
if exist "图3-2_MART-HGNN总体结构图.pdf" ren "图3-2_MART-HGNN总体结构图.pdf" "fig-3-2-marthgnn.pdf"
if exist "图3-3_关系自适应融合示意图.pdf" ren "图3-3_关系自适应融合示意图.pdf" "fig-3-3-relation-fusion.pdf"
if exist "图4-1_实验流程图.pdf"   ren "图4-1_实验流程图.pdf"   "fig-4-1-experiment-flow.pdf"

echo   Drawio renames done.
echo.

:: ── 3. Copy and rename chart files ──
echo [3/3] Copying chart files...
cd /d "%~dp0"

set "C=论文材料\论文初稿\charts"
set "I=论文材料\论文初稿\SEU-Overleaf-南京地块论文\imgs"

:: Chapter 4 charts (PDF for LaTeX)
if exist "%C%\图4-1_任务一Overall对比柱状图.pdf" copy /Y "%C%\图4-1_任务一Overall对比柱状图.pdf" "%I%\fig-4-2-task1-overall.pdf" >nul && echo   fig-4-2-task1-overall.pdf
if exist "%C%\图4-2_任务二Overall对比柱状图.pdf" copy /Y "%C%\图4-2_任务二Overall对比柱状图.pdf" "%I%\fig-4-3-task2-overall.pdf" >nul && echo   fig-4-3-task2-overall.pdf
if exist "%C%\图4-3_完整图与仅地块邻接图对比.pdf" copy /Y "%C%\图4-3_完整图与仅地块邻接图对比.pdf" "%I%\fig-4-4-graph-variant.pdf" >nul && echo   fig-4-4-graph-variant.pdf
if exist "%C%\图4-4_组件消融柱状图.pdf" copy /Y "%C%\图4-4_组件消融柱状图.pdf" "%I%\fig-4-5-ablation.pdf" >nul && echo   fig-4-5-ablation.pdf
if exist "%C%\图4-7_关系消融柱状图.pdf" copy /Y "%C%\图4-7_关系消融柱状图.pdf" "%I%\fig-4-6-relation-ablation.pdf" >nul && echo   fig-4-6-relation-ablation.pdf
if exist "%C%\图4-5_遮蔽比例鲁棒性折线图.pdf" copy /Y "%C%\图4-5_遮蔽比例鲁棒性折线图.pdf" "%I%\fig-4-7-mask-ratio.pdf" >nul && echo   fig-4-7-mask-ratio.pdf
if exist "%C%\图4-6_参数量与性能关系图.pdf" copy /Y "%C%\图4-6_参数量与性能关系图.pdf" "%I%\fig-4-8-complexity.pdf" >nul && echo   fig-4-8-complexity.pdf
:: Extra charts not yet in thesis
if exist "%C%\图4-8_多seed稳定性图.pdf" copy /Y "%C%\图4-8_多seed稳定性图.pdf" "%I%\fig-4-9-stability.pdf" >nul && echo   fig-4-9-stability.pdf
if exist "%C%\图4-9_年度误差分析折线图.pdf" copy /Y "%C%\图4-9_年度误差分析折线图.pdf" "%I%\fig-4-10-yearly.pdf" >nul && echo   fig-4-10-yearly.pdf

:: Chapter 5 figures (both PDF and PNG)
if exist "%C%\图5-1_系统运行流程图.pdf" copy /Y "%C%\图5-1_系统运行流程图.pdf" "%I%\fig-5-1-system.pdf" >nul && echo   fig-5-1-system.pdf
if exist "%C%\图5-2_前端首页概览.png" copy /Y "%C%\图5-2_前端首页概览.png" "%I%\fig-5-2-frontend-home.png" >nul && echo   fig-5-2-frontend-home.png
if exist "%C%\图5-3_任务一模型对比页面.png" copy /Y "%C%\图5-3_任务一模型对比页面.png" "%I%\fig-5-3-task1-page.png" >nul && echo   fig-5-3-task1-page.png
if exist "%C%\图5-4_任务二补全结果页面.png" copy /Y "%C%\图5-4_任务二补全结果页面.png" "%I%\fig-5-4-task2-page.png" >nul && echo   fig-5-4-task2-page.png
if exist "%C%\图5-5_双结果对比页面.png" copy /Y "%C%\图5-5_双结果对比页面.png" "%I%\fig-5-5-prediction-detail.png" >nul && echo   fig-5-5-prediction-detail.png

echo.
echo ============================================
echo   Done! All figures exported to imgs/
echo ============================================
echo.
echo Next: Recompile LaTeX (main.tex) to see figures.
echo If a figure still shows placeholder, check filename match.
pause
