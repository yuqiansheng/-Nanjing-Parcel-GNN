# Project Guide

## Active Baseline

The active experiment and demo workspace that should be used going forward is:

- `clean_baseline/`

Start from:

- `clean_baseline/README.md`
- `clean_baseline/run_all_baselines.py`
- `app.py`

## Legacy Root Scripts

These root-level scripts are older experimental drafts and should now be treated as legacy references:

- `baseline_experiment.py`
- `baseline_improved.py`
- `baseline_gcn.py`
- `baseline_final.py`
- `baseline_final_v2.py`
- `baseline_final_gcn.py`
- `app.py`

They are kept only to preserve your previous work.

## External Reference Repositories

These folders are imported model/code references, not the cleaned training pipeline:

- `HTGNN-main/`
- `SE-HTGNN/`
- `GNN-land-use/`
- `AutoST/`
- `GeoHG-main/`

## Main Data Folder

The experiment data used by the cleaned baseline is:

- `地块+地铁+道路/地块+地铁+道路/`

## Recommended Workflow

1. Read `clean_baseline/README.md`
2. Run `run_train.bat`
3. Run `run_app.bat`
4. Check outputs in `clean_baseline/outputs/professional_demo/`
5. Do all future thesis experiments inside `clean_baseline/`

## One-Click Scripts

To avoid PyCharm terminal `python` / `pip` / `streamlit` PATH issues, use:

- `run_train.bat`
- `run_app.bat`

These scripts use the bundled Python runtime directly by absolute path.
