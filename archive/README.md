# Archive

Old code kept for reference. The maintained versions are in the stage folders.

| Here | Replaced by |
|------|-------------|
| `prototypes/RS_pipeline.py`, `RSYolo*.py`, `RS1.py`, `RS2O3D.py` | `03_inference/pose.py` |
| `prototypes/RSforDistanceClipping.py` | `01_labelling/capture.py` |
| `prototypes/yoloTrain.py` | `02_training/train.py` |
| `prototypes/yoloTest.py` | `03_inference/detect.py` |
| `prototypes/rs_yolo_pcd_project_files/` | `03_inference/` (the package moved there) |
| `venv_leftovers/` | files that were inside `.venv` (old predictions) |

The standalone scripts still run: their model paths point at
`02_training/runs/`. `rs_yolo_pcd_project_files/run.py` does **not** run, since
its package now lives in `03_inference/rs_yolo_pcd`; use `03_inference/pose.py`.
`prototypes/.git` is an empty repository (no commits) that was in the old `PJ` folder.
