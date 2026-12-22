# Changelog - P1_FFS

Working copy of `D:\VS\P1` for the Fast-FoundationStereo (FFS) integration.
`D:\VS\P1` is unchanged; `D:\VS\P1_backup_20261014` is a backup of it.
Newest entries first. "Tested" lines give the measurements behind each change.

---

## 2026-10-16 - Scorecard: RealSense vs FFS (no code change)

13 saved frames (3 sessions), tuned pose settings, one fit per frame.

| metric | RealSense | FFS |
|---|---|---|
| depth coverage, whole image | 92.7% | 98.8% |
| depth inside object masks | 84.5% | 99.9% |
| table noise around objects (RMS) | 1.36 mm | 0.76 mm |
| smeared points in masks (1-5 mm high) | 21.0% | 10.4% |
| USB stick tilt mean / worst | 8.1 / 25.3 deg | 6.6 / 15.2 deg |
| USB stick within 10 deg | 71% | 82% |
| Clip tilt mean / worst | 21.3 / 42.9 deg | 10.8 / 16.6 deg |
| Clip within 10 deg | 7% | 46% |
| position jitter between frames | 4.7 mm | 4.5 mm |
| orientation wobble between frames | 6.0 deg | 6.4 deg |
| time per snapshot (depth + pose) | 0.11 s | 0.46 s |

Verdict: FFS better on depth quality and pose accuracy; equal on stability;
RealSense ~4x faster. Percentages move a few points between runs (RANSAC).
User's live FFS run (2026-10-15 19:50-19:59, 6 snapshots) worked; clouds in
`outputs/ply/`. It still showed 3-4 "USB" detections per snapshot (false positives).

---

## 2026-10-15 - Clear error when started with the wrong venv

**Why:** running `03_inference/pose.py` with `D:\VS\P1\.venv` (VS Code's default,
since the workspace is `D:\VS\P1`) failed with confusing errors: first "no CUDA",
and after P1's venv got CUDA torch, `ModuleNotFoundError: No module named 'imageio'`
(P1's venv has none of the FFS packages).

**Changed** - `03_inference/pose.py`: exits at start with "Wrong Python: ..." and
the command to use, unless it runs on `D:\VS\P1_FFS\.venv`.

**Tested** - with P1's venv: the new message; with this copy's venv: self-test
passes; live `pose.py` ran 30 s without errors (camera on USB 3.2).

---

## 2026-10-15 - Head-to-head: RANSAC pose on FFS vs RealSense point clouds (no code change)

Same pose code on both clouds; 13 saved frames (3 sessions) x 3 runs. Tilt =
angle to the surface the object rests on (USB stick and clip lie flat).
"P1 original" = 10 mm threshold, 1000 iterations, no surface cut (least-squares
refit is always on in this copy). "Tuned" = 3 mm, 10000 iterations, 3 mm cut.

| settings | cloud | USB mean / worst | USB <10 deg | Clip mean / worst | Clip <10 deg | position jitter |
|---|---|---|---|---|---|---|
| P1 original | RealSense | 22.1 / 71.0 | 8% | 20.2 / 43.9 | 13% | 20.1 mm |
| P1 original | FFS | 21.6 / 34.8 | 15% | 28.4 / 48.0 | 3% | 12.5 mm |
| tuned | RealSense | 9.2 / 30.8 | 67% | 21.7 / 63.4 | 18% | 12.1 mm |
| tuned | FFS | 5.8 / 15.4 | 92% | 11.0 / 17.4 | 44% | 4.1 mm |

- FFS beats RealSense depth only together with the tuned settings; with the
  original 10 mm threshold there is no real gain.
- Fresh frames could not be added: the camera (back on USB 3.2 after a USB 2.1
  episode that stopped both projects) was pointing at a close object.

---

## 2026-10-14 - Ignore near-table points before the plane fit

**Why:** height profiles across the USB stick and clip (frame g2,
`outputs/depth_vs_pc/6_height_profile.png`) showed points at 0-6 mm height
*inside* the masks, at their edges - table pixels and smeared edges. Hardware
depth also has an 8-10 mm wide ramp on one side. These low points tilt the plane.

**Changed**
- `rs_yolo_pcd/pointcloud.py` - new `support_plane()`: plane of the surface an
  object rests on, from a ring 4-15 px around its mask, leaving out every detected
  object (otherwise neighbours were taken for table and the fit failed 14% of the time).
- `rs_yolo_pcd/estimator.py` - drops object points within `support_cut` of that
  surface before the plane fit (keeps all points if fewer than `min_object_points`
  would remain); reports `support_tilt` / `tilt_to_support_deg` (object surface vs
  the surface it rests on) in the printout and JSON.
- `rs_yolo_pcd/config.py`, `pose_config.yaml` - `support_cut: 0.003` (0 = off).

**Tested** (real `estimate_poses`, 13 saved frames x 5 runs, tilt vs surface;
the USB stick and clip lie flat):

| | before | after |
|---|---|---|
| FFS USB stick: mean / worst | 14.0 / 57.5 deg | 6.3 / 14.6 deg |
| FFS USB stick: detections avg >15 deg | 4 of 18 | 0 of 17 |
| FFS Clip: mean / worst | 15.8 / 42.6 deg | 11.1 / 18.2 deg |
| hardware USB: mean / worst | 18.7 / 49.0 deg | 10.1 / 33.5 deg |
| hardware Clip: mean / worst | 27.7 / 80.9 deg | 20.2 / 84.8 deg |
| surface found | - | 155 of 155 |
| time per frame (FFS) | 0.27 s | 0.29 s |

Cut levels tried: 2, 3, 4 mm. 4 mm was marginally better; 3 mm chosen to keep
more points on thinner objects.

## 2026-10-14 - Depth map and point cloud comparison (no code change)

Images and clouds in `03_inference/outputs/depth_vs_pc/` (frame g2, objects ~26 cm):
- `1_depth_full.jpg`, `2_depth_zoom.jpg` - FFS outlines match the colour image;
  hardware depth smears the USB stick and has dropout shadows around objects.
- `3_`-`5_cloud_*.jpg` - point clouds rendered (scene, objects oblique, side).
  FFS has a few stray points on the far featureless background.
- `6_height_profile.png` - height above table across the USB stick and clip:
  FFS shows sharp edges (USB ~17 mm wide, ~10 mm tall); hardware has an
  8-10 mm edge ramp and no depth on half the USB stick.
- `cloud_*_scene.ply`, `cloud_*_objects.ply` - open in any point cloud viewer.

---

## 2026-10-14 - Live test of the current settings (no code change)

Settings: `depth_source: ffs`, `plane_dist_threshold: 0.003`,
`plane_iterations: 10000`, least-squares refit. Decision: keep the plane-fit
method (no table-referenced pose).

5 live frames via `pose.py --offline` on captures, objects ~26-28 cm away.
Angle of each object's surface to the table (flat-lying should be near 0):

| object | realsense | ffs |
|---|---|---|
| USB stick | 0.7, 35.4, 2.5, 30.9, 7.9 | 6.4, 1.2, 6.8, 4.7, 43.8 |
| Clip | 10.9, 12.6, 9.4, 11.6, 40.9 | 10.0, 7.2, 7.3, 7.1, 39.7 |
| Toy Car (not flat) | 48-59 | 17-63 |

- FFS correct in 4 of 5 frames for both flat objects; hardware 3 of 5 (USB).
- In frame 4 both sources put the clip at ~40 deg: same frame, both depths, so
  the cause is that frame's mask/object shape, not the depth.
- Position spread 2-5 mm for both sources.
- False detections remain: a background "USB" at ~0.55-1.35 m (conf 0.30-0.77).

**Still open:** ~1 in 5 snapshots gives a wrong tilt for small flat objects.
Possible next step: median over 3-5 snapshots.

---

## 2026-10-14 - Steadier plane fit for small objects

**Why:** fitting the *same* 3D points 10 times gave surface directions up to
23 deg apart. RANSAC builds its plane from 3 random points, and on small objects
(USB stick, clip) two surfaces fit almost equally well.

**Changed**
- `03_inference/rs_yolo_pcd/geometry.py` - `fit_plane()` now refits the plane by
  least squares through all RANSAC inliers (the normal no longer depends on the
  3 random points).
- `03_inference/pose_config.yaml` - `plane_iterations: 1000` -> `10000`.

**Tested** (FFS depth, 8 saved frames x 5 runs, angle of each object's surface
to the table; flat-lying objects should be near 0):

| | before | after |
|---|---|---|
| USB repeat spread, median | 6.3 deg | 3.5 deg |
| Clip repeat spread, median / worst | 4.9 / 16.3 deg | 3.0 / 7.3 deg |
| Mean angle, USB / Clip | 12.8 / 17.4 deg | 11.6 / 15.7 deg |
| Worst single USB result | 38.7 deg | 39.3 deg (not fixed) |
| `estimate_poses` per snapshot | - | 0.12 s |

**Tried and rejected** (same frames)
- *Thinnest direction of all object points (PCA) instead of a plane:* worse
  (Clip mean 18-26 deg vs 15-18). The objects' point clouds are not thin
  (thickness/width 0.43-0.80), because mask-edge pixels take table/background depth.
- *Shrinking masks 3-6 px before 3D:* results changed by about as much as the
  random variation between runs; no reliable gain.

**Still open:** in ~2 of 12 USB detections the fit lands on the wrong surface.
A single plane is an ambiguous description of these objects.

---

## 2026-10-14 - Pose settings for FFS depth

**Changed** - `03_inference/pose_config.yaml`
- `depth_source: realsense` -> `ffs`
- `plane_dist_threshold: 0.01` -> `0.003` (10 mm is about the clip's thickness,
  so RANSAC could tilt freely)

**Tested** (5 live frames, objects ~31-35 cm away, angle to table, 3 mm threshold):
USB stick hardware 18-29 deg vs FFS mostly 5-8 deg (2 frames 27-35); Clip
hardware 28-39 deg (found in 3 of 5 frames) vs FFS 8-17 deg (one 31). FFS
found every object in every frame.

---

## 2026-10-14 - Fast-FoundationStereo depth source

**Why:** D435 hardware depth leaves holes on small, close objects (55-88% of
each mask filled). FFS computes depth from the camera's own IR pair.

**Licence:** FFS code and research weights are **non-commercial research only**
(NVIDIA License 3.3). They live in `D:\VS\P12_FastFoundationStereo` (checkpoint
`weights/23-36-37`) and are never copied into this project.

**New files**
- `03_inference/rs_yolo_pcd/stereo.py` - `StereoDepth`: loads FFS, IR pair ->
  disparity -> depth (m) in the left-IR frame. Runs `torch.compile` code
  uncompiled on Windows (no Triton).
- `03_inference/rs_yolo_pcd/align.py` - `align_depth_to_color()`: reprojects
  any left-IR depth map into the colour frame (like `rs.align`).
- `tools/compare_depth.py` - hardware vs FFS depth on the same frames.

**Changed files**
- `rs_yolo_pcd/config.py` - `depth_source`, `ir_streams`, `ffs_repo`,
  `ffs_checkpoint`, `ffs_valid_iters`, `ffs_max_disp`.
- `rs_yolo_pcd/camera.py` - streams IR 1+2; `stereo` calibration (IR
  intrinsics, baseline, IR->colour R,t); `read_stereo()`.
- `rs_yolo_pcd/frames.py` - `StereoCalib`; `save_frame()` can save the IR pair;
  `load_stereo()`.
- `rs_yolo_pcd/app.py` - live 's' and offline replay use FFS depth when
  `depth_source: ffs`; offline FFS results get an `_ffs` suffix.
- `03_inference/pose.py` - `--depth-source realsense|ffs`.
- `01_labelling/capture.py` - saves the IR pair + calibration with each frame.
- `03_inference/pose_config.yaml`, `README.md`, `requirements.txt`.

**Tested**
- FFS on its demo pair: correct disparity; 149 ms per 848x480 frame on the
  RTX 4090 (uncompiled), ~4.2 GB GPU memory.
- `align_depth_to_color` vs librealsense `rs.align` on the same frame:
  1 mm median difference on smooth surfaces.
- Live, objects ~19-25 cm: depth coverage 70% (hardware) vs 96% (FFS); mask fill
  55-88% vs 98-100%; both give the same table orientation (within 0.1 deg).
- Live and offline modes run with both sources; `pose.py --self-test` passes.

---

## 2026-10-14 - Working copy and environment

- Copied `D:\VS\P1` -> `D:\VS\P1_FFS` (robocopy, dates kept, `__pycache__` skipped).
- `.venv`: all 69 `Scripts\*.exe` launchers and `activate`/`activate.bat`
  repointed from P1's Python to this copy's (otherwise `pip` here would have
  installed into P1).
- `.venv` packages: torch 2.8.0 CPU -> **2.6.0+cu124**, torchvision 0.23.0 ->
  0.21.0+cu124, sympy 1.14.0 -> 1.13.1; added timm, einops, omegaconf, imageio
  (+ their dependencies); numpy kept at 1.26.4 (open3d/pyrealsense2 need 1.x).
- `01_labelling/dataset/` rebuilt (its `data.yaml` pointed at P1).
- README: VisioFirm model path -> `D:\VS\P1_FFS\models\best.pt`.
- Tested: trained model on GPU gives the same scores as on CPU
  (mask mAP50 0.919, mAP50-95 0.833).
