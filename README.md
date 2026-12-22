# ffs-vs-d435-depth
Detection and Pose estimation using Fast-foundation stereo against on-board d435 depth accuracy and performance comparison

<img width="1343" height="716" alt="image" src="https://github.com/user-attachments/assets/58e4e0d3-ef5e-4f41-8b4f-0ac79851c841" />

<img width="1193" height="635" alt="image" src="https://github.com/user-attachments/assets/e5c082f3-a786-4227-a15f-eaa44f806e03" />

## Test Result
<img width="848" height="480" alt="g2_pose" src="https://github.com/user-attachments/assets/467e61f9-e8ea-47c1-ac76-27e29f433f99" />

# RealSense object detection + pose estimation

Label images → train a YOLO11 segmentation model → detect objects and estimate
their 3D pose from RealSense depth. Classes: **Clip, Toy Car, USB**.

Labelling is done in **VisioFirm** (`D:\VS\P8_VisioFormAutoLabel\VisioFirm`),
which can auto-label new images with the trained model.

```mermaid
flowchart LR
    subgraph S1["01_labelling"]
        A[capture.py<br/>RealSense RGB-D] --> U[make_upload.py<br/>zip for VisioFirm]
        U --> B[label.py<br/>VisioFirm: auto-label + fix]
        B --> I[import_export.py<br/>VisioFirm YOLO export]
        I --> C[build_dataset.py<br/>YOLO-seg dataset]
    end
    subgraph S2["02_training"]
        D[train.py] --> E[validate.py]
    end
    subgraph S3["03_inference"]
        F[detect.py<br/>2D masks]
        G[pose.py<br/>3D plane pose]
    end
    C --> D
    D -- "--promote" --> M[(models/best.pt)]
    M --> F
    M --> G
    M -. auto-label .-> B
    A -. saved depth .-> G
```

## Folder layout

```
P1/
├── project.yaml            classes + paths shared by every stage
├── project.py              loader for project.yaml
├── requirements.txt
├── 01_labelling/
│   ├── capture.py          RealSense → colour PNG (to label) + aligned depth
│   ├── make_upload.py      builds the zip to upload into VisioFirm
│   ├── label.py            starts VisioFirm and prints the steps
│   ├── import_export.py    VisioFirm YOLO export → data/visiofirm/
│   ├── build_dataset.py    all labels → dataset/ (YOLO segmentation format)
│   ├── labels.py           shared label reading/writing
│   ├── data/
│   │   ├── images/         captured images waiting to be labelled
│   │   ├── depth/          depth + intrinsics from capture.py
│   │   ├── upload/         zips for VisioFirm
│   │   ├── visiofirm/      labels imported from VisioFirm  ← source of truth
│   │   ├── labelme/        the first 21 images, labelled in labelme
│   │   ├── split.yaml      which image is train / val
│   │   └── legacy/         older SolLabel + A/B/C label sets (not used)
│   └── dataset/            GENERATED - never edit by hand
├── 02_training/
│   ├── train.yaml          hyper-parameters
│   ├── train.py
│   ├── validate.py
│   └── runs/               one folder per training run
├── 03_inference/
│   ├── detect.py           2D detection + masks on images / video / webcam
│   ├── pose.py             detection + 3D pose (live camera or saved frames)
│   ├── pose_config.yaml    camera, model and plane-fit settings
│   ├── rs_yolo_pcd/        pose package (camera, detector, point cloud, geometry,
│   │                       stereo.py + align.py for Fast-FoundationStereo depth)
│   └── outputs/            results
├── models/
│   ├── best.pt             the model detect.py and pose.py use
│   └── pretrained/         yolo11n-seg.pt, yolo11n.pt, yolov8n.pt
├── tools/
│   ├── check_cuda.py
│   ├── compare_depth.py    RealSense vs Fast-FoundationStereo depth on the same frames
│   └── restore_dates.py
└── archive/                old prototypes (RS_pipeline.py, RSYolo.py, ...)
```

## Workflow

Run each script from its own folder with the project venv
(`..\.venv\Scripts\python.exe`, or activate `.venv` first).

**1. Label (VisioFirm)**
```bash
cd 01_labelling
python capture.py                 # s = save frame, q = quit  -> data/images/
python make_upload.py             # zip of new captures       -> data/upload/
python make_upload.py --labelled  # or: existing labels too, to review/edit them
python label.py                   # starts VisioFirm in the browser
```
In VisioFirm:
1. New project, type **Segmentation**, classes exactly `Clip, Toy Car, USB`;
   upload the zip.
2. AI pre-annotation → **Ultralytics Model**, path `D:\VS\P1_FFS\models\best.pt`
   (your model finds the boxes, SAM2 draws the masks). Check and fix every image.
3. Export → **YOLO**, then:
```bash
python import_export.py <downloaded zip>   # -> data/visiofirm/
python build_dataset.py                    # rebuilds dataset/ from all labels
```

**2. Train**
```bash
cd 02_training
python train.py --promote  # trains with train.yaml, copies best.pt to models/
python validate.py         # box + mask mAP on the val split
```

**3. Detect + pose**
```bash
cd 03_inference
python detect.py ../01_labelling/dataset/images/val
python pose.py             # live: s = detect + pose, q = quit
python pose.py --offline   # replay every frame saved by capture.py
python pose.py --self-test # check model + config without a camera
python pose.py --depth-source ffs             # pose from stereo depth (see below)
python ..\tools\compare_depth.py --frames 5   # hardware vs stereo depth, side by side
```

## Stereo depth: Fast-FoundationStereo (research use only)

Instead of the D435's hardware depth, pose can use depth computed from the
camera's rectified IR pair by NVIDIA's
[Fast-FoundationStereo](https://github.com/NVlabs/Fast-FoundationStereo) (FFS).
Set `depth_source: ffs` in `03_inference/pose_config.yaml`, or pass
`--depth-source ffs`. It runs when you press `s` (about 0.15 s on the RTX 4090);
the live preview keeps hardware depth.

- **Licence:** FFS code and research weights are for **non-commercial research
  only** (NVIDIA License, section 3.3). They live outside this project in
  `D:\VS\P12_FastFoundationStereo` and are never copied in. For commercial use,
  NVIDIA publishes C-Fast-FoundationStereo under a separate agreement.
- **Setup:** the checkout + `weights/23-36-37/` (from the repo's Google Drive
  link), a CUDA build of torch, and `timm einops omegaconf imageio` in this venv.
  Paths are `ffs_repo` / `ffs_checkpoint` in `pose_config.yaml`.
- **Windows:** FFS uses `torch.compile`, which needs Triton (Linux only), so it
  runs uncompiled here - same output, about 3x slower than NVIDIA's figures.
- **How:** IR pair → FFS disparity → depth `fx·baseline/disparity` in the left-IR
  frame → reprojected into the colour frame (`align.py`, checked against
  librealsense's own alignment: 1 mm median difference on smooth surfaces) →
  the same pose code as hardware depth.
- `capture.py` saves the IR pair with every frame, so captures can be replayed
  with either depth: `pose.py --offline --depth-source ffs`.

## How the pose is computed

For each detected object the mask pixels are back-projected with the aligned
depth into a 3D point cloud (camera frame, metres). The outliers are removed and
a RANSAC plane is fitted. The object frame is:

- **origin**: centroid of the plane points
- **Z**: the plane normal, facing the camera
- **X**: the object's longest direction in that plane, pointing to image-right
- **Y**: Z × X

Position is reported in mm and rotation as a matrix and as XYZ Euler angles.
Objects that look the same after a half turn have a 180° ambiguity in X.

## Adding classes or images

- New images: capture or copy them into `01_labelling/data/images/`, then follow
  step 1. Existing train/val assignments never change.
- New class: append it to `classes` in `project.yaml` (never reorder), add it
  to the VisioFirm project, and retrain.
- An image labelled in both labelme and VisioFirm uses the VisioFirm labels.

