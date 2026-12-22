"""Stage 1a - capture RGB-D frames from the RealSense for labelling.

    python capture.py

Press 's' to save a frame, 'q' to quit. Each save writes:
    data/images/<ts>.png         colour image, ready to upload to VisioFirm
    data/depth/<ts>_depth.png    16-bit depth aligned to the colour image
    data/depth/<ts>.json         intrinsics + depth scale (+ stereo calibration)
    data/depth/<ts>_ir_left.png, _ir_right.png   the IR pair (when ir_streams: true),
                                 for replaying the frame with stereo depth

The depth files let `03_inference/pose.py --offline` replay the exact frame
later without the camera. Stream settings come from 03_inference/pose_config.yaml
so captured images match what the pose pipeline sees.
"""

import argparse
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "03_inference"))
from project import load_project  # noqa: E402
from rs_yolo_pcd.config import Config  # noqa: E402
from rs_yolo_pcd.frames import save_frame  # noqa: E402


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    project = load_project()
    cfg = Config.load(ROOT / "03_inference" / "pose_config.yaml")

    from rs_yolo_pcd.camera import RealSenseCamera
    try:
        camera = RealSenseCamera(cfg)
    except RuntimeError as e:
        sys.exit(f"Could not start the RealSense camera: {e}")

    saved = 0
    print(f"Saving to {project.images_dir}. Press 's' to save, 'q' to quit.")
    try:
        while True:
            if camera.stereo is not None:
                frame = camera.read_stereo()
                if frame is None:
                    continue
                depth_image, color_image = frame.depth, frame.color
            else:
                depth_image, color_image = camera.read()
                if depth_image is None:
                    continue
            preview = cv2.cvtColor(color_image, cv2.COLOR_RGB2BGR)
            cv2.putText(preview, f"saved: {saved}   s=save  q=quit", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("Capture", preview)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("s"):
                stem = time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"
                ir_pair = (frame.ir_left, frame.ir_right) if camera.stereo is not None else None
                save_frame(stem, color_image, depth_image, camera.intrinsics,
                           camera.depth_scale, project.images_dir, project.depth_dir,
                           ir_pair=ir_pair, stereo=camera.stereo)
                saved += 1
                print(f"[capture] saved {stem}")
            elif key == ord("q"):
                break
    finally:
        camera.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
