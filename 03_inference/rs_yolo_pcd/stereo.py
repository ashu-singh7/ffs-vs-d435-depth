"""Depth from the D435's IR pair with Fast-FoundationStereo (FFS).

FFS (NVlabs/Fast-FoundationStereo) is licensed for non-commercial research only
(NVIDIA License, section 3.3), so it is used from its own checkout (cfg.ffs_repo)
and never copied into this project. Needs a CUDA GPU.
"""

import sys
from pathlib import Path

import numpy as np

from .align import align_depth_to_color
from .config import Config
from .frames import Intrinsics, StereoCalib


class StereoDepth:
    def __init__(self, cfg: Config):
        repo, checkpoint = Path(cfg.ffs_repo), Path(cfg.ffs_checkpoint)
        if not (repo / "core").is_dir():
            raise SystemExit(f"[ffs] Fast-FoundationStereo checkout not found at {repo} (set ffs_repo)")
        if not checkpoint.is_file():
            raise SystemExit(f"[ffs] checkpoint not found: {checkpoint} (set ffs_checkpoint)")
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))

        import torch
        if not torch.cuda.is_available():
            raise SystemExit(f"[ffs] needs a CUDA GPU; torch {torch.__version__} has no CUDA")
        try:
            import triton  # noqa: F401
        except ImportError:
            # FFS wraps one function in torch.compile, which needs Triton (not
            # available on Windows). Run it eagerly instead: same result, slower.
            torch._dynamo.config.disable = True
        from core.utils.utils import InputPadder
        from Utils import AMP_DTYPE

        self.torch, self.InputPadder, self.amp_dtype = torch, InputPadder, AMP_DTYPE
        self.iters = cfg.ffs_valid_iters
        torch.autograd.set_grad_enabled(False)
        # The checkpoint is a whole pickled model (as in FFS's own run_demo.py).
        self.model = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
        self.model.args.valid_iters = cfg.ffs_valid_iters
        self.model.args.max_disp = cfg.ffs_max_disp
        self.model.cuda().eval()
        self._warm = False

    def disparity(self, ir_left, ir_right):
        """Disparity in pixels (float32, left-IR frame) from two rectified 8-bit images."""
        torch = self.torch
        h, w = ir_left.shape[:2]

        def to_tensor(img):
            img = np.dstack([img] * 3) if img.ndim == 2 else img[..., :3]
            return torch.as_tensor(np.ascontiguousarray(img)).cuda().float()[None].permute(0, 3, 1, 2)

        left, right = to_tensor(ir_left), to_tensor(ir_right)
        padder = self.InputPadder(left.shape, divis_by=32, force_square=False)
        left, right = padder.pad(left, right)
        with torch.amp.autocast("cuda", enabled=True, dtype=self.amp_dtype):
            disp = self.model.forward(left, right, iters=self.iters, test_mode=True,
                                      optimize_build_volume="pytorch1")
        return padder.unpad(disp.float()).cpu().numpy().reshape(h, w).clip(0, None)

    def depth(self, ir_left, ir_right, calib: StereoCalib):
        """Depth in metres in the left-IR frame; 0 where invalid."""
        if not self._warm:                       # first call is slow (CUDA kernel setup)
            self.disparity(ir_left, ir_right)
            self._warm = True
        disp = self.disparity(ir_left, ir_right)
        u = np.arange(disp.shape[1])[None, :]
        valid = (disp > 0.5) & (u - disp >= 0)   # FFS "remove invisible": not seen by the right camera
        depth = np.zeros_like(disp)
        depth[valid] = calib.ir.fx * calib.baseline / disp[valid]
        return depth

    def depth_in_color(self, ir_left, ir_right, calib: StereoCalib, color: Intrinsics):
        """Stereo depth reprojected into the colour frame: uint16 mm (depth_scale 0.001)."""
        return align_depth_to_color(self.depth(ir_left, ir_right, calib), calib, color)
