"""Stage 0/1 - RealSense camera: lifecycle, sensor config, alignment, intrinsics."""

import time
from dataclasses import dataclass

import numpy as np
import pyrealsense2 as rs

from .config import Config
from .frames import Intrinsics, StereoCalib


@dataclass
class StereoFrame:
    """One simultaneous capture: colour, depth (aligned to colour and raw), IR pair."""
    color: np.ndarray        # RGB
    depth: np.ndarray        # uint16, aligned to colour
    depth_raw: np.ndarray    # uint16, left-IR frame (as the sensor produces it)
    ir_left: np.ndarray      # uint8
    ir_right: np.ndarray     # uint8


class RealSenseCamera:
    """Owns the RealSense pipeline, sensor config, alignment, and intrinsics."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.pipeline = rs.pipeline()
        self._configure_and_start()
        self._configure_sensors()

        # Align depth -> color so mask pixels map directly onto depth pixels.
        self.align = rs.align(rs.stream.color)

        self.depth_scale = (
            self.profile.get_device().first_depth_sensor().get_depth_scale()
        )
        self.intrinsics = Intrinsics.from_rs(
            self.profile.get_stream(rs.stream.color)
            .as_video_stream_profile()
            .get_intrinsics()
        )
        self.stereo = self._stereo_calib() if self.cfg.ir_streams else None

    def _configure_and_start(self):
        config = rs.config()
        config.enable_stream(
            rs.stream.depth, self.cfg.width, self.cfg.height, rs.format.z16, self.cfg.fps
        )
        config.enable_stream(
            rs.stream.color, self.cfg.width, self.cfg.height, rs.format.rgb8, self.cfg.fps
        )
        if self.cfg.ir_streams:
            # The rectified IR pair, for stereo depth. The emitter stays on: its dot
            # pattern adds texture that helps stereo matching on plain surfaces.
            for index in (1, 2):
                config.enable_stream(rs.stream.infrared, index, self.cfg.width, self.cfg.height,
                                     rs.format.y8, self.cfg.fps)

        t0 = time.time()
        self.profile = self.pipeline.start(config)
        print(f"[camera] streaming started in {time.time() - t0:.2f}s")

    def _configure_sensors(self):
        device = self.profile.get_device()

        # Depth sensor: disable auto-exposure, then set manual exposure/gain.
        depth_sensor = device.first_depth_sensor()
        if depth_sensor.supports(rs.option.enable_auto_exposure):
            depth_sensor.set_option(rs.option.enable_auto_exposure, 0)
        try:
            depth_sensor.set_option(rs.option.exposure, self.cfg.depth_exposure)
            depth_sensor.set_option(rs.option.gain, self.cfg.depth_gain)
            print("[camera] depth exposure/gain set")
        except Exception as e:
            print(f"[camera] failed to set depth options: {e}")

        # Color sensor (query_sensors()[1] is the RGB sensor on D4xx).
        try:
            color_sensor = device.query_sensors()[1]
            color_sensor.set_option(rs.option.exposure, self.cfg.color_exposure)
            color_sensor.set_option(rs.option.gain, self.cfg.color_gain)
            print("[camera] color exposure/gain set")
        except Exception as e:
            print(f"[camera] failed to set color options: {e}")

    def read(self):
        """Return (depth_image uint16, color_image RGB) aligned to color, or (None, None)."""
        frames = self.pipeline.wait_for_frames()
        aligned = self.align.process(frames)
        depth_frame = aligned.get_depth_frame()
        color_frame = aligned.get_color_frame()
        if not depth_frame or not color_frame:
            return None, None
        depth_image = np.asanyarray(depth_frame.get_data())
        color_image = np.asanyarray(color_frame.get_data())
        return depth_image, color_image

    def _stereo_calib(self) -> StereoCalib:
        """Left-IR intrinsics, IR baseline, and the left-IR -> colour transform.

        The left IR camera is the depth sensor's own frame, so the D435's raw depth
        and stereo depth from the IR pair share these coordinates.
        """
        ir1 = self.profile.get_stream(rs.stream.infrared, 1).as_video_stream_profile()
        ir2 = self.profile.get_stream(rs.stream.infrared, 2)
        color = self.profile.get_stream(rs.stream.color)
        baseline = abs(ir1.get_extrinsics_to(ir2).translation[0])
        ext = ir1.get_extrinsics_to(color)
        R = np.asarray(ext.rotation).reshape(3, 3).T     # librealsense stores rotation column-major
        return StereoCalib(Intrinsics.from_rs(ir1.get_intrinsics()), float(baseline),
                           R.tolist(), list(ext.translation))

    def read_stereo(self):
        """Return a StereoFrame (all images from one capture), or None. Needs ir_streams."""
        frames = self.pipeline.wait_for_frames()
        ir_left, ir_right = frames.get_infrared_frame(1), frames.get_infrared_frame(2)
        depth_raw = frames.get_depth_frame()
        aligned = self.align.process(frames)
        depth, color = aligned.get_depth_frame(), aligned.get_color_frame()
        if not all([ir_left, ir_right, depth_raw, depth, color]):
            return None
        return StereoFrame(
            color=np.asanyarray(color.get_data()).copy(),
            depth=np.asanyarray(depth.get_data()).copy(),
            depth_raw=np.asanyarray(depth_raw.get_data()).copy(),
            ir_left=np.asanyarray(ir_left.get_data()).copy(),
            ir_right=np.asanyarray(ir_right.get_data()).copy(),
        )

    def stop(self):
        self.pipeline.stop()
