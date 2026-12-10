"""High-bitrate, 60 FPS, zero-buffer WebRTC tuning for aiortc video tracks."""

from __future__ import annotations

import copy
import fractions
import os
from typing import Any

import av

_TUNING_APPLIED = False


def apply_high_fps_webrtc_tuning() -> None:
    """Configure aiortc H264/VP8 encoders, codec preference, and unbuffered video relay.

    Idempotent: safe to call on every Streamlit script rerun.
    """
    global _TUNING_APPLIED
    if _TUNING_APPLIED:
        return

    try:
        _apply_tuning_impl()
    except Exception:
        # Never block app startup if an upstream aiortc minor update changes internals
        pass
    _TUNING_APPLIED = True


def _apply_tuning_impl() -> None:
    import aiortc.codecs as codecs_pkg
    import aiortc.codecs.h264 as h264_mod
    import aiortc.codecs.vpx as vpx_mod
    import aiortc.contrib.media as media_mod
    import aiortc.rtcpeerconnection as pc_mod

    cpu_threads = min(8, max(4, os.cpu_count() or 4))

    # --- 1. Unbuffered MediaRelay for video so slow frames never accumulate lag ---
    orig_subscribe = media_mod.MediaRelay.subscribe

    def _low_latency_subscribe(
        self: Any, track: Any, buffered: bool = True
    ) -> Any:
        use_buffer = False if getattr(track, "kind", "") == "video" else buffered
        return orig_subscribe(self, track, buffered=use_buffer)

    media_mod.MediaRelay.subscribe = _low_latency_subscribe  # type: ignore[method-assign]

    # --- 2. Tune H.264 encoder (fastest path: 200+ FPS @ 1080p, 80 FPS @ 4K) ---
    h264_mod.DEFAULT_BITRATE = 12_000_000
    h264_mod.MIN_BITRATE = 4_000_000
    h264_mod.MAX_BITRATE = 35_000_000
    h264_mod.MAX_FRAME_RATE = 60

    orig_h264_init = h264_mod.H264Encoder.__init__

    def _tuned_h264_init(self: Any) -> None:
        orig_h264_init(self)
        self.target_bitrate = h264_mod.DEFAULT_BITRATE

    def _tuned_h264_encode_frame(self: Any, frame: av.VideoFrame, force_keyframe: bool):
        if self.codec and (
            frame.width != self.codec.width
            or frame.height != self.codec.height
            or abs(self.target_bitrate - self.codec.bit_rate) / self.codec.bit_rate > 0.1
        ):
            self.buffer_data = b""
            self.buffer_pts = None
            self.codec = None

        if force_keyframe:
            frame.pict_type = av.video.frame.PictureType.I
        else:
            frame.pict_type = av.video.frame.PictureType.NONE

        if self.codec is None:
            self.codec = av.CodecContext.create("libx264", "w")
            self.codec.width = frame.width
            self.codec.height = frame.height
            self.codec.bit_rate = self.target_bitrate
            self.codec.pix_fmt = "yuv420p"
            self.codec.thread_count = cpu_threads
            self.codec.framerate = fractions.Fraction(60, 1)
            self.codec.time_base = fractions.Fraction(1, 60)
            self.codec.options = {
                "preset": "ultrafast",
                "tune": "zerolatency",
                "level": "51",
            }
            self.codec.profile = "Baseline"

        data_to_send = b""
        for package in self.codec.encode(frame):
            data_to_send += bytes(package)

        if data_to_send:
            yield from self._split_bitstream(data_to_send)

    h264_mod.H264Encoder.__init__ = _tuned_h264_init  # type: ignore[method-assign]
    h264_mod.H264Encoder._encode_frame = _tuned_h264_encode_frame  # type: ignore[method-assign]

    # --- 3. Tune VP8 fallback encoder (high bitrate + fastest realtime preset) ---
    vpx_mod.DEFAULT_BITRATE = 10_000_000
    vpx_mod.MIN_BITRATE = 3_000_000
    vpx_mod.MAX_BITRATE = 25_000_000
    vpx_mod.MAX_FRAME_RATE = 60
    vpx_mod.number_of_threads = lambda _pixels, _cpus: cpu_threads

    orig_vpx_init = vpx_mod.Vp8Encoder.__init__

    def _tuned_vpx_init(self: Any) -> None:
        orig_vpx_init(self)
        self.target_bitrate = vpx_mod.DEFAULT_BITRATE

    def _fast_vpx_encode(
        self: Any, frame: av.Frame, force_keyframe: bool = False
    ) -> tuple[list[bytes], int]:
        assert isinstance(frame, av.VideoFrame)
        if frame.format.name != "yuv420p":
            frame = frame.reformat(format="yuv420p")

        if self.codec and (
            frame.width != self.codec.width
            or frame.height != self.codec.height
            or abs(self.target_bitrate - self.codec.bit_rate) / self.codec.bit_rate > 0.1
        ):
            self.codec = None

        if force_keyframe:
            frame.pict_type = av.video.frame.PictureType.I

        if self.codec is None:
            self.codec = av.CodecContext.create("libvpx", "w")
            self.codec.width = frame.width
            self.codec.height = frame.height
            self.codec.bit_rate = self.target_bitrate
            self.codec.pix_fmt = "yuv420p"
            self.codec.gop_size = 3000
            self.codec.qmin = 2
            self.codec.qmax = 32
            self.codec.options = {
                "bufsize": str(self.target_bitrate),
                "cpu-used": "-12",
                "deadline": "realtime",
                "lag-in-frames": "0",
                "minrate": str(self.target_bitrate),
                "maxrate": str(self.target_bitrate),
                "overshoot-pct": "15",
                "partitions": "0",
                "static-thresh": "1",
                "undershoot-pct": "100",
            }
            self.codec.thread_count = cpu_threads

        data_to_send = b""
        for package in self.codec.encode(frame):
            data_to_send += bytes(package)

        payloads = self._packetize(data_to_send, self.picture_id)
        timestamp = vpx_mod.convert_timebase(
            frame.pts, frame.time_base, vpx_mod.VIDEO_TIME_BASE
        )
        self.picture_id = (self.picture_id + 1) % (1 << 15)
        return payloads, timestamp

    vpx_mod.Vp8Encoder.__init__ = _tuned_vpx_init  # type: ignore[method-assign]
    vpx_mod.Vp8Encoder.encode = _fast_vpx_encode  # type: ignore[method-assign]

    # --- 4. Prefer H.264 over VP8 in both CODECS list and SDP common-codec negotiation ---
    video_codecs = codecs_pkg.CODECS.get("video", [])
    h264_group: list[Any] = []
    other_group: list[Any] = []
    h264_pts = {c.payloadType for c in video_codecs if c.name.upper() == "H264"}
    for c in video_codecs:
        apt = c.parameters.get("apt") if hasattr(c, "parameters") else None
        if c.name.upper() == "H264" or (c.name.lower() == "rtx" and apt in h264_pts):
            h264_group.append(c)
        else:
            other_group.append(c)
    if h264_group:
        codecs_pkg.CODECS["video"] = h264_group + other_group

    orig_find_common = pc_mod.find_common_codecs

    def _prefer_local_video_codecs(
        local_codecs: list[Any], remote_codecs: list[Any]
    ) -> list[Any]:
        common = orig_find_common(local_codecs, remote_codecs)
        is_video = any(
            getattr(c, "mimeType", "").lower().startswith("video/") for c in common
        )
        if not is_video:
            return common

        # Reorder matched video codecs so H264 (and its RTX) precedes VP8
        h264_matched: list[Any] = []
        rest_matched: list[Any] = []
        h264_matched_pts = {
            c.payloadType for c in common if c.name.upper() == "H264"
        }
        for c in common:
            apt = c.parameters.get("apt") if hasattr(c, "parameters") else None
            if c.name.upper() == "H264" or (
                c.name.lower() == "rtx" and apt in h264_matched_pts
            ):
                h264_matched.append(copy.deepcopy(c))
            else:
                rest_matched.append(copy.deepcopy(c))
        return h264_matched + rest_matched

    pc_mod.find_common_codecs = _prefer_local_video_codecs  # type: ignore[assignment]
