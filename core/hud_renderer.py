#!/usr/bin/env python3
"""
Futuristic Biometric Vision HUD Renderer (OpenCV)
Renders sleek glassmorphic badges, corner-bracket reticles, 106-point cyan mesh,
3D orientation vectors, and telemetry headers for Server Streams, Snapshots & CLI modes.
"""

import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


# BGR Color Palette (Cyber-Biometric)
COLOR_KNOWN = (160, 245, 65)      # Emerald/Neon Mint (BGR)
COLOR_UNKNOWN = (95, 90, 255)     # Coral Crimson (BGR)
COLOR_SPOOF = (45, 165, 255)      # Amber Warning (BGR)
COLOR_VERIFY = (250, 210, 75)     # Sky Cyan (BGR)
COLOR_CYAN = (245, 225, 60)       # Biometric Mesh Cyan (BGR)
COLOR_PANEL_BG = (24, 20, 16)     # Deep Obsidian


def _draw_alpha_rect(
    img: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int],
    alpha: float = 0.72,
) -> None:
    h, w = img.shape[:2]
    x1, y1 = max(0, pt1[0]), max(0, pt1[1])
    x2, y2 = min(w, pt2[0]), min(h, pt2[1])
    if x2 <= x1 or y2 <= y1:
        return
    sub = img[y1:y2, x1:x2]
    rect = np.full_like(sub, color)
    cv2.addWeighted(rect, alpha, sub, 1.0 - alpha, 0, sub)


def _draw_corner_reticle(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: Tuple[int, int, int],
    thickness: int = 2,
) -> None:
    w = x2 - x1
    h = y2 - y1
    arm = max(14, int(min(w, h) * 0.20))

    # Subtle outer frame
    overlay = img.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.26, img, 0.74, 0, img)

    # Crisp corner brackets
    corners = [
        ((x1, y1), (x1 + arm, y1), (x1, y1 + arm)),
        ((x2, y1), (x2 - arm, y1), (x2, y1 + arm)),
        ((x1, y2), (x1 + arm, y2), (x1, y2 - arm)),
        ((x2, y2), (x2 - arm, y2), (x2, y2 - arm)),
    ]
    for c, h_pt, v_pt in corners:
        cv2.line(img, c, h_pt, color, thickness + 1, cv2.LINE_AA)
        cv2.line(img, c, v_pt, color, thickness + 1, cv2.LINE_AA)


def _draw_3d_pose_axes(
    img: np.ndarray,
    origin: Tuple[int, int],
    yaw_deg: float,
    pitch_deg: float,
    roll_deg: float,
    size: float = 42.0,
) -> None:
    pitch = math.radians(pitch_deg)
    yaw = math.radians(-yaw_deg)
    roll = math.radians(roll_deg)

    cx, cy = origin
    # X-Axis (Red-Pink)
    x1 = size * (math.cos(yaw) * math.cos(roll)) + cx
    y1 = size * (math.cos(pitch) * math.sin(roll) + math.cos(roll) * math.sin(pitch) * math.sin(yaw)) + cy
    # Y-Axis (Green)
    x2 = size * (-math.cos(yaw) * math.sin(roll)) + cx
    y2 = size * (math.cos(pitch) * math.cos(roll) - math.sin(pitch) * math.sin(yaw) * math.sin(roll)) + cy
    # Z-Axis (Cyan - Nose gaze vector)
    x3 = size * (math.sin(yaw)) + cx
    y3 = size * (-math.cos(yaw) * math.sin(pitch)) + cy

    cv2.line(img, (cx, cy), (int(x1), int(y1)), (90, 90, 255), 2, cv2.LINE_AA)
    cv2.line(img, (cx, cy), (int(x2), int(y2)), (110, 240, 90), 2, cv2.LINE_AA)
    cv2.arrowedLine(img, (cx, cy), (int(x3), int(y3)), COLOR_CYAN, 2, cv2.LINE_AA, tipLength=0.25)


def render_biometric_hud(
    frame: np.ndarray,
    detections: List[Dict[str, Any]],
    telemetry: Optional[Dict[str, Any]] = None,
    hud_style: str = "cyber",  # "cyber", "minimal", "mesh"
    show_header: bool = True,
) -> np.ndarray:
    """Render modern biometric overlays onto a BGR OpenCV frame."""
    out = frame.copy()
    h, w = out.shape[:2]

    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
        is_known = det.get("is_known", False)
        liveness_label = det.get("liveness", "LIVE")

        if liveness_label == "FAKE":
            accent = COLOR_SPOOF
        elif liveness_label == "VERIFYING":
            accent = COLOR_VERIFY
        elif is_known:
            accent = COLOR_KNOWN
        else:
            accent = COLOR_UNKNOWN

        # 1. Optional 106-landmark mesh dots
        if hud_style == "mesh" and det.get("landmarks_106"):
            for lx, ly in det["landmarks_106"]:
                cv2.circle(out, (int(lx), int(ly)), 1, COLOR_CYAN, -1, cv2.LINE_AA)
        elif hud_style in ("cyber", "mesh") and det.get("kps5"):
            for kx, ky in det["kps5"]:
                cv2.circle(out, (int(kx), int(ky)), 2, COLOR_CYAN, -1, cv2.LINE_AA)

        # 2. Target Reticle
        _draw_corner_reticle(out, x1, y1, x2, y2, accent, thickness=2)

        # 3. 3D Nose Pose Axis in cyber/mesh mode
        if hud_style in ("cyber", "mesh"):
            kps5 = det.get("kps5")
            nose_pt = (int(kps5[2][0]), int(kps5[2][1])) if (kps5 and len(kps5) >= 3) else ((x1 + x2) // 2, (y1 + y2) // 2)
            axis_len = max(28.0, min(55.0, (x2 - x1) * 0.28))
            _draw_3d_pose_axes(
                out,
                nose_pt,
                float(det.get("yaw", 0.0)),
                float(det.get("pitch", 0.0)),
                float(det.get("roll", 0.0)),
                size=axis_len,
            )

        # 4. Top Identity & Confidence Glass Pill
        name = det.get("name", "Unknown")
        sim_pct = int(round(float(det.get("similarity", 0.0)) * 100))
        title_txt = f"{name}  {sim_pct}%" if is_known else f"UNKNOWN  ({sim_pct}%)"
        sub_parts = [f"{liveness_label} {int(round(float(det.get('liveness_score', 0.8)) * 100))}%"]
        pose_lbl = det.get("pose", "Straight")
        sub_parts.append(f"{pose_lbl}")
        if det.get("gender") and det.get("age"):
            sub_parts.append(f"{det['gender']}·{det['age']}y")
        sub_txt = " | ".join(sub_parts)

        (tw1, th1), _ = cv2.getTextSize(title_txt, cv2.FONT_HERSHEY_DUPLEX, 0.54, 1)
        (tw2, th2), _ = cv2.getTextSize(sub_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        box_w = max(tw1, tw2, x2 - x1) + 18
        box_h = th1 + th2 + 24

        py2 = max(box_h + 4, y1 - 6)
        py1 = py2 - box_h
        px1 = max(4, min(x1, w - box_w - 4))
        px2 = px1 + box_w

        _draw_alpha_rect(out, (px1, py1), (px2, py2), COLOR_PANEL_BG, alpha=0.78)
        cv2.line(out, (px1, py1), (px1 + 3, py2), accent, 3)

        cv2.putText(
            out,
            title_txt,
            (px1 + 10, py1 + th1 + 6),
            cv2.FONT_HERSHEY_DUPLEX,
            0.54,
            accent,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            out,
            sub_txt,
            (px1 + 10, py1 + th1 + th2 + 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (225, 225, 230),
            1,
            cv2.LINE_AA,
        )

        # Similarity thin progress bar at bottom of pill
        bar_w = int((box_w - 16) * min(1.0, max(0.05, float(det.get("similarity", 0.0)))))
        cv2.line(out, (px1 + 8, py2 - 3), (px1 + 8 + bar_w, py2 - 3), accent, 2)

    # 5. Top Telemetry Header Bar
    if show_header and telemetry:
        fps = telemetry.get("fps", 0.0)
        lat = telemetry.get("inference_ms", 0.0)
        accel = telemetry.get("accelerator_short", "CoreML+CPU")
        hdr = f"AURA BIOMETRIC v3.0  |  {fps:.1f} FPS  |  {lat:.1f} ms  |  {accel}  |  Faces: {len(detections)}"
        _draw_alpha_rect(out, (10, 10), (min(w - 10, 540), 40), COLOR_PANEL_BG, alpha=0.72)
        cv2.putText(out, hdr, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (235, 240, 245), 1, cv2.LINE_AA)

    return out
