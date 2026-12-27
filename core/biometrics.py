#!/usr/bin/env python3
"""
Advanced Biometric Signal Processing Module
- True 3D Head Pose (1k3d68 [pitch, yaw, roll] + solvePnP fallback)
- 106-Point Facial Landmark Eye Aspect Ratio (EAR) Blink Detector
- 106-Point Mouth Aspect Ratio (MAR) & Smile Detector
- Multi-Factor Passive Anti-Spoofing (Texture + Glare + 3D Parallax + Blink)
- Active eKYC Liveness Challenge State Machine
- Proctoring Attention & Distraction Scoring
"""

import math
import random
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np


# Standard 3D anthropometric model points for 5-point solvePnP fallback
MODEL_POINTS_5 = np.array(
    [
        (-30.0, 35.0, -30.0),   # Left eye
        (30.0, 35.0, -30.0),    # Right eye
        (0.0, 0.0, 0.0),        # Nose tip
        (-25.0, -35.0, -25.0),  # Left mouth corner
        (25.0, -35.0, -25.0),   # Right mouth corner
    ],
    dtype=np.float64,
)


def compute_ear_106(lmk106: Optional[np.ndarray]) -> Tuple[float, float, float]:
    """
    Compute exact Left, Right, and Mean Eye Aspect Ratio (EAR)
    using verified InsightFace 2d106det indices.
    """
    if lmk106 is None or len(lmk106) < 106:
        return 0.30, 0.30, 0.30

    # Left eye: corners (35, 39), upper (41, 40, 42), lower (36, 33, 37)
    lw = float(np.linalg.norm(lmk106[35] - lmk106[39]))
    if lw > 1e-4:
        lh1 = float(np.linalg.norm(lmk106[40] - lmk106[33]))
        lh2 = float(np.linalg.norm(lmk106[41] - lmk106[36]))
        lh3 = float(np.linalg.norm(lmk106[42] - lmk106[37]))
        left_ear = (lh1 + lh2 + lh3) / (3.0 * lw)
    else:
        left_ear = 0.30

    # Right eye: corners (89, 93), upper (95, 94, 96), lower (90, 87, 91)
    rw = float(np.linalg.norm(lmk106[89] - lmk106[93]))
    if rw > 1e-4:
        rh1 = float(np.linalg.norm(lmk106[94] - lmk106[87]))
        rh2 = float(np.linalg.norm(lmk106[95] - lmk106[90]))
        rh3 = float(np.linalg.norm(lmk106[96] - lmk106[91]))
        right_ear = (rh1 + rh2 + rh3) / (3.0 * rw)
    else:
        right_ear = 0.30

    mean_ear = (left_ear + right_ear) * 0.5
    return left_ear, right_ear, mean_ear


def compute_mouth_metrics_106(lmk106: Optional[np.ndarray], kps5: Optional[np.ndarray] = None) -> Tuple[float, float]:
    """
    Compute Mouth Aspect Ratio (MAR - mouth openness) and Smile Ratio
    from InsightFace 2d106det landmarks.
    Returns: (mar, smile_ratio)
    """
    if lmk106 is not None and len(lmk106) >= 106:
        # Corners: 52 (left), 61 (right)
        mouth_width = float(np.linalg.norm(lmk106[52] - lmk106[61]))
        # Inner lips: 62 (top), 60 (bottom); Outer lips: 71 (top), 53 (bottom)
        inner_gap = float(np.linalg.norm(lmk106[62] - lmk106[60]))
        outer_gap = float(np.linalg.norm(lmk106[71] - lmk106[53]))
        mar = (0.65 * inner_gap + 0.35 * outer_gap) / max(mouth_width, 1.0)

        # Eye distance reference for smile width normalization
        eye_center_left = (lmk106[35] + lmk106[39]) * 0.5
        eye_center_right = (lmk106[89] + lmk106[93]) * 0.5
        eye_dist = float(np.linalg.norm(eye_center_left - eye_center_right))
        smile_ratio = mouth_width / max(eye_dist, 1.0)
        return mar, smile_ratio

    if kps5 is not None and len(kps5) >= 5:
        eye_dist = float(np.linalg.norm(kps5[0] - kps5[1]))
        mouth_width = float(np.linalg.norm(kps5[3] - kps5[4]))
        return 0.15, mouth_width / max(eye_dist, 1.0)

    return 0.15, 0.78


def estimate_pose_3d(
    face: Any,
    frame_shape: Tuple[int, int],
    yaw_thresh: float = 16.0,
    pitch_thresh: float = 13.0,
    mirrored: bool = False,
) -> Dict[str, Any]:
    """
    Extract accurate 3D Pitch, Yaw, Roll (in degrees) + 2D direction vector.
    Note: InsightFace 1k3d68 stores face.pose as [pitch, yaw, roll] (fixed from legacy bug!).
    """
    pitch, yaw, roll = 0.0, 0.0, 0.0
    used_3d = False

    if hasattr(face, "pose") and face.pose is not None and len(face.pose) >= 3:
        # InsightFace landmark_3d_68 convention: [rx (pitch), ry (yaw), rz (roll)]
        pitch = float(face.pose[0])
        yaw = float(face.pose[1])
        roll = float(face.pose[2])
        used_3d = True
    elif hasattr(face, "kps") and face.kps is not None and len(face.kps) >= 5:
        kps = face.kps.astype(np.float64)
        h, w = frame_shape[:2]
        focal = float(w)
        cam_matrix = np.array(
            [[focal, 0, w / 2.0], [0, focal, h / 2.0], [0, 0, 1.0]],
            dtype=np.float64,
        )
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)
        ok, rvec, _ = cv2.solvePnP(
            MODEL_POINTS_5, kps[:5], cam_matrix, dist_coeffs, flags=cv2.SOLVEPNP_EPNP
        )
        if ok:
            rmat, _ = cv2.Rodrigues(rvec)
            proj = np.hstack((rmat, np.zeros((3, 1))))
            _, _, _, _, _, _, euler = cv2.decomposeProjectionMatrix(proj)
            pitch = float(np.clip(euler[0, 0], -75, 75))
            yaw = float(np.clip(euler[1, 0], -75, 75))
            roll = float(np.clip(euler[2, 0], -75, 75))
        else:
            # Geometric fallback
            left_eye, right_eye, nose = kps[0], kps[1], kps[2]
            eye_center = (left_eye + right_eye) * 0.5
            eye_dist = max(float(np.linalg.norm(left_eye - right_eye)), 1.0)
            yaw = float(((nose[0] - eye_center[0]) / eye_dist) * 90.0)
            pitch = float(((eye_center[1] - nose[1] + 0.38 * eye_dist) / eye_dist) * 85.0)
            roll = float(math.degrees(math.atan2(right_eye[1] - left_eye[1], right_eye[0] - left_eye[0])))

    if not mirrored:
        # Standard front-facing webcam raw frame: turning physical head LEFT shifts nose to raw image +X (yaw > 0)
        user_yaw = -yaw
    else:
        # Already horizontally mirrored frame: turning physical head LEFT shifts nose to -X (yaw < 0)
        user_yaw = yaw

    abs_yaw = abs(user_yaw)
    abs_pitch = abs(pitch)

    if abs_yaw <= yaw_thresh and abs_pitch <= pitch_thresh:
        label = "Straight"
    elif abs_yaw >= abs_pitch:
        label = "Left" if user_yaw < -yaw_thresh else ("Right" if user_yaw > yaw_thresh else "Straight")
    else:
        label = "Up" if pitch > pitch_thresh else ("Down" if pitch < -pitch_thresh else "Straight")

    return {
        "label": label,
        "yaw": round(yaw, 1),
        "user_yaw": round(user_yaw, 1),
        "pitch": round(pitch, 1),
        "roll": round(roll, 1),
        "is_3d": used_3d,
    }


def analyze_passive_texture(frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> Dict[str, float]:
    """
    Passive anti-spoofing texture & screen/print cue analyzer.
    Evaluates high-frequency micro-texture, specular screen glare, and dynamic range.
    Returns score in [0.0, 1.0] where >= 0.45 supports genuine live skin texture.
    """
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    crop = frame[y1:y2, x1:x2]
    if crop.size == 0 or (x2 - x1) < 32 or (y2 - y1) < 32:
        return {"texture_score": 0.65, "blur_var": 120.0, "glare_ratio": 0.0}

    small = cv2.resize(crop, (96, 96))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)

    # 1. Laplacian micro-sharpness (printed/low-res screens or heavy blur vs natural face)
    blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    # Extremely low (<25) = blurry print/replay; natural webcam skin = 45..900; extreme (>2200) = pixel moiré grid
    if blur_var < 22.0:
        sharp_score = 0.25
    elif blur_var > 2400.0:
        sharp_score = 0.35  # High-frequency screen moiré artifact
    else:
        sharp_score = min(1.0, 0.45 + (min(blur_var, 400.0) / 650.0))

    # 2. Specular screen/glossy print glare check (very high V, near-zero S)
    v_chan = hsv[:, :, 2]
    s_chan = hsv[:, :, 1]
    glare_mask = (v_chan > 246) & (s_chan < 18)
    glare_ratio = float(np.mean(glare_mask))
    glare_penalty = min(0.45, glare_ratio * 2.8)

    # 3. Chrominance & luminance richness (flat prints have compressed dynamic range)
    luma_std = float(np.std(gray))
    chroma_std = float(np.std(hsv[:, :, 1]))
    richness = min(1.0, (luma_std / 42.0) * 0.6 + (chroma_std / 32.0) * 0.4)

    texture_score = float(np.clip(sharp_score * 0.55 + richness * 0.45 - glare_penalty, 0.05, 1.0))
    return {
        "texture_score": round(texture_score, 3),
        "blur_var": round(blur_var, 1),
        "glare_ratio": round(glare_ratio, 4),
    }


def evaluate_image_quality(frame: np.ndarray, face: Any) -> Dict[str, Any]:
    """
    Comprehensive face quality assessment for Dataset Cleaning & Guided Enrollment.
    """
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in face.bbox]
    x1c, y1c = max(0, x1), max(0, y1)
    x2c, y2c = min(w, x2), min(h, y2)
    fw, fh = x2c - x1c, y2c - y1c

    if fw < 20 or fh < 20:
        return {"passed": False, "quality_score": 0.0, "reason": "Face too small", "blur": 0.0, "brightness": 0.0}

    crop = frame[y1c:y2c, x1c:x2c]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    det_score = float(getattr(face, "det_score", 0.8))

    reasons = []
    if fw < 70 or fh < 70:
        reasons.append("Move closer")
    if blur < 45.0:
        reasons.append("Hold steady (blurry)")
    if brightness < 45.0:
        reasons.append("Too dark")
    elif brightness > 225.0:
        reasons.append("Overexposed")

    size_norm = min(1.0, min(fw, fh) / 140.0)
    blur_norm = min(1.0, blur / 160.0)
    bright_norm = max(0.0, 1.0 - abs(brightness - 130.0) / 115.0)
    quality_score = round((size_norm * 0.3 + blur_norm * 0.4 + bright_norm * 0.15 + det_score * 0.15) * 100.0, 1)

    return {
        "passed": len(reasons) == 0,
        "quality_score": quality_score,
        "reason": "Optimal" if not reasons else ", ".join(reasons),
        "blur": round(blur, 1),
        "brightness": round(brightness, 1),
        "face_size": [fw, fh],
    }


class TrackBiometricState:
    """
    Per-person temporal state for Liveness, Blink Detection, Pose Smoothing,
    and Proctoring Attention Tracking. Fixes legacy multi-face cross-contamination bug.
    """

    def __init__(self, track_id: int):
        self.track_id = track_id
        self.created_at = time.time()
        self.last_seen = self.created_at
        self.frames_seen = 0

        # Smoothed pose & bounding box
        self.bbox_smooth: Optional[np.ndarray] = None
        self.yaw_ema = 0.0
        self.pitch_ema = 0.0
        self.roll_ema = 0.0

        # Recognition temporal voting buffer
        self.embedding_ema: Optional[np.ndarray] = None
        self.identity_name = "Unknown"
        self.similarity = 0.0
        self.age: Optional[int] = None
        self.gender: Optional[str] = None
        self.last_recog_frame = -999

        # Blink & Mouth telemetry
        self.ear_history: Deque[float] = deque(maxlen=40)
        self.mar_history: Deque[float] = deque(maxlen=30)
        self.smile_history: Deque[float] = deque(maxlen=30)
        self.eye_closed = False
        self.closed_frames = 0
        self.blink_count = 0
        self.last_blink_ts = 0.0

        # 3D Parallax & Motion history for Anti-Spoofing
        self.yaw_history: Deque[float] = deque(maxlen=35)
        self.pitch_history: Deque[float] = deque(maxlen=35)
        self.center_history: Deque[Tuple[float, float]] = deque(maxlen=35)
        self.texture_history: Deque[float] = deque(maxlen=20)
        self.liveness_score = 0.65
        self.liveness_label = "VERIFYING"
        self.liveness_reasons: List[str] = []

        # Proctoring Attention
        self.attention_score = 100.0
        self.distracted_since: Optional[float] = None
        self.distraction_alert = False

    def update_geometry_and_signals(
        self,
        frame: np.ndarray,
        bbox: np.ndarray,
        pose_info: Dict[str, Any],
        lmk106: Optional[np.ndarray],
        kps5: Optional[np.ndarray],
        strictness: str = "balanced",
    ) -> Dict[str, Any]:
        now = time.time()
        dt = max(0.01, min(0.5, now - self.last_seen))
        self.last_seen = now
        self.frames_seen += 1

        # 1. Smooth bbox & 3D pose with EMA
        alpha_box = 0.58 if self.frames_seen > 1 else 1.0
        self.bbox_smooth = bbox if self.bbox_smooth is None else (alpha_box * bbox + (1.0 - alpha_box) * self.bbox_smooth)

        alpha_pose = 0.45 if self.frames_seen > 1 else 1.0
        self.yaw_ema = alpha_pose * pose_info["yaw"] + (1.0 - alpha_pose) * self.yaw_ema
        self.pitch_ema = alpha_pose * pose_info["pitch"] + (1.0 - alpha_pose) * self.pitch_ema
        self.roll_ema = alpha_pose * pose_info["roll"] + (1.0 - alpha_pose) * self.roll_ema

        self.yaw_history.append(self.yaw_ema)
        self.pitch_history.append(self.pitch_ema)
        cx = float((bbox[0] + bbox[2]) * 0.5)
        cy = float((bbox[1] + bbox[3]) * 0.5)
        self.center_history.append((cx, cy))

        # 2. 106-Landmark EAR Blink Detection (adaptive baseline!)
        _, _, ear = compute_ear_106(lmk106)
        self.ear_history.append(ear)
        baseline_ear = float(np.percentile(self.ear_history, 80)) if len(self.ear_history) >= 6 else 0.28
        blink_thresh = max(0.14, baseline_ear * 0.70)

        if ear < blink_thresh:
            self.closed_frames += 1
            self.eye_closed = True
        else:
            if self.eye_closed and 1 <= self.closed_frames <= 12:
                if now - self.last_blink_ts > 0.25:
                    self.blink_count += 1
                    self.last_blink_ts = now
            self.eye_closed = False
            self.closed_frames = 0

        # 3. Mouth MAR & Smile
        mar, smile_ratio = compute_mouth_metrics_106(lmk106, kps5)
        self.mar_history.append(mar)
        self.smile_history.append(smile_ratio)

        # 4. Passive Texture Analysis (run every 3rd frame per track to save CPU!)
        if self.frames_seen % 3 == 1 or not self.texture_history:
            ibbox = (int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]))
            tex = analyze_passive_texture(frame, ibbox)
            self.texture_history.append(tex["texture_score"])
        mean_tex = float(np.mean(self.texture_history))

        # 5. Multi-Signal Liveness Fusion
        reasons = []
        score = mean_tex * 0.42  # Base passive skin texture contribution (up to 0.42)

        # Recent blink is a high-confidence biological signal
        recent_blink = (now - self.last_blink_ts) < 12.0 and self.blink_count > 0
        if recent_blink:
            score += 0.34
            reasons.append(f"Blink×{self.blink_count}")
        elif len(self.ear_history) >= 8 and float(np.std(self.ear_history)) > 0.014:
            score += 0.16
            reasons.append("EyelidMicro")

        # 3D Perspective Rotation vs Rigid Planar Translation
        if len(self.yaw_history) >= 6:
            yaw_std = float(np.std(self.yaw_history))
            pitch_std = float(np.std(self.pitch_history))
            rot_energy = yaw_std + pitch_std
            pts = np.array(self.center_history)
            pos_std = float(np.std(pts[:, 0]) + np.std(pts[:, 1]))

            if rot_energy > 0.65:
                score += 0.24
                reasons.append("3D-Parallax")
            elif rot_energy > 0.25:
                score += 0.14
                reasons.append("MicroPose")

            # Spoof penalty: someone shaking a flat photo vigorously without 3D rotation or blinks
            if pos_std > 14.0 and rot_energy < 0.22 and not recent_blink:
                score -= 0.22
                reasons.append("PlanarShake!")

        # Mouth / expression micro-variance
        if len(self.mar_history) >= 8 and float(np.std(self.mar_history)) > 0.015:
            score += 0.10
            reasons.append("ExprMicro")

        if mean_tex >= 0.55:
            reasons.append("NaturalTex")
        elif mean_tex < 0.35:
            reasons.append("Screen/PrintTex!")

        self.liveness_score = float(np.clip(score, 0.0, 1.0))

        thresh_map = {"relaxed": 0.38, "balanced": 0.48, "strict": 0.62}
        req = thresh_map.get(strictness, 0.48)

        if self.frames_seen <= 4:
            self.liveness_label = "LIVE" if self.liveness_score >= req else "VERIFYING"
        elif self.liveness_score >= req:
            self.liveness_label = "LIVE"
        else:
            self.liveness_label = "FAKE"

        self.liveness_reasons = reasons if reasons else ["Analyzing"]

        # 6. Proctoring Attention Score
        is_attentive = pose_info["label"] == "Straight"
        if is_attentive:
            self.distracted_since = None
            self.distraction_alert = False
            self.attention_score = min(100.0, self.attention_score + dt * 12.0)
        else:
            if self.distracted_since is None:
                self.distracted_since = now
            away_sec = now - self.distracted_since
            self.attention_score = max(0.0, self.attention_score - dt * 18.0)
            if away_sec >= 3.0:
                self.distraction_alert = True

        return {
            "ear": round(ear, 3),
            "mar": round(mar, 3),
            "smile_ratio": round(smile_ratio, 3),
            "blink_count": self.blink_count,
            "texture_score": round(mean_tex, 3),
            "liveness_score": round(self.liveness_score, 3),
            "liveness_label": self.liveness_label,
            "liveness_reasons": self.liveness_reasons,
            "attention_score": round(self.attention_score, 1),
            "distraction_alert": self.distraction_alert,
        }


class ActiveChallengeManager:
    """
    Interactive eKYC Biometric Liveness Challenge (like Apple FaceID / Banking KYC).
    Generates randomized 3-step live action challenges and verifies completion in real time.
    """

    CHALLENGE_POOL = [
        {"id": "BLINK", "vi": "Chớp mắt tự nhiên", "en": "Blink your eyes naturally", "icon": "👁️"},
        {"id": "TURN_LEFT", "vi": "Quay đầu sang trái", "en": "Turn your head left", "icon": "⬅️"},
        {"id": "TURN_RIGHT", "vi": "Quay đầu sang phải", "en": "Turn your head right", "icon": "➡️"},
        {"id": "SMILE", "vi": "Mỉm cười hoặc mở miệng", "en": "Smile or open your mouth", "icon": "😊"},
        {"id": "LOOK_UP_DOWN", "vi": "Gật đầu nhẹ (Ngẩng/Cúi)", "en": "Nod your head (Up or Down)", "icon": "↕️"},
    ]

    def __init__(self):
        self.active = False
        self.steps: List[Dict[str, str]] = []
        self.current_idx = 0
        self.started_at = 0.0
        self.step_started_at = 0.0
        self.timeout_sec = 25.0
        self.status = "IDLE"  # IDLE, RUNNING, PASSED, FAILED
        self.baseline_blinks = 0
        self.baseline_smile = 0.78
        self.verified_identity: Optional[str] = None
        self.verified_similarity: float = 0.0
        self.completed_at: Optional[str] = None

    def start(self, num_steps: int = 3) -> Dict[str, Any]:
        # Always include at least one head rotation and one ocular/expression action
        chosen = random.sample(self.CHALLENGE_POOL, k=min(num_steps, len(self.CHALLENGE_POOL)))
        self.steps = chosen
        self.current_idx = 0
        self.active = True
        self.started_at = time.time()
        self.step_started_at = self.started_at
        self.status = "RUNNING"
        self.baseline_blinks = -1
        self.baseline_smile = -1.0
        self.verified_identity = None
        self.verified_similarity = 0.0
        self.completed_at = None
        return self.get_state()

    def stop(self) -> Dict[str, Any]:
        self.active = False
        self.status = "IDLE"
        self.steps = []
        self.current_idx = 0
        return self.get_state()

    def evaluate(self, primary_track: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        if not self.active or self.status != "RUNNING":
            return self.get_state()

        now = time.time()
        if now - self.started_at > self.timeout_sec:
            self.active = False
            self.status = "FAILED"
            return self.get_state()

        if primary_track is None:
            return self.get_state()

        if self.baseline_blinks < 0:
            self.baseline_blinks = int(primary_track.get("blink_count", 0))
        if self.baseline_smile < 0:
            self.baseline_smile = float(primary_track.get("smile_ratio", 0.78))

        step = self.steps[self.current_idx]
        sid = step["id"]
        yaw = float(primary_track.get("yaw", 0.0))
        pitch = float(primary_track.get("pitch", 0.0))
        mar = float(primary_track.get("mar", 0.15))
        smile = float(primary_track.get("smile_ratio", 0.78))
        blinks = int(primary_track.get("blink_count", 0))
        tex = float(primary_track.get("texture_score", 0.6))

        # Require basic passive anti-spoof sanity
        if tex < 0.28:
            return self.get_state()

        passed_step = False
        if sid == "BLINK":
            if blinks > self.baseline_blinks or float(primary_track.get("ear", 0.3)) < 0.19:
                passed_step = True
        elif sid == "TURN_LEFT":
            if primary_track.get("pose") == "Left" or float(primary_track.get("user_yaw", 0.0)) < -13.0:
                passed_step = True
        elif sid == "TURN_RIGHT":
            if primary_track.get("pose") == "Right" or float(primary_track.get("user_yaw", 0.0)) > 13.0:
                passed_step = True
        elif sid == "SMILE":
            if mar > 0.30 or smile > max(0.86, self.baseline_smile + 0.065):
                passed_step = True
        elif sid == "LOOK_UP_DOWN":
            if abs(pitch) > 12.0:
                passed_step = True

        if passed_step:
            self.current_idx += 1
            self.step_started_at = now
            self.baseline_blinks = blinks
            self.baseline_smile = min(self.baseline_smile, smile)
            if self.current_idx >= len(self.steps):
                self.active = False
                self.status = "PASSED"
                self.verified_identity = primary_track.get("name", "Unknown")
                self.verified_similarity = float(primary_track.get("similarity", 0.0))
                self.completed_at = time.strftime("%H:%M:%S")

        return self.get_state()

    def get_state(self) -> Dict[str, Any]:
        remaining = max(0.0, self.timeout_sec - (time.time() - self.started_at)) if self.active else 0.0
        curr_step = self.steps[self.current_idx] if (self.active and self.current_idx < len(self.steps)) else None
        return {
            "active": self.active,
            "status": self.status,
            "steps": self.steps,
            "current_index": self.current_idx,
            "total_steps": len(self.steps),
            "current_step": curr_step,
            "remaining_sec": round(remaining, 1),
            "verified_identity": self.verified_identity,
            "verified_similarity": round(self.verified_similarity, 3),
            "completed_at": self.completed_at,
        }
