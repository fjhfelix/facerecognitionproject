#!/usr/bin/env python3
"""
AURA Integrated Biometric System (new version) (Desktop OpenCV Window Mode)
Powered by CoreML/GPU Hybrid Acceleration, 106-Pt Liveness, 3D Pose & Cyber HUD.
"""

import os
import platform
import signal
import sys
import time

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core.engine import AURAEngine
from core.hud_renderer import render_biometric_hud
from utils.camera_helper import open_camera, safe_release_camera

_should_exit = False


def _sig_handler(sig, frame):
    global _should_exit
    _should_exit = True


signal.signal(signal.SIGINT, _sig_handler)


def main():
    global _should_exit
    _should_exit = False

    print("\n" + "=" * 64)
    print("  🚀 AURA INTEGRATED BIOMETRIC VISION SYSTEM (new version, CLI)")
    print("=" * 64)

    eng = AURAEngine()
    print(f"[OK] Accelerator : {eng.models.hw_info['accelerator']}")
    print(f"[OK] Identities  : {len(eng.vault.centroid_names)} ({len(eng.vault.encodings)} vectors)")
    if len(eng.vault.centroid_names) == 0:
        print("[TIP] No enrolled faces yet — system will run in Live Detection + Liveness + 3D Pose mode!")

    cap = open_camera(0, width=640, height=480, fps=30)
    if cap is None:
        print("[ERROR] Could not access webcam. Check camera permissions or run `python app.py` for Web Studio.")
        eng.db.close()
        return

    print("\nControls: [q] Quit  |  [m] Cycle HUD Style (Cyber / 106-Mesh / Minimal)")
    styles = ["cyber", "mesh", "minimal"]
    style_idx = 0

    try:
        while not _should_exit:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            hud_style = styles[style_idx]
            res = eng.process_frame(frame, mirrored_input=False, enable_logging=True, include_mesh=(hud_style == "mesh"))
            vis = render_biometric_hud(frame, res["detections"], res["telemetry"], hud_style=hud_style, show_header=True)
            cv2.imshow("AURA Biometric Vision", vis)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("m"):
                style_idx = (style_idx + 1) % len(styles)
                eng.update_config({"hud_style": styles[style_idx]})
    finally:
        safe_release_camera(cap)
        eng.db.close()
        if platform.system() == "Darwin":
            time.sleep(0.2)
        print("\n[OK] AURA CLI Shutdown cleanly.")


if __name__ == "__main__":
    main()
