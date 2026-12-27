#!/usr/bin/env python3
"""
AURA Biometric Vision Studio - Next-Gen Web Application Server (v3.0)
- Zero-crash startup (works immediately even before any faces are enrolled!)
- Dual Camera Support: Browser WebRTC 60fps Canvas HUD + Server OpenCV MJPEG Stream
- Interactive FaceID Guided Enrollment & Batch Photo Upload (Hot-Reloaded)
- Active eKYC Liveness Challenge, Dataset Intelligence, 1:N & 1:1 Image Studio
- Full Analytics, Proctoring Alerts, Face Snapshots & CSV Export
"""

import base64
import os
import sys
import threading
import time
from typing import Optional

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request
from flask_cors import CORS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.engine import AURAEngine

app = Flask(__name__)
CORS(app)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024  # 32 MB upload limit

# Singleton lazy/eager engine holder
_engine: Optional[AURAEngine] = None
_engine_lock = threading.Lock()


def get_engine() -> AURAEngine:
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                base_dir = os.path.dirname(os.path.abspath(__file__))
                _engine = AURAEngine(
                    dataset_dir=os.path.join(base_dir, "dataset"),
                    models_dir=os.path.join(base_dir, "models"),
                    log_dir=os.path.join(base_dir, "logs"),
                )
    return _engine


def decode_uploaded_image(file_key: str = "frame", json_key: str = "image") -> Optional[np.ndarray]:
    """Decode BGR image from raw binary body, multipart file upload, or base64 JSON."""
    raw_bytes: Optional[bytes] = None

    if file_key in request.files:
        raw_bytes = request.files[file_key].read()
    elif request.content_type and (
        "image/jpeg" in request.content_type
        or "image/png" in request.content_type
        or "application/octet-stream" in request.content_type
    ):
        raw_bytes = request.get_data()
    elif request.is_json:
        payload = request.get_json(silent=True) or {}
        b64_str = payload.get(json_key, "")
        if b64_str:
            if "," in b64_str:
                b64_str = b64_str.split(",", 1)[1]
            raw_bytes = base64.b64decode(b64_str)

    if not raw_bytes:
        return None

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


# ========= SPA ROUTES (Unified App + Backward-Compatible Deep Links) =========

@app.route("/")
def index():
    return render_template("index.html", initial_tab="live")


@app.route("/integrated")
def integrated():
    get_engine().update_config({"active_mode": "integrated"})
    return render_template("index.html", initial_tab="live")


@app.route("/recognition")
def recognition():
    get_engine().update_config({"active_mode": "recognition"})
    return render_template("index.html", initial_tab="live")


@app.route("/liveness")
def liveness():
    return render_template("index.html", initial_tab="challenge")


@app.route("/pose")
def pose():
    get_engine().update_config({"active_mode": "pose"})
    return render_template("index.html", initial_tab="live")


@app.route("/collect")
def collect_images():
    return render_template("index.html", initial_tab="enroll")


@app.route("/clean")
@app.route("/analyze")
@app.route("/build")
def dataset_routes():
    return render_template("index.html", initial_tab="dataset")


# ========= REAL-TIME VISION ENDPOINTS =========

@app.route("/api/frame", methods=["POST"])
def api_process_frame():
    """Low-latency WebRTC browser camera inference endpoint."""
    eng = get_engine()
    img = decode_uploaded_image(file_key="frame", json_key="image")
    if img is None:
        return jsonify({"ok": False, "error": "Invalid image payload"}), 400

    include_mesh = request.args.get("mesh", "0") == "1"
    mirrored = request.args.get("mirrored", "0") == "1"
    log_enabled = request.args.get("log", "1") != "0"

    res = eng.process_frame(
        img,
        mirrored_input=mirrored,
        enable_logging=log_enabled,
        include_mesh=include_mesh,
    )
    res["ok"] = True
    return jsonify(res)


def _generate_mjpeg():
    eng = get_engine()
    while True:
        frame_bytes = eng.get_server_mjpeg_frame()
        if frame_bytes is None:
            time.sleep(0.05)
            continue
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
        )


@app.route("/video_feed")
def video_feed():
    """Server-side OpenCV MJPEG stream with rendered Cyber-Biometric HUD."""
    return Response(_generate_mjpeg(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/camera/release", methods=["POST"])
def api_release_server_camera():
    get_engine().release_server_camera()
    return jsonify({"ok": True})


# ========= SYSTEM & LIVE CONFIGURATION =========

@app.route("/api/system", methods=["GET"])
def api_system_info():
    eng = get_engine()
    return jsonify({
        "ok": True,
        "version": "3.0.0",
        "hardware": eng.models.hw_info,
        "accelerator_short": eng.models.accelerator_short,
        "config": eng.config,
        "telemetry": eng._latest_telemetry,
        "enrolled_count": len(eng.vault.centroid_names),
        "vector_count": int(len(eng.vault.encodings)),
        "challenge": eng.challenge.get_state(),
        "build_status": eng.build_status,
    })


@app.route("/api/config", methods=["POST"])
def api_update_config():
    eng = get_engine()
    data = request.get_json(silent=True) or {}
    updated = eng.update_config(data)
    return jsonify({"ok": True, "config": updated})


@app.route("/health")
def health():
    eng = get_engine()
    return jsonify({
        "status": "running",
        "version": "3.0.0",
        "accelerator": eng.models.accelerator_short,
        "model_loaded": True,
        "identities_count": len(eng.vault.centroid_names),
        "embeddings_count": int(len(eng.vault.encodings)),
    })


# ========= ACTIVE eKYC LIVENESS CHALLENGE =========

@app.route("/api/challenge/start", methods=["POST"])
def api_challenge_start():
    eng = get_engine()
    body = request.get_json(silent=True) or {}
    steps = int(body.get("steps", 3))
    state = eng.challenge.start(num_steps=max(2, min(5, steps)))
    return jsonify({"ok": True, "challenge": state})


@app.route("/api/challenge/stop", methods=["POST"])
def api_challenge_stop():
    state = get_engine().challenge.stop()
    return jsonify({"ok": True, "challenge": state})


@app.route("/api/challenge/state", methods=["GET"])
def api_challenge_state():
    return jsonify({"ok": True, "challenge": get_engine().challenge.get_state()})


# ========= IDENTITY VAULT & LIVE FACEID ENROLLMENT =========

@app.route("/api/identities", methods=["GET"])
def api_list_identities():
    eng = get_engine()
    items = eng.vault.list_identities()
    return jsonify({
        "ok": True,
        "identities": items,
        "total_identities": len(items),
        "total_vectors": int(len(eng.vault.encodings)),
    })


@app.route("/api/identities/<person_name>", methods=["DELETE"])
def api_delete_identity(person_name: str):
    ok = get_engine().vault.delete_identity(person_name)
    return jsonify({"ok": ok})


@app.route("/api/identities/<person_name>", methods=["PATCH"])
def api_rename_identity(person_name: str):
    body = request.get_json(silent=True) or {}
    new_name = str(body.get("new_name", "")).strip()
    ok = get_engine().vault.rename_identity(person_name, new_name)
    if not ok:
        return jsonify({"ok": False, "error": "Could not rename identity (invalid or duplicate name)"}), 400
    return jsonify({"ok": True, "new_name": new_name})


@app.route("/api/enroll/frame", methods=["POST"])
def api_enroll_frame():
    """Capture & index a single live frame during FaceID guided enrollment."""
    eng = get_engine()
    person_name = request.form.get("name") or request.args.get("name") or ""
    target_pose = request.form.get("target_pose") or request.args.get("target_pose") or "Any"
    mirrored = (request.form.get("mirrored") or request.args.get("mirrored") or "0") == "1"

    if request.is_json:
        body = request.get_json(silent=True) or {}
        person_name = body.get("name", person_name)
        target_pose = body.get("target_pose", target_pose)
        mirrored = bool(body.get("mirrored", mirrored))

    img = decode_uploaded_image(file_key="frame", json_key="image")
    if img is None:
        return jsonify({"ok": False, "reason": "No valid image received"}), 400

    res = eng.enroll_single_frame(
        person_name=person_name,
        frame=img,
        target_pose=target_pose,
        mirrored_input=mirrored,
    )
    return jsonify(res)


@app.route("/api/enroll/upload", methods=["POST"])
def api_enroll_upload():
    """Batch enroll uploaded photos for a person and immediately index embeddings."""
    eng = get_engine()
    person_name = (request.form.get("name") or "").strip()
    if not person_name:
        return jsonify({"ok": False, "error": "Person name is required"}), 400

    files = request.files.getlist("photos")
    if not files:
        return jsonify({"ok": False, "error": "No photos uploaded"}), 400

    enrolled = 0
    rejected = []
    thumbnails = []

    for f in files:
        raw = f.read()
        if not raw:
            continue
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            rejected.append({"file": f.filename, "reason": "Invalid image format"})
            continue

        res = eng.enroll_single_frame(person_name=person_name, frame=img, target_pose="Any")
        if res.get("ok"):
            enrolled += 1
            if len(thumbnails) < 8 and res.get("thumbnail"):
                thumbnails.append(res["thumbnail"])
        else:
            rejected.append({"file": f.filename, "reason": res.get("reason", "Failed quality check")})

    return jsonify({
        "ok": enrolled > 0,
        "person": person_name,
        "enrolled_count": enrolled,
        "rejected_count": len(rejected),
        "rejected": rejected[:15],
        "thumbnails": thumbnails,
    })


@app.route("/api/embeddings/rebuild", methods=["POST"])
def api_rebuild_embeddings():
    eng = get_engine()
    if eng.build_status.get("running"):
        return jsonify({"ok": True, "already_running": True, "status": eng.build_status})

    summary = eng.rebuild_all_embeddings()
    return jsonify(summary)


@app.route("/api/embeddings/status", methods=["GET"])
def api_embeddings_status():
    return jsonify({"ok": True, "status": get_engine().build_status})


@app.route("/api/dataset/analyze", methods=["POST"])
def api_dataset_analyze():
    eng = get_engine()
    body = request.get_json(silent=True) or {}
    apply_clean = bool(body.get("apply_clean", False))
    report = eng.analyze_and_clean_dataset(apply_clean=apply_clean)
    report["ok"] = True
    return jsonify(report)


# ========= AI IMAGE STUDIO (1:N INSPECTOR & 1:1 VERIFICATION) =========

@app.route("/api/studio/inspect", methods=["POST"])
def api_studio_inspect():
    eng = get_engine()
    img = decode_uploaded_image(file_key="photo", json_key="image")
    if img is None:
        return jsonify({"ok": False, "error": "Please upload a valid image"}), 400
    return jsonify(eng.inspect_photo(img))


@app.route("/api/studio/compare", methods=["POST"])
def api_studio_compare():
    eng = get_engine()
    if "photo_a" not in request.files or "photo_b" not in request.files:
        return jsonify({"ok": False, "error": "Please upload both Image A and Image B"}), 400

    raw_a = request.files["photo_a"].read()
    raw_b = request.files["photo_b"].read()
    img_a = cv2.imdecode(np.frombuffer(raw_a, dtype=np.uint8), cv2.IMREAD_COLOR) if raw_a else None
    img_b = cv2.imdecode(np.frombuffer(raw_b, dtype=np.uint8), cv2.IMREAD_COLOR) if raw_b else None
    if img_a is None or img_b is None:
        return jsonify({"ok": False, "error": "Could not decode one or both uploaded images"}), 400

    return jsonify(eng.compare_two_faces(img_a, img_b))


# ========= ANALYTICS, AUDIT LOGS & EXPORT =========

@app.route("/stats")
@app.route("/api/analytics")
def api_analytics():
    eng = get_engine()
    limit = int(request.args.get("limit", 25))
    return jsonify(eng.db.get_dashboard_stats(limit=limit))


@app.route("/stats/rotations")
def stats_rotations():
    """Backward-compatible Left/Right head rotation endpoint."""
    eng = get_engine()
    left_logs = eng.db.query_logs(pose="Left", limit=10)["items"]
    right_logs = eng.db.query_logs(pose="Right", limit=10)["items"]
    combined = sorted(left_logs + right_logs, key=lambda r: r["id"], reverse=True)[:10]
    return jsonify({
        "total_rotations": len(left_logs) + len(right_logs),
        "unique_persons": len({r["name"] for r in combined if r["name"] != "Unknown"}),
        "rotation_logs": [[r["timestamp"], r["name"], r["similarity"], r["pose"]] for r in combined],
    })


@app.route("/api/logs", methods=["GET"])
def api_query_logs():
    eng = get_engine()
    res = eng.db.query_logs(
        search=request.args.get("search", ""),
        liveness=request.args.get("liveness", ""),
        pose=request.args.get("pose", ""),
        event_type=request.args.get("event_type", ""),
        limit=min(250, int(request.args.get("limit", 80))),
        offset=int(request.args.get("offset", 0)),
    )
    res["ok"] = True
    return jsonify(res)


@app.route("/api/logs/export.csv", methods=["GET"])
def api_export_csv():
    csv_data = get_engine().db.export_csv_string()
    return Response(
        csv_data,
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=aura_biometric_logs.csv"},
    )


@app.route("/api/logs/clear", methods=["POST"])
def api_clear_logs():
    get_engine().db.clear_logs()
    return jsonify({"ok": True})


# ========= ENTRYPOINT =========

if __name__ == "__main__":
    PORT = int(os.environ.get("PORT", 8080))
    print("\n" + "=" * 64)
    print("  AURA BIOMETRIC VISION STUDIO v3.0")
    print("  Hybrid CoreML/GPU Accelerated Recognition · 106-Pt Liveness · 3D Pose")
    print("=" * 64)

    eng = get_engine()
    print(f"  [OK] Hardware Accelerator : {eng.models.hw_info['accelerator']}")
    print(f"  [OK] Registered Identities: {len(eng.vault.centroid_names)} ({len(eng.vault.encodings)} vectors)")
    print(f"  [OK] Web Studio URL       : http://localhost:{PORT}")
    print("=" * 64 + "\n")

    app.run(host="0.0.0.0", port=PORT, debug=False, threaded=True)
