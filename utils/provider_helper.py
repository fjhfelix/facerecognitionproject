#!/usr/bin/env python3
"""
Provider Helper - Hybrid Hardware Acceleration (CUDA / CoreML / CPU)
"""

import platform
from typing import Dict, List


def get_optimal_providers(for_dynamic_detector: bool = False) -> List[str]:
    """
    Return optimal ONNX Runtime execution providers.
    - Fixed-shape models (w600k_r50, 2d106det, 1k3d68, genderage) can use
      CoreMLExecutionProvider on Apple Silicon (speed not measured).
    - Dynamic-shape detector (det_10g [1,3,'?','?']) runs safely on CUDA or CPU.
    """
    providers: List[str] = []
    try:
        import onnxruntime as ort
        available = set(ort.get_available_providers())

        if "CUDAExecutionProvider" in available:
            providers.append("CUDAExecutionProvider")

        if not for_dynamic_detector and "CoreMLExecutionProvider" in available:
            providers.append("CoreMLExecutionProvider")

        providers.append("CPUExecutionProvider")
    except Exception:
        providers = ["CPUExecutionProvider"]

    return providers


def get_hardware_summary() -> Dict[str, str]:
    """Return human-readable hardware acceleration info."""
    system = f"{platform.system()} ({platform.machine()})"
    accel = "CPU Execution"
    try:
        import onnxruntime as ort
        avail = set(ort.get_available_providers())
        if "CUDAExecutionProvider" in avail:
            accel = "NVIDIA CUDA GPU"
        elif "CoreMLExecutionProvider" in avail:
            accel = "Apple Silicon CoreML (Neural Engine / GPU) + CPU Hybrid"
    except Exception:
        pass
    return {"os": system, "accelerator": accel}


def check_gpu_support() -> bool:
    try:
        import onnxruntime as ort
        avail = set(ort.get_available_providers())
        return "CUDAExecutionProvider" in avail or "CoreMLExecutionProvider" in avail
    except Exception:
        return False
