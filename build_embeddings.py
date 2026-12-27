#!/usr/bin/env python3
"""
Build Face Embeddings v3.0 - CoreML / CUDA / CPU Hybrid Accelerated
Uses AURAEngine to extract 512-D ArcFace embeddings + Master Centroids (~14x faster on Apple Silicon).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core.engine import AURAEngine


def main():
    print("\n" + "=" * 64)
    print("  AURA v3.0 - BUILDING 512-D FACE EMBEDDINGS & CENTROIDS")
    print("=" * 64)

    eng = AURAEngine()
    print(f"[INFO] Hardware Accelerator: {eng.models.hw_info['accelerator']}")

    def on_progress(pct: int, msg: str):
        print(f"  [{pct:3d}%] {msg:<48}", end="\r", flush=True)

    summary = eng.rebuild_all_embeddings(progress_cb=on_progress)
    print()

    if not summary.get("ok"):
        print(f"\n[ERROR] {summary.get('error', 'Failed to build embeddings')}")
        return

    print("\n" + "=" * 64)
    print("  ✅ EMBEDDING INDEXING COMPLETE")
    print("=" * 64)
    print(f"  👥 Registered Identities : {summary['persons']}")
    print(f"  🎯 512-D Face Vectors    : {summary['vectors']} / {summary['total_images']} ({summary['success_rate']}%)")
    print(f"  ⚡ Elapsed Time          : {summary['elapsed_sec']}s")
    print(f"  📁 Saved Vault           : {eng.vault.embedding_path}")
    print("=" * 64)
    eng.db.close()


if __name__ == "__main__":
    main()
