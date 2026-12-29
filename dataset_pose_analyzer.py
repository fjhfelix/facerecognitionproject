#!/usr/bin/env python3
"""
Dataset 3D Pose & Quality Intelligence Analyzer (new version)
Fixes the old version's Pitch/Yaw axis swap bug and reports per-person 5-angle coverage.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core.engine import AURAEngine


def main():
    print("\n" + "=" * 64)
    print("  AURA - DATASET 3D POSE & QUALITY INTELLIGENCE")
    print("=" * 64)

    eng = AURAEngine()
    report = eng.analyze_and_clean_dataset(apply_clean=False)

    if not report["people"]:
        print("\n[WARNING] No person folders found in dataset/.")
        eng.db.close()
        return

    for p in report["people"]:
        print(f"\n👤 Identity: {p['person']} ({p['valid_files']}/{p['total_files']} valid images)")
        poses = p["poses"]
        print(
            f"   3D Poses -> Straight: {poses['Straight']} | Left: {poses['Left']} | "
            f"Right: {poses['Right']} | Up: {poses['Up']} | Down: {poses['Down']}"
        )
        if p["diversity_ok"]:
            print("   Status   -> ✅ Excellent multi-angle diversity!")
        else:
            print(f"   Status   -> ⚠️ Capture more angles: {', '.join(p['missing_poses']) or 'More samples needed'}")

    print(f"\n🔍 Total Flagged (Blurry / Dark / Near-Duplicate): {report['flagged_total']}")
    eng.db.close()


if __name__ == "__main__":
    main()
