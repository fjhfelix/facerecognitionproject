#!/usr/bin/env python3
"""
Dataset Quality & Near-Duplicate Cleaner (new version)
Automatically filters blurry, poorly lit, no-face, and near-duplicate (>96.5%) images.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core.engine import AURAEngine


def main():
    print("\n" + "=" * 64)
    print("  AURA - DATASET QUALITY & DUPLICATE CLEANER")
    print("=" * 64)

    eng = AURAEngine()
    report = eng.analyze_and_clean_dataset(apply_clean=True)

    print(f"\n✅ Scanned {len(report['people'])} identities.")
    print(f"🧹 Removed {report['removed_count']} low-quality or duplicate images.")
    for item in report["flagged"][:15]:
        print(f"   - [{item['person']}] {item['filename']}: {item['issue']}")
    print("=" * 64)
    eng.db.close()


if __name__ == "__main__":
    main()
