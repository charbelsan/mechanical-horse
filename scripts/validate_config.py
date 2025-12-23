#!/usr/bin/env python3
"""Validate MechanicalHorse joint configuration without Isaac Lab."""

from __future__ import annotations

import math

from horse_lab.robots import JOINT_NAMES, JOINT_LIMITS, get_default_joint_positions


def main() -> int:
    if len(JOINT_NAMES) != 18:
        print(f"[ERROR] Expected 18 joints, got {len(JOINT_NAMES)}")
        return 1

    defaults = get_default_joint_positions()
    for name in JOINT_NAMES:
        if name not in JOINT_LIMITS:
            print(f"[ERROR] Missing joint limits for {name}")
            return 1
        if name not in defaults:
            print(f"[ERROR] Missing default position for {name}")
            return 1

        low_deg, high_deg = JOINT_LIMITS[name]
        low = math.radians(low_deg)
        high = math.radians(high_deg)
        value = defaults[name]
        if not (low <= value <= high):
            print(f"[WARN] Default for {name} is outside limits: {value:.3f} not in [{low:.3f}, {high:.3f}]")

    print("[OK] Joint configuration looks consistent.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
