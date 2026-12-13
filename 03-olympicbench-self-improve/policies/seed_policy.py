"""Seed controller for OlympicBench `long_jump`: a standing broad jump driven by four key poses.

This is round 0 of the self-improvement loop. The loop shows this whole file to the LLM, which returns a new
version of it. Keep the class name `SubmittedPolicy`: the evaluator loads `policy.py:SubmittedPolicy`.

The pose values start from OlympicBench's own naive baseline (Apache-2.0), rewritten with named constants
so they are easy to change. Joint targets are in radians; times are seconds since the attempt started.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper

# Phase durations (s): stand -> crouch (blend), crouch -> lean (blend), push (hold), then land (hold).
T_CROUCH = 0.325
T_LEAN = 0.326
T_PUSH = 0.235

# Each pose lists only the joints that differ from the previous pose; the left and right sides are mirrored.
CROUCH = {
    "hip_pitch": -1.107, "knee": 1.288, "ankle_pitch": -0.794,
    "shoulder_pitch": 1.260, "elbow": 0.20, "waist_pitch": 0.386,
}
LEAN = {"hip_pitch": -1.200, "knee": 1.774, "ankle_pitch": -0.582}
PUSH = {
    "hip_pitch": 1.000, "knee": 0.084, "ankle_pitch": 0.474,
    "shoulder_pitch": -1.167, "elbow": -0.30, "waist_pitch": -0.378,
}
LAND = {
    "hip_pitch": -1.462, "knee": 0.161, "ankle_pitch": -0.30,
    "shoulder_pitch": -1.40, "elbow": 0.10, "waist_pitch": 0.520,
}


def _joint_targets(pose: dict[str, float]) -> dict[str, float]:
    """Expand mirrored names (`knee`) into actuator names (`left_knee_joint`, `right_knee_joint`)."""
    out: dict[str, float] = {}
    for name, value in pose.items():
        if name.startswith("waist_"):
            out[f"{name}_joint"] = value
        else:
            out[f"left_{name}_joint"] = value
            out[f"right_{name}_joint"] = value
    return out


class SubmittedPolicy(AthletePolicy):
    name = "long_jump_seed"

    def __init__(self) -> None:
        self.helper: G1StandingHelper | None = None
        self.poses: dict[str, np.ndarray] = {}

    def reset(self, meta: dict[str, Any]) -> None:
        self.helper = G1StandingHelper(meta)
        stand = self.helper.stand_action
        crouch = self.helper.set_joints(stand, _joint_targets(CROUCH))
        lean = self.helper.set_joints(crouch, _joint_targets(LEAN))
        push = self.helper.set_joints(stand, _joint_targets(PUSH))
        land = self.helper.set_joints(stand, _joint_targets(LAND))
        self.poses = {"stand": stand, "crouch": crouch, "lean": lean, "push": push, "land": land}

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert self.helper is not None
        p = self.poses
        t = float(obs["time"][0])
        if t < T_CROUCH:
            return self.helper.blend(p["stand"], p["crouch"], t / T_CROUCH)
        t -= T_CROUCH
        if t < T_LEAN:
            return self.helper.blend(p["crouch"], p["lean"], t / T_LEAN)
        t -= T_LEAN
        if t < T_PUSH:
            return p["push"].copy()
        return p["land"].copy()
