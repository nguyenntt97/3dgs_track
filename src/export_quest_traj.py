#!/usr/bin/env python3
"""Export the dense (50 Hz hmd_poses.csv) Quest-left camera trajectory in the prepare_dataset.py world.

prepare_dataset.py only keeps a pose per camera frame (~9 Hz). The bundle adjustment needs the pose at arbitrary
times (GoPro frames, rolling-shutter rows, time offsets), so this reuses OpenQuestCapture's own conventions
(Transforms.apply_local_transform -> COLMAP axes -> world_from_colmap) on every headset sample.

Output npz (OpenCV camera axes, metres, prepared world):
  t_ms          (N,)      headset sample unix time
  c2w_left      (N,4,4)   Quest-left camera-to-world at those times
  T_left_right  (4,4)     factory right-in-left extrinsic (camera_characteristics)
Run in the dn-splatter env (needs the quest-3d-reconstruction package).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

OQC = Path.home() / "projects/OpenQuestCapture/OpenQuestCapture"
sys.path.insert(0, str(OQC / "quest-3d-reconstruction" / "scripts"))

from dataio.data_io import DataIO  # noqa: E402
from dataio.helpers.pose_interpolator import PoseInterpolator  # noqa: E402
from models.side import Side  # noqa: E402
from models.transforms import CoordinateSystem, Transforms  # noqa: E402

OPENCV_TO_OPENGL = np.diag([1.0, -1.0, -1.0, 1.0])


def camera_c2w(hmd: Transforms, char) -> np.ndarray:
    t = hmd.apply_local_transform(local_position=char.transl, local_rotation=char.rot_quat)
    t = t.convert_coordinate_system(target_coordinate_system=CoordinateSystem.COLMAP, is_camera=True)
    return t.extrinsics_cw.astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    tf = json.loads((a.prepared / "transforms.json").read_text())
    W = np.asarray(tf["world_from_colmap"])
    data_io = DataIO(project_dir=a.prepared / "work")
    df = PoseInterpolator(pose_csv_path=a.prepared / "work" / "hmd_poses.csv").hmd_pose_df
    t_ms = df["unix_time"].to_numpy(np.float64)
    keep = np.concatenate([[True], np.diff(t_ms) > 0])  # drop duplicate stamps
    df, t_ms = df[keep], t_ms[keep]
    hmd = Transforms(coordinate_system=CoordinateSystem.UNITY,
                     positions=df[["pos_x", "pos_y", "pos_z"]].to_numpy(np.float64),
                     rotations=df[["rot_x", "rot_y", "rot_z", "rot_w"]].to_numpy(np.float64))
    cL = W @ camera_c2w(hmd, data_io.color.load_camera_characteristics(side=Side.LEFT))
    cR = W @ camera_c2w(hmd, data_io.color.load_camera_characteristics(side=Side.RIGHT))
    T_LR = np.linalg.inv(cL) @ cR
    spread = np.abs(T_LR - T_LR[0]).max()
    T_LR = T_LR[0]

    # check: prepare_dataset's per-frame poses must equal this trajectory interpolated at the frame times
    from scipy.spatial.transform import Rotation, Slerp
    slerp = Slerp(t_ms, Rotation.from_matrix(cL[:, :3, :3]))
    errs_t, errs_r = [], []
    for fr in tf["frames"][::20]:
        side, ts = Path(fr["file_path"]).stem.split("_")
        ts = float(ts)
        c2w = np.eye(4)
        c2w[:3, :3] = slerp([ts]).as_matrix()[0]
        c2w[:3, 3] = [np.interp(ts, t_ms, cL[:, k, 3]) for k in range(3)]
        if side == "right":
            c2w = c2w @ T_LR
        ref = np.asarray(fr["transform_matrix"]) @ OPENCV_TO_OPENGL
        errs_t.append(np.linalg.norm(c2w[:3, 3] - ref[:3, 3]))
        errs_r.append(Rotation.from_matrix(c2w[:3, :3].T @ ref[:3, :3]).magnitude())
    print(f"{len(t_ms)} samples over {(t_ms[-1] - t_ms[0]) / 1000:.1f} s; T_left_right spread {spread:.1e}")
    print(f"vs transforms.json: max |dt| {1000 * max(errs_t):.3f} mm, max rot {np.degrees(max(errs_r)):.4f} deg")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, t_ms=t_ms, c2w_left=cL, T_left_right=T_LR)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
