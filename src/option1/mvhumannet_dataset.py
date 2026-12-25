"""MVHumanNet dataset loader with azimuth-ordered disjoint ring views and pair batching."""

from __future__ import annotations

import json
import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")


def idx_to_frame_name(idx: int) -> str:
    return f"{(idx + 1) * 5:04d}"


@dataclass
class CameraView:
    name: str
    K: np.ndarray        # (3, 3) float32 at loaded resolution
    w2c: np.ndarray      # (4, 4) float32 world->cam (meters)
    width: int
    height: int


def _load_cameras(subject_dir: Path, image_scale: float) -> Dict[str, CameraView]:
    with open(subject_dir / "camera_extrinsics.json", "r") as f:
        extrinsics = json.load(f)
    with open(subject_dir / "camera_intrinsics.json", "r") as f:
        intrinsics = json.load(f)
    with open(subject_dir / "camera_scale.pkl", "rb") as f:
        cam_scale = float(pickle.load(f))

    K_full = np.array(intrinsics["intrinsics"], dtype=np.float64)
    # images_lr is 0.5x of the 4096x3000 full sensor; image_scale is relative to images_lr
    eff_scale = 0.5 * image_scale
    K_scaled = K_full.copy()
    K_scaled[:2, :] *= eff_scale

    cams: Dict[str, CameraView] = {}
    img_root = subject_dir / "images_lr"
    for cam_dir in sorted(os.listdir(img_root)):
        cam_path = img_root / cam_dir
        if not cam_path.is_dir():
            continue
        ext_key = f"1_{cam_dir}.png"
        if ext_key not in extrinsics:
            continue
        R = np.array(extrinsics[ext_key]["rotation"], dtype=np.float64)
        t = np.array(extrinsics[ext_key]["translation"], dtype=np.float64) / 1000.0 * cam_scale
        w2c = np.eye(4, dtype=np.float32)
        w2c[:3, :3] = R.astype(np.float32)
        w2c[:3, 3] = t.astype(np.float32)

        first_img = next(
            (p for p in sorted(os.listdir(cam_path)) if p.endswith(IMAGE_EXTS) and not (cam_path / p).is_dir()),
            None,
        )
        if first_img is None:
            continue
        with Image.open(cam_path / first_img) as im:
            w0, h0 = im.size
        cams[cam_dir] = CameraView(
            name=cam_dir,
            K=K_scaled.astype(np.float32),
            w2c=w2c,
            width=int(round(w0 * image_scale)),
            height=int(round(h0 * image_scale)),
        )
    return cams


def select_ring_views(
    cameras: Dict[str, CameraView],
    num_input_views: int = 8,
    num_eval_views: int = 4,
) -> Tuple[List[str], List[str], List[str]]:
    """Select azimuth-ordered 360-degree input views and strictly disjoint novel eval views.

    Returns:
        input_views: num_input_views evenly spaced around the middle-elevation ring
        eval_views: num_eval_views disjoint cameras closest to azimuth midpoints between input views
        remaining_views: all cameras not in input_views (safe pool for novel-view training targets)
    """
    names = sorted(cameras.keys())
    centers = np.stack([np.linalg.inv(cameras[n].w2c)[:3, 3] for n in names], axis=0)
    mean_c = centers.mean(axis=0)
    rel = centers - mean_c
    # MVHumanNet world coordinates are Z-up: horizontal ring lies in (X, Y)
    azimuths = np.arctan2(rel[:, 1], rel[:, 0])  # [-pi, pi]
    elevs = rel[:, 2]

    # Prefer cameras near the median elevation so the ring has uniform vertical viewing angles
    med_z = float(np.median(elevs))
    z_dist = np.abs(elevs - med_z)
    keep_count = max(num_input_views + num_eval_views, int(len(names) * 0.65))
    mid_band_idx = np.argsort(z_dist)[:keep_count]
    mid_band_names = [names[i] for i in mid_band_idx]
    mid_az = azimuths[mid_band_idx]
    order = np.argsort(mid_az)
    ring_names = [mid_band_names[i] for i in order]
    ring_az = mid_az[order]

    # Evenly sample num_input_views by target azimuth angles across [-pi, pi)
    n_in = min(num_input_views, len(ring_names))
    target_in_az = np.linspace(-np.pi, np.pi, n_in, endpoint=False) + (ring_az[0] + np.pi)
    target_in_az = (target_in_az + np.pi) % (2 * np.pi) - np.pi

    def ang_diff(a: np.ndarray | float, b: np.ndarray | float) -> np.ndarray:
        d = (a - b + np.pi) % (2 * np.pi) - np.pi
        return np.abs(d)

    input_views: List[str] = []
    used = set()
    for t_az in target_in_az:
        dists = ang_diff(ring_az, t_az)
        for idx in np.argsort(dists):
            nm = ring_names[idx]
            if nm not in used:
                input_views.append(nm)
                used.add(nm)
                break

    # Order input_views by azimuth
    in_az_map = {n: float(azimuths[names.index(n)]) for n in input_views}
    input_views.sort(key=lambda n: in_az_map[n])
    in_az_arr = np.array([in_az_map[n] for n in input_views])

    remaining_views = [n for n in names if n not in used]
    rem_az_map = {n: float(azimuths[names.index(n)]) for n in remaining_views}

    # Pick eval_views closest to midpoints between adjacent input views (hardest interpolation)
    midpoints: List[float] = []
    for k in range(len(input_views)):
        a0 = in_az_arr[k]
        a1 = in_az_arr[(k + 1) % len(input_views)]
        if a1 < a0:
            a1 += 2 * np.pi
        mp = 0.5 * (a0 + a1)
        mp = (mp + np.pi) % (2 * np.pi) - np.pi
        midpoints.append(float(mp))

    # Evenly choose num_eval_views midpoints around the ring
    n_ev = min(num_eval_views, len(remaining_views))
    mp_picks = [midpoints[i] for i in np.linspace(0, len(midpoints) - 1, n_ev).round().astype(int)] if midpoints else []
    eval_views: List[str] = []
    ev_used = set()
    rem_pool = [n for n in ring_names if n not in used] or remaining_views
    rem_pool_az = np.array([rem_az_map[n] for n in rem_pool])
    for mp in mp_picks:
        dists = ang_diff(rem_pool_az, mp)
        for idx in np.argsort(dists):
            nm = rem_pool[idx]
            if nm not in ev_used:
                eval_views.append(nm)
                ev_used.add(nm)
                break
    # Fallback fill if needed
    for nm in remaining_views:
        if len(eval_views) >= n_ev:
            break
        if nm not in ev_used:
            eval_views.append(nm)
            ev_used.add(nm)

    assert set(input_views).isdisjoint(set(eval_views)), "input_views and eval_views must be disjoint!"
    return input_views, eval_views, remaining_views


def load_smpl_frame(subject_dir: Path, frame_idx: int) -> Optional[Dict[str, torch.Tensor]]:
    pkl_path = subject_dir / "smpl_param" / f"{frame_idx:06d}.pkl"
    if not pkl_path.exists():
        return None
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)
    verts = torch.as_tensor(data["vertices"], dtype=torch.float32).squeeze(0).cpu()
    joints = torch.as_tensor(data["joints"], dtype=torch.float32).squeeze(0).cpu()
    faces = torch.as_tensor(data["faces"], dtype=torch.long).cpu()
    return {"vertices": verts, "joints": joints, "faces": faces}


def _list_valid_frames(subject_dir: Path, ref_cam: str, frame_stride: int = 1, max_frames: Optional[int] = None) -> List[int]:
    ref_cam_dir = subject_dir / "images_lr" / ref_cam
    frame_indices: List[int] = []
    for fname in sorted(os.listdir(ref_cam_dir)):
        if not fname.endswith(IMAGE_EXTS) or (ref_cam_dir / fname).is_dir():
            continue
        stem = fname.split("_")[0]
        if not stem.isdigit():
            continue
        idx = int(stem) // 5 - 1
        if (subject_dir / "smpl_param" / f"{idx:06d}.pkl").exists():
            frame_indices.append(idx)
    if frame_stride > 1:
        frame_indices = frame_indices[::frame_stride]
    if max_frames is not None:
        frame_indices = frame_indices[:max_frames]
    return frame_indices


def _load_view_tensors(
    subject_dir: Path,
    cameras: Dict[str, CameraView],
    view_names: Sequence[str],
    frame_idx: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    frame_name = idx_to_frame_name(frame_idx)
    images: List[torch.Tensor] = []
    masks: List[torch.Tensor] = []
    Ks: List[torch.Tensor] = []
    w2cs: List[torch.Tensor] = []

    for vname in view_names:
        cam = cameras[vname]
        img_path = subject_dir / "images_lr" / vname / f"{frame_name}_img.jpg"
        msk_path = subject_dir / "fmask_lr" / vname / f"{frame_name}_img_fmask.png"

        with Image.open(img_path) as im:
            im_rgb = im.convert("RGB").resize((cam.width, cam.height), Image.BILINEAR)
            img_t = torch.from_numpy(np.array(im_rgb, dtype=np.float32) / 255.0).permute(2, 0, 1)

        if msk_path.exists():
            with Image.open(msk_path) as mk:
                mk_l = mk.convert("L").resize((cam.width, cam.height), Image.NEAREST)
                msk_t = (torch.from_numpy(np.array(mk_l, dtype=np.float32)) > 127.5).float().unsqueeze(0)
        else:
            msk_t = torch.ones(1, cam.height, cam.width, dtype=torch.float32)

        images.append(img_t)
        masks.append(msk_t)
        Ks.append(torch.from_numpy(cam.K))
        w2cs.append(torch.from_numpy(cam.w2c))

    return (
        torch.stack(images, dim=0),
        torch.stack(masks, dim=0),
        torch.stack(Ks, dim=0),
        torch.stack(w2cs, dim=0),
    )


class MVHumanNetSequenceDataset(Dataset):
    """Loads synchronized multi-view frames with strictly disjoint input vs eval views."""

    def __init__(
        self,
        subject_dir: Path | str,
        view_names: Optional[Sequence[str]] = None,
        num_views: int = 8,
        num_eval_views: int = 4,
        image_scale: float = 0.5,
        frame_stride: int = 1,
        max_frames: Optional[int] = None,
    ):
        self.subject_dir = Path(subject_dir)
        self.image_scale = image_scale
        self.cameras = _load_cameras(self.subject_dir, image_scale=image_scale)
        if view_names is not None:
            self.input_view_names = [v for v in view_names if v in self.cameras]
            used = set(self.input_view_names)
            self.remaining_view_names = [v for v in sorted(self.cameras.keys()) if v not in used]
            self.eval_view_names = self.remaining_view_names[:num_eval_views]
            self.view_names = list(self.input_view_names)
        else:
            in_v, ev_v, rem_v = select_ring_views(
                self.cameras, num_input_views=num_views, num_eval_views=num_eval_views
            )
            self.input_view_names = in_v
            self.eval_view_names = ev_v
            self.remaining_view_names = rem_v
            self.view_names = in_v + ev_v

        self.frame_indices = _list_valid_frames(
            self.subject_dir, self.input_view_names[0], frame_stride=frame_stride, max_frames=max_frames
        )

    def __len__(self) -> int:
        return len(self.frame_indices)

    def __getitem__(self, item: int) -> Dict[str, object]:
        frame_idx = self.frame_indices[item]
        smpl = load_smpl_frame(self.subject_dir, frame_idx)
        if smpl is None:
            raise FileNotFoundError(f"Missing SMPL frame {frame_idx} in {self.subject_dir}")

        n_in = len(self.input_view_names)
        images, masks, Ks, w2cs = _load_view_tensors(self.subject_dir, self.cameras, self.view_names, frame_idx)

        return {
            "frame_idx": frame_idx,
            "images": images,                       # (V_in + V_ev, 3, H, W)
            "masks": masks,                         # (V_in + V_ev, 1, H, W)
            "K": Ks,                                # (V_in + V_ev, 3, 3)
            "w2c": w2cs,                            # (V_in + V_ev, 4, 4)
            "num_input_views": n_in,
            "vertices": smpl["vertices"],           # (N_v, 3)
            "joints": smpl["joints"],               # (N_j, 3)
            "faces": smpl["faces"],                 # (N_f, 3)
            "view_names": list(self.view_names),
            "input_view_names": list(self.input_view_names),
            "eval_view_names": list(self.eval_view_names),
        }


class MVHumanNetPairDataset(Dataset):
    """Multi-subject training dataset returning (canon frame 0 input, live frame t input, disjoint novel targets)."""

    def __init__(
        self,
        subject_dirs: Sequence[Path | str],
        num_input_views: int = 8,
        num_eval_views: int = 4,
        num_target_views: int = 3,
        image_scale: float = 0.5,
        frame_stride: int = 6,
        max_frames_per_subject: Optional[int] = 50,
    ):
        self.num_input_views = num_input_views
        self.num_target_views = num_target_views
        self.subjects: List[Dict[str, object]] = []
        self.samples: List[Tuple[int, int]] = []  # (subject_idx, frame_idx)
        self._canon_cache: Dict[int, Dict[str, torch.Tensor]] = {}

        for s_idx, sdir in enumerate(subject_dirs):
            p = Path(sdir)
            cams = _load_cameras(p, image_scale=image_scale)
            in_v, ev_v, rem_v = select_ring_views(cams, num_input_views=num_input_views, num_eval_views=num_eval_views)
            f_idxs = _list_valid_frames(p, in_v[0], frame_stride=frame_stride, max_frames=max_frames_per_subject)
            if not f_idxs:
                continue
            self.subjects.append({
                "dir": p,
                "cameras": cams,
                "input_views": in_v,
                "eval_views": ev_v,
                "remaining_views": rem_v,
                "canon_frame_idx": f_idxs[0],
            })
            for fi in f_idxs:
                self.samples.append((s_idx, fi))

    def __len__(self) -> int:
        return len(self.samples)

    def _get_canon(self, s_idx: int) -> Dict[str, torch.Tensor]:
        if s_idx not in self._canon_cache:
            meta = self.subjects[s_idx]
            sdir = meta["dir"]
            f0 = meta["canon_frame_idx"]
            imgs, msks, K, w2c = _load_view_tensors(sdir, meta["cameras"], meta["input_views"], f0)
            smpl = load_smpl_frame(sdir, f0)
            assert smpl is not None
            # Store as uint8 in worker cache to keep RAM footprint tiny
            self._canon_cache[s_idx] = {
                "images_u8": (imgs * 255.0).round().to(torch.uint8),
                "masks_u8": (msks > 0.5).to(torch.uint8),
                "K": K,
                "w2c": w2c,
                "vertices": smpl["vertices"],
                "faces": smpl["faces"],
            }
        return self._canon_cache[s_idx]

    def __getitem__(self, item: int) -> Dict[str, torch.Tensor]:
        s_idx, frame_idx = self.samples[item]
        meta = self.subjects[s_idx]
        sdir = meta["dir"]
        cams = meta["cameras"]
        in_v: List[str] = meta["input_views"]
        rem_v: List[str] = meta["remaining_views"]

        canon = self._get_canon(s_idx)
        live_imgs, live_msks, live_K, live_w2c = _load_view_tensors(sdir, cams, in_v, frame_idx)
        live_smpl = load_smpl_frame(sdir, frame_idx)
        if live_smpl is None:
            raise FileNotFoundError(f"Missing SMPL frame {frame_idx} in {sdir}")

        # Sample strictly disjoint novel target views (+ optional 1 input view for consistency)
        n_novel = min(self.num_target_views, len(rem_v))
        pick_idx = np.random.choice(len(rem_v), size=n_novel, replace=False)
        tgt_views = [rem_v[i] for i in pick_idx]
        tgt_imgs, tgt_msks, tgt_K, tgt_w2c = _load_view_tensors(sdir, cams, tgt_views, frame_idx)

        return {
            "canon_images": canon["images_u8"].float() / 255.0,
            "canon_masks": canon["masks_u8"].float(),
            "canon_K": canon["K"],
            "canon_w2c": canon["w2c"],
            "canon_vertices": canon["vertices"],
            "canon_faces": canon["faces"],
            "live_images": live_imgs,
            "live_masks": live_msks,
            "live_K": live_K,
            "live_w2c": live_w2c,
            "live_vertices": live_smpl["vertices"],
            "target_images": tgt_imgs,
            "target_masks": tgt_msks,
            "target_K": tgt_K,
            "target_w2c": tgt_w2c,
        }
