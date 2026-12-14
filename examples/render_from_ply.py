#!/usr/bin/env python3
"""
Standalone Sonar Image Generator from a .ply Point Cloud, Checkpoint Weights,
Sonar Configuration JSON, and Sensor Pose(s).

Supports:
  1. Loading a 3D point cloud or mesh from a .ply file (ASCII or binary, with optional
     normals nx,ny,nz or mesh faces, and colors/SH attributes).
  2. Loading learned Gaussian/acoustic weights from a trained .pt checkpoint:
     - Exact load: if the .ply has the same number of points as the checkpoint (or if --ply_path is omitted).
     - Distribution/KNN transfer: if the .ply is a new 3D mesh/point cloud (different point count),
       transfers the learned acoustic reflectance (k, m, SH speckle colors, opacities, scales)
       from the checkpoint onto the .ply points while aligning Gaussian normals to the .ply normals.
  3. Parsing sonar intrinsics from a HoloOcean/SonarSplat Config.json (or flat JSON).
  4. Accepting sensor pose(s) (c2w) from:
     - A .pkl file or directory of .pkl files (reads 'PoseSensor')
     - A .json, .txt, or .npy file containing a 4x4 matrix (or N x 4 x 4 matrices)
     - Inline 6-DoF string "x,y,z,roll_deg,pitch_deg,yaw_deg" (auto-detects Blender Camera vs SonarSplat convention)
     - Inline 16-float string for a 4x4 matrix
     - Sensor position + look-at target (--sensor_pos "x,y,z" --look_at "tx,ty,tz")
"""

import argparse
import glob
import json
import math
import os
import pickle
import re
import sys
import yaml
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import imageio
import numpy as np
import torch
import torch.nn.functional as F

# Ensure repo root and examples/ are on sys.path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EXAMPLES_DIR = os.path.abspath(os.path.dirname(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
if EXAMPLES_DIR not in sys.path:
    sys.path.insert(0, EXAMPLES_DIR)

from gsplat.rendering import _sonar_rasterization
from utils import rgb_to_sh, set_random_seed
from sonar_render_trainer import (
    load_ply_point_cloud,
    normals_to_quats,
    quat_to_normal,
)


# ==============================================================================
# 1. SONAR CONFIGURATION JSON PARSER
# ==============================================================================
def load_sonar_config(config_json_path: str, override_max_range: float = -1.0) -> Dict:
    """
    Loads sonar sensor intrinsics from Config.json (supports both nested
    HoloOcean format and flat dictionary format).
    """
    if not os.path.isfile(config_json_path):
        raise FileNotFoundError(f"Sonar config JSON not found: {config_json_path}")

    with open(config_json_path, "r") as f:
        cfg = json.load(f)

    # Support nested HoloOcean format: {"agents": [{"sensors": [{"configuration": {...}}]}]}
    if "agents" in cfg:
        sensors = cfg["agents"][0].get("sensors", [])
        sonar_cfg = None
        for s in sensors:
            if s.get("sensor_type") == "ImagingSonar" or "RangeBins" in s.get("configuration", {}):
                sonar_cfg = s["configuration"]
                break
        if sonar_cfg is None:
            sonar_cfg = sensors[-1]["configuration"]
    elif "configuration" in cfg:
        sonar_cfg = cfg["configuration"]
    else:
        sonar_cfg = cfg

    num_range_bins = int(sonar_cfg["RangeBins"])
    num_azimuth_bins = int(sonar_cfg["AzimuthBins"])
    hfov_deg = float(sonar_cfg["Azimuth"])
    vfov_deg = float(sonar_cfg["Elevation"])
    max_range = float(sonar_cfg["RangeMax"])
    min_range = float(sonar_cfg.get("RangeMin", 0.1))

    if override_max_range > 0:
        num_range_bins = int(override_max_range / max_range * num_range_bins)
        max_range = override_max_range

    range_resolution = max_range / num_range_bins
    azimuth_resolution = hfov_deg / num_azimuth_bins

    K = np.array(
        [
            [1.0 / range_resolution, 0.0, 0.0],
            [0.0, 180.0 / math.pi * (1.0 / azimuth_resolution), num_azimuth_bins / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )

    return {
        "num_range_bins": num_range_bins,      # W (columns in [Azimuth, Range] space)
        "num_azimuth_bins": num_azimuth_bins,  # H (rows in [Azimuth, Range] space)
        "hfov_deg": hfov_deg,
        "vfov_deg": vfov_deg,
        "max_range": max_range,
        "min_range": min_range,
        "range_resolution": range_resolution,
        "azimuth_resolution": azimuth_resolution,
        "K": K,
    }


# ==============================================================================
# 2. SENSOR POSE PARSER & FRUSTUM VISIBILITY CHECK
# ==============================================================================
def euler_deg_to_matrix(
    x: float,
    y: float,
    z: float,
    rx_deg: float,
    ry_deg: float,
    rz_deg: float,
    blender_camera_convention: bool = False,
) -> np.ndarray:
    """
    Builds a 4x4 camera-to-world (c2w) matrix from position (m) and Euler angles (deg, XYZ intrinsic / ZYX extrinsic).
    If `blender_camera_convention=True`, converts from Blender Camera local axes (+X Right, +Y Up, -Z Forward)
    to SonarSplat Sensor local axes (+X Forward, +Y Right, +Z Down).
    """
    r = math.radians(rx_deg)
    p = math.radians(ry_deg)
    yw = math.radians(rz_deg)

    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(yw), math.sin(yw)

    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float32)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float32)

    R = Rz @ Ry @ Rx
    if blender_camera_convention:
        # Basis change C_transposed: Sonar +X = -Blender Z, Sonar +Y = +Blender X, Sonar +Z = -Blender Y
        C_transposed = np.array(
            [
                [0.0, 1.0, 0.0],
                [0.0, 0.0, -1.0],
                [-1.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        R = R @ C_transposed

    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, :3] = R
    c2w[:3, 3] = [x, y, z]
    return c2w


def count_points_in_sonar_frustum(
    points: torch.Tensor,
    c2w_np: np.ndarray,
    sonar_cfg: Dict,
) -> int:
    """Counts how many 3D points fall inside the sonar's (range, azimuth, elevation) frustum."""
    w2c = torch.from_numpy(np.linalg.inv(c2w_np)).float().to(points.device)
    pts_h = torch.cat([points, torch.ones((points.shape[0], 1), device=points.device)], dim=-1)
    local = (w2c @ pts_h.T).T[:, :3]
    lx, ly, lz = local[:, 0], local[:, 1], local[:, 2]
    r = torch.linalg.norm(local, dim=-1)
    az_deg = torch.rad2deg(torch.atan2(ly, lx))
    el_deg = torch.rad2deg(torch.asin(torch.clamp(lz / r.clamp(min=1e-6), -1.0, 1.0)))

    half_az = sonar_cfg["hfov_deg"] / 2.0
    half_el = sonar_cfg["vfov_deg"] / 2.0
    in_fov = (
        (lx > 0.05)
        & (r <= sonar_cfg["max_range"])
        & (az_deg.abs() <= half_az)
        & (el_deg.abs() <= half_el)
    )
    return int(in_fov.sum().item())


def look_at_sonar_pose(sensor_pos: np.ndarray, target_pos: np.ndarray, up: np.ndarray = np.array([0.0, 0.0, 1.0])) -> np.ndarray:
    """
    Builds a 4x4 SonarSplat c2w pose matrix where:
      +X points forward (from sensor_pos toward target_pos),
      +Y points right,
      +Z points down.
    """
    forward = target_pos - sensor_pos
    norm = np.linalg.norm(forward)
    if norm < 1e-8:
        forward = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    else:
        forward = forward / norm

    # Right (+Y) = cross(up_world, forward) when +Z is down
    right = np.cross(up, forward)
    if np.linalg.norm(right) < 1e-6:
        right = np.cross(np.array([0.0, 1.0, 0.0]), forward)
    right = right / np.linalg.norm(right)

    down = np.cross(forward, right)
    down = down / np.linalg.norm(down)

    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, 0] = forward  # +X Forward
    c2w[:3, 1] = right    # +Y Right
    c2w[:3, 2] = down     # +Z Down
    c2w[:3, 3] = sensor_pos
    return c2w


def load_poses(
    pose_arg: Optional[str],
    sensor_pos: Optional[str] = None,
    look_at: Optional[str] = None,
    pose_convention: str = "auto",
    points_for_auto: Optional[torch.Tensor] = None,
    sonar_cfg: Optional[Dict] = None,
) -> List[Tuple[str, np.ndarray]]:
    """
    Returns a list of (frame_name, c2w_4x4_numpy_array) tuples.
    """
    if sensor_pos is not None and look_at is not None:
        s_xyz = np.array([float(v) for v in re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", sensor_pos)], dtype=np.float32)
        t_xyz = np.array([float(v) for v in re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", look_at)], dtype=np.float32)
        c2w = look_at_sonar_pose(s_xyz, t_xyz)
        return [("pose_000000", c2w)]

    if pose_arg is None:
        raise ValueError("Please provide either --pose or both --sensor_pos and --look_at.")

    # 1. Directory of .pkl files
    if os.path.isdir(pose_arg):
        pkl_files = sorted(glob.glob(os.path.join(pose_arg, "*.pkl")))
        if not pkl_files:
            raise ValueError(f"No .pkl files found in directory: {pose_arg}")
        poses = []
        for pf in pkl_files:
            with open(pf, "rb") as f:
                data = pickle.load(f)
            c2w = np.array(data["PoseSensor"], dtype=np.float32)
            poses.append((Path(pf).stem, c2w))
        return poses

    # 2. Existing file (.pkl, .npy, .json, .txt)
    if os.path.isfile(pose_arg):
        ext = os.path.splitext(pose_arg)[1].lower()
        stem = Path(pose_arg).stem
        if ext == ".pkl":
            with open(pose_arg, "rb") as f:
                data = pickle.load(f)
            c2w = np.array(data["PoseSensor"], dtype=np.float32)
            return [(stem, c2w)]
        elif ext == ".npy":
            arr = np.load(pose_arg).astype(np.float32)
            if arr.ndim == 2 and arr.shape == (4, 4):
                return [(stem, arr)]
            elif arr.ndim == 3 and arr.shape[1:] == (4, 4):
                return [(f"{stem}_{i:06d}", arr[i]) for i in range(arr.shape[0])]
            else:
                raise ValueError(f"Expected (4,4) or (N,4,4) in {pose_arg}, got {arr.shape}")
        elif ext == ".json":
            with open(pose_arg, "r") as f:
                jdata = json.load(f)
            if isinstance(jdata, dict) and "PoseSensor" in jdata:
                jdata = jdata["PoseSensor"]
            arr = np.array(jdata, dtype=np.float32)
            if arr.ndim == 2 and arr.shape == (4, 4):
                return [(stem, arr)]
            elif arr.ndim == 3 and arr.shape[1:] == (4, 4):
                return [(f"{stem}_{i:06d}", arr[i]) for i in range(arr.shape[0])]
            else:
                raise ValueError(f"Expected 4x4 or Nx4x4 in {pose_arg}, got {arr.shape}")
        else:
            # Plain text file with 4x4 matrix
            arr = np.loadtxt(pose_arg, dtype=np.float32).reshape(-1, 4, 4)
            if arr.shape[0] == 1:
                return [(stem, arr[0])]
            return [(f"{stem}_{i:06d}", arr[i]) for i in range(arr.shape[0])]

    # 3. Inline string of numbers (supports raw numbers or labeled e.g. "x 1.0, y 0.0, z 0.5, roll_deg 90.0, ...")
    vals = [float(v) for v in re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", pose_arg)]
    if len(vals) == 16:
        c2w = np.array(vals, dtype=np.float32).reshape(4, 4)
        return [("pose_000000", c2w)]
    elif len(vals) == 6:
        if pose_convention == "blender":
            c2w = euler_deg_to_matrix(*vals, blender_camera_convention=True)
        elif pose_convention == "sonarsplat":
            c2w = euler_deg_to_matrix(*vals, blender_camera_convention=False)
        else:
            # Auto-detect whether the 6 Euler angles are in Blender Camera convention or SonarSplat Sensor convention
            c2w_bl = euler_deg_to_matrix(*vals, blender_camera_convention=True)
            c2w_ss = euler_deg_to_matrix(*vals, blender_camera_convention=False)
            if points_for_auto is not None and sonar_cfg is not None:
                n_bl = count_points_in_sonar_frustum(points_for_auto, c2w_bl, sonar_cfg)
                n_ss = count_points_in_sonar_frustum(points_for_auto, c2w_ss, sonar_cfg)
                if n_bl >= n_ss:
                    print(f"Auto pose convention: selected 'blender' ({n_bl} pts in sonar frustum vs {n_ss} for 'sonarsplat').")
                    c2w = c2w_bl
                else:
                    print(f"Auto pose convention: selected 'sonarsplat' ({n_ss} pts in sonar frustum vs {n_bl} for 'blender').")
                    c2w = c2w_ss
            else:
                c2w = c2w_bl
        return [("pose_000000", c2w)]
    else:
        raise ValueError(
            f"Could not parse --pose '{pose_arg}'. Provide a path (.pkl, .json, .npy, .txt, or dir), "
            f"16 floats for a 4x4 matrix, or 6 floats 'x,y,z,roll_deg,pitch_deg,yaw_deg'."
        )


# ==============================================================================
# 3. PLY & CHECKPOINT WEIGHT INITIALIZATION / TRANSFER
# ==============================================================================
def build_splats_from_ply_and_ckpt(
    ply_path: Optional[str],
    ckpt_path: Optional[str],
    device: str = "cuda",
    init_scale: float = 0.005,
    init_opa: float = 0.5,
    base_intensity: float = 0.5,
    sh_degree: int = 3,
    speckle_contrast: float = 0.0,
    transfer_mode: str = "stats",
    max_pts: int = 300_000,
) -> Tuple[Dict[str, torch.Tensor], int, Dict]:
    """
    Constructs the Gaussian dictionary required for sonar rasterization from:
      - ply_path + ckpt_path
      - ply_path only
      - ckpt_path only
    Returns (splats_dict, step, ckpt_run_cfg).
    """
    ckpt_splats = None
    ckpt_run_cfg = {}
    step = 80_000

    if ckpt_path is not None:
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")
        print(f"Loading checkpoint weights from: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device)
        ckpt_splats = ckpt["splats"] if "splats" in ckpt else ckpt
        step = int(ckpt.get("step", 80_000))

        # Check for cfg.yml in the parent directory of ckpts/
        cfg_yml_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(ckpt_path))), "cfg.yml")
        if os.path.isfile(cfg_yml_path):
            try:
                with open(cfg_yml_path, "r") as yf:
                    ckpt_run_cfg = yaml.unsafe_load(yf) or {}
            except Exception:
                ckpt_run_cfg = {}

    # Case 1: Only checkpoint provided (no PLY override)
    if ply_path is None:
        if ckpt_splats is None:
            raise ValueError("At least one of --ply_path or --ckpt_path must be provided.")
        splats = {k: v.to(device).float() for k, v in ckpt_splats.items()}
        print(f"Loaded {len(splats['means'])} Gaussians directly from checkpoint (step={step}).")
        return splats, step, ckpt_run_cfg

    # Case 2: Load 3D geometry (and optional normals/colors) from .ply
    print(f"Loading 3D point cloud from PLY: {ply_path}")
    pts_np, norms_np, rgbs_np = load_ply_point_cloud(ply_path)
    N_raw = pts_np.shape[0]
    print(
        f"PLY loaded: {N_raw} points "
        f"(normals={'yes' if norms_np is not None else 'no'}, colors={'yes' if rgbs_np is not None else 'no'})"
    )

    # Subsample if the PLY mesh has more vertices than max_pts (unless exact transfer matches checkpoint size)
    N_ckpt = ckpt_splats["means"].shape[0] if ckpt_splats is not None else -1
    if max_pts > 0 and N_raw > max_pts and not (transfer_mode == "exact" and N_raw == N_ckpt):
        print(f"Subsampling PLY from {N_raw} -> {max_pts} points to match Gaussian splatting density...")
        perm = np.random.choice(N_raw, size=max_pts, replace=False)
        pts_np = pts_np[perm]
        if norms_np is not None:
            norms_np = norms_np[perm]
        if rgbs_np is not None:
            rgbs_np = rgbs_np[perm]

    points = torch.from_numpy(pts_np).float().to(device)
    N = points.shape[0]

    if norms_np is not None:
        normals_t = torch.from_numpy(norms_np).float().to(device)
        quats = normals_to_quats(normals_t)
    else:
        quats = F.normalize(torch.rand((N, 4), device=device), dim=-1)

    # Subcase 2A: Checkpoint is also provided
    if ckpt_splats is not None:
        if N_ckpt == N and transfer_mode == "exact":
            print(f"Point count matches checkpoint ({N}). Loading exact per-Gaussian weights from checkpoint.")
            splats = {k: v.to(device).float() for k, v in ckpt_splats.items()}
            splats["means"] = points
            if norms_np is not None:
                splats["quats"] = quats
            return splats, step, ckpt_run_cfg

        # Transfer learned acoustic & speckle parameters from checkpoint onto the new PLY points
        if transfer_mode == "knn":
            print(f"Transferring checkpoint weights ({N_ckpt} GS) -> PLY ({N} pts) via nearest-neighbor matching...")
            ckpt_means = ckpt_splats["means"].to(device).float()
            nn_indices = torch.empty((N,), dtype=torch.long, device=device)
            chunk = 4096
            for i in range(0, N, chunk):
                dists = torch.cdist(points[i : i + chunk], ckpt_means)
                nn_indices[i : i + chunk] = dists.argmin(dim=-1)
            idx = nn_indices
        else:
            print(
                f"Transferring learned acoustic/speckle distribution from checkpoint ({N_ckpt} GS) "
                f"onto PLY ({N} pts)..."
            )
            ckpt_opa = torch.sigmoid(ckpt_splats["opacities"].to(device).float())
            valid_mask = ckpt_opa > 0.05
            valid_indices = torch.where(valid_mask)[0]
            if len(valid_indices) == 0:
                valid_indices = torch.arange(N_ckpt, device=device)
            rand_sel = torch.randint(0, len(valid_indices), (N,), device=device)
            idx = valid_indices[rand_sel]

        splats = {
            "means": points,
            "scales": ckpt_splats["scales"].to(device).float()[idx],
            "quats": quats if norms_np is not None else ckpt_splats["quats"].to(device).float()[idx],
            "opacities": ckpt_splats["opacities"].to(device).float()[idx],
            "sat_probability": ckpt_splats["sat_probability"].to(device).float()[idx],
            "k_raw": ckpt_splats["k_raw"].to(device).float()[idx],
            "m_raw": ckpt_splats["m_raw"].to(device).float()[idx],
            "diff_lambda_raw": ckpt_splats["diff_lambda_raw"].to(device).float()[idx],
            "holo_streak_raw": ckpt_splats["holo_streak_raw"].to(device).float()[idx],
            "range_streak_probability": ckpt_splats["range_streak_probability"].to(device).float()[idx],
            "sh0": ckpt_splats["sh0"].to(device).float()[idx],
            "shN": ckpt_splats["shN"].to(device).float()[idx],
        }
        return splats, step, ckpt_run_cfg

    # Subcase 2B: PLY only (no checkpoint file) -> initialize analytic acoustic parameters
    scales = torch.log(torch.ones_like(points) * init_scale)
    opacities = torch.logit(torch.full((N,), init_opa, device=device).clamp(1e-4, 1.0 - 1.0e-4))
    sat_probability = torch.full((N,), -10.0, dtype=torch.float32, device=device)

    if rgbs_np is not None:
        rgbs = torch.from_numpy(rgbs_np).float().to(device)
    else:
        rgbs = torch.full((N, 3), base_intensity, dtype=torch.float32, device=device)

    if speckle_contrast > 0.0:
        noise = 1.0 + speckle_contrast * torch.randn((N, 1), device=device)
        rgbs = torch.clamp(rgbs * noise, 0.01, 1.0)

    colors = torch.zeros((N, (sh_degree + 1) ** 2, 3), dtype=torch.float32, device=device)
    colors[:, 0, :] = rgb_to_sh(rgbs)

    splats = {
        "means": points,
        "scales": scales,
        "quats": quats,
        "opacities": opacities,
        "sat_probability": sat_probability,
        "k_raw": torch.zeros((N, 1), dtype=torch.float32, device=device),
        "m_raw": torch.zeros((N, 1), dtype=torch.float32, device=device),
        "diff_lambda_raw": torch.full((N, 1), 10.0, dtype=torch.float32, device=device),
        "holo_streak_raw": torch.zeros((N, 1), dtype=torch.float32, device=device),
        "range_streak_probability": torch.zeros((N, 1), dtype=torch.float32, device=device),
        "sh0": colors[:, :1, :],
        "shN": colors[:, 1:, :],
    }
    return splats, step, ckpt_run_cfg


# ==============================================================================
# 4. SONAR FORWARD RENDERING
# ==============================================================================
@torch.no_grad()
def render_sonar_frame(
    splats: Dict[str, torch.Tensor],
    c2w_np: np.ndarray,
    sonar_cfg: Dict,
    device: str = "cuda",
    enable_lambertian: bool = True,
    fixed_k: Optional[float] = None,
    fixed_m: Optional[float] = None,
    enable_range_diffusion: bool = False,
    sh_degree: int = 3,
    antialiased: bool = False,
    camera_model: str = "ortho",
) -> np.ndarray:
    """
    Renders a single 2D sonar image of shape [num_azimuth_bins, num_range_bins] in [0, 1].
    """
    camtoworlds = torch.from_numpy(c2w_np).float().unsqueeze(0).to(device)
    Ks = torch.from_numpy(sonar_cfg["K"]).float().unsqueeze(0).to(device)
    width = sonar_cfg["num_range_bins"]
    height = sonar_cfg["num_azimuth_bins"]
    max_range = sonar_cfg["max_range"]
    vfov_deg = sonar_cfg["vfov_deg"]

    near_plane = torch.tensor([-math.radians(vfov_deg / 2.0)], device=device).float()
    far_plane = torch.tensor([math.radians(vfov_deg / 2.0)], device=device).float()

    means = splats["means"]
    quats = splats["quats"]
    scales = torch.exp(splats["scales"])
    opacities = torch.sigmoid(splats["opacities"])
    sat_probability = torch.sigmoid(splats["sat_probability"])
    colors = torch.cat([splats["sh0"], splats["shN"]], dim=1)
    max_sh_deg = int(math.isqrt(colors.shape[1]) - 1)
    sh_degree_to_use = min(sh_degree, max_sh_deg)

    sensor_pos = camtoworlds[0, :3, 3]
    ray_dir = F.normalize(means - sensor_pos, p=2, dim=-1, eps=1e-7)

    # 1. Lambertian Backscattering Model: Iss = k * cos^m(alpha)
    if enable_lambertian:
        normals = quat_to_normal(quats)
        cos_alpha = torch.sum(normals * -ray_dir, dim=-1, keepdim=True).abs()
        cos_alpha = torch.clamp(cos_alpha, min=1e-4, max=1.0)

        if fixed_k is not None:
            k = torch.full_like(splats["k_raw"], fixed_k)
        else:
            k = torch.sigmoid(splats["k_raw"])

        if fixed_m is not None:
            m = torch.full_like(splats["m_raw"], fixed_m)
        else:
            m = 1.0 + torch.sigmoid(splats["m_raw"])

        Iss = k * torch.pow(cos_alpha, m)
        colors = colors * Iss.unsqueeze(1)

    # 2. Optional HoloOcean Range Diffusion
    if enable_range_diffusion:
        diff_lambda = F.softplus(splats["diff_lambda_raw"]) + 0.5
        u_rand = torch.rand_like(diff_lambda).clamp(min=1e-6, max=1.0 - 1e-6)
        w_r = -torch.log(u_rand) / diff_lambda
        means = means + w_r * ray_dir
        diffusion_attenuation = torch.exp(-diff_lambda * w_r)
        colors = colors * diffusion_attenuation.unsqueeze(1)

    # 3. Sonar Splatting Rasterization (MUST use camera_model="ortho" for spherical [range, azimuth, elevation])
    rasterize_mode = "antialiased" if antialiased else "classic"
    render_powers, _ = _sonar_rasterization(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        max_range=max_range,
        sat_probability=sat_probability,
        colors=colors,
        viewmats=torch.linalg.inv(camtoworlds),
        Ks=Ks,
        width=width,
        height=height,
        near_plane=near_plane,
        far_plane=far_plane,
        sh_degree=sh_degree_to_use,
        packed=False,
        sph=True,
        rasterize_mode=rasterize_mode,
        distributed=False,
        camera_model=camera_model,
        batch_per_iter=2000,
    )

    clean_2d = torch.clamp(render_powers, 0.0, 1.0).squeeze()
    if clean_2d.ndim == 3 and clean_2d.shape[-1] in [1, 3]:
        clean_2d = clean_2d[..., 0]
    elif clean_2d.ndim == 3 and clean_2d.shape[0] in [1, 3]:
        clean_2d = clean_2d[0, ...]

    return clean_2d.detach().cpu().numpy()


# ==============================================================================
# 5. CLI ENTRYPOINT
# ==============================================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate Sonar image(s) from a .ply point cloud, checkpoint weight, Config.json, and sensor pose."
    )
    parser.add_argument(
        "--ply_path",
        type=str,
        default=None,
        help="Path to the input .ply point cloud file (with x,y,z and optional nx,ny,nz / rgb).",
    )
    parser.add_argument(
        "--ckpt_path",
        type=str,
        default=None,
        help="Path to a trained .pt checkpoint file (e.g., ckpts/ckpt_79999_rank0.pt).",
    )
    parser.add_argument(
        "--config_json",
        type=str,
        required=True,
        help="Path to the sonar configuration JSON file (e.g., Config.json).",
    )
    parser.add_argument(
        "--pose",
        type=str,
        default=None,
        help=(
            "Sensor pose(s): path to a .pkl file, directory of .pkl files, .json/.npy/.txt 4x4 matrix, "
            "or inline 'x,y,z,roll_deg,pitch_deg,yaw_deg' or 16 comma-separated floats."
        ),
    )
    parser.add_argument(
        "--pose_convention",
        type=str,
        choices=["auto", "blender", "sonarsplat"],
        default="auto",
        help=(
            "Euler angle convention when --pose is given as 6 floats (x,y,z,rx,ry,rz): "
            "'blender' converts Blender Camera (-Z forward, +Y up) to SonarSplat (+X forward, +Z down); "
            "'sonarsplat' uses +X forward directly; 'auto' picks whichever puts more PLY points in view."
        ),
    )
    parser.add_argument(
        "--sensor_pos",
        type=str,
        default=None,
        help="Alternative to --pose: sensor 3D position 'x,y,z' in meters (used with --look_at).",
    )
    parser.add_argument(
        "--look_at",
        type=str,
        default=None,
        help="Alternative to --pose: target 3D point 'tx,ty,tz' to aim the sonar at (used with --sensor_pos).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./rendered_sonar_output",
        help="Directory where generated sonar PNGs (and optional .pkl files) will be saved.",
    )
    parser.add_argument(
        "--transfer_mode",
        type=str,
        choices=["stats", "knn", "exact"],
        default="stats",
        help=(
            "How to apply --ckpt_path weights to --ply_path: "
            "'stats' samples active Gaussian acoustic/speckle properties onto the PLY points, "
            "'knn' copies from nearest 3D neighbor in the checkpoint, "
            "'exact' requires identical point count."
        ),
    )
    parser.add_argument(
        "--max_pts",
        type=int,
        default=300_000,
        help="Maximum number of points to sample from the .ply file (set 0 to keep all vertices).",
    )
    parser.add_argument(
        "--init_scale",
        type=float,
        default=0.005,
        help="Initial 3D Gaussian scale (meters) when rendering from a .ply without a checkpoint.",
    )
    parser.add_argument(
        "--init_opa",
        type=float,
        default=0.5,
        help="Initial Gaussian opacity (0..1) when rendering from a .ply without a checkpoint.",
    )
    parser.add_argument(
        "--base_intensity",
        type=float,
        default=0.5,
        help="Default acoustic base intensity (0..1) if the .ply has no vertex colors and no checkpoint is used.",
    )
    parser.add_argument(
        "--speckle_contrast",
        type=float,
        default=0.25,
        help="Multiplicative 3D point intensity variation to simulate coherent speckle when no checkpoint is used.",
    )
    parser.add_argument(
        "--enable_lambertian",
        action="store_true",
        default=True,
        help="Enable Lambertian acoustic backscattering model Iss = k * cos^m(alpha).",
    )
    parser.add_argument(
        "--disable_lambertian",
        action="store_true",
        default=False,
        help="Disable Lambertian shading.",
    )
    parser.add_argument(
        "--fixed_k",
        type=float,
        default=None,
        help="Optional override for Lambertian backscatter gain k (e.g. 0.8).",
    )
    parser.add_argument(
        "--fixed_m",
        type=float,
        default=None,
        help="Optional override for Lambertian exponent m (e.g. 1.5).",
    )
    parser.add_argument(
        "--enable_range_diffusion",
        action="store_true",
        default=False,
        help="Enable HoloOcean exponential range diffusion.",
    )
    parser.add_argument(
        "--override_max_range",
        type=float,
        default=-1.0,
        help="Optional max range override in meters.",
    )
    parser.add_argument(
        "--save_pkl",
        action="store_true",
        default=False,
        help="Also save each generated frame as a SonarSplat .pkl file ({'PoseSensor': c2w, 'ImagingSonar': img}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    set_random_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    sonar_cfg = load_sonar_config(args.config_json, override_max_range=args.override_max_range)

    splats, _, ckpt_run_cfg = build_splats_from_ply_and_ckpt(
        ply_path=args.ply_path,
        ckpt_path=args.ckpt_path,
        device=device,
        init_scale=args.init_scale,
        init_opa=args.init_opa,
        base_intensity=args.base_intensity,
        speckle_contrast=args.speckle_contrast,
        transfer_mode=args.transfer_mode,
        max_pts=args.max_pts,
    )

    poses = load_poses(
        args.pose,
        sensor_pos=args.sensor_pos,
        look_at=args.look_at,
        pose_convention=args.pose_convention,
        points_for_auto=splats["means"],
        sonar_cfg=sonar_cfg,
    )

    # Inherit fixed_k / fixed_m / camera_model from the checkpoint's cfg.yml if not explicitly overridden
    fixed_k = args.fixed_k
    if fixed_k is None and ckpt_run_cfg.get("train_k") is False:
        fixed_k = float(ckpt_run_cfg.get("fixed_k_value", 0.1))

    fixed_m = args.fixed_m
    if fixed_m is None and ckpt_run_cfg.get("train_m") is False:
        fixed_m = float(ckpt_run_cfg.get("fixed_m_value", 2.0))

    camera_model = ckpt_run_cfg.get("camera_model", "ortho")

    os.makedirs(args.output_dir, exist_ok=True)
    img_dir = os.path.join(args.output_dir, "sonar_images")
    os.makedirs(img_dir, exist_ok=True)
    if args.save_pkl:
        pkl_dir = os.path.join(args.output_dir, "Data")
        os.makedirs(pkl_dir, exist_ok=True)

    use_lambertian = args.enable_lambertian and (not args.disable_lambertian)
    pts_min = splats["means"].min(dim=0).values.tolist()
    pts_max = splats["means"].max(dim=0).values.tolist()

    print("-" * 90)
    print(f"Sonar Config:   {args.config_json} (RangeBins={sonar_cfg['num_range_bins']}, AzimuthBins={sonar_cfg['num_azimuth_bins']}, MaxRange={sonar_cfg['max_range']}m, HFOV={sonar_cfg['hfov_deg']}°, VFOV={sonar_cfg['vfov_deg']}°)")
    print(f"PLY Path:       {args.ply_path}")
    print(f"PLY Bounds:     X=[{pts_min[0]:.2f}, {pts_max[0]:.2f}], Y=[{pts_min[1]:.2f}, {pts_max[1]:.2f}], Z=[{pts_min[2]:.2f}, {pts_max[2]:.2f}]")
    print(f"Checkpoint:     {args.ckpt_path} (transfer_mode={args.transfer_mode}, camera_model={camera_model})")
    print(f"Num Gaussians:  {len(splats['means'])}")
    print(f"Poses to render:{len(poses)}")
    print(f"Output Dir:     {args.output_dir}")
    print("-" * 90)

    for idx, (frame_name, c2w) in enumerate(poses):
        n_vis = count_points_in_sonar_frustum(splats["means"], c2w, sonar_cfg)
        if n_vis == 0:
            print(
                f"\033[33m[WARNING] Frame '{frame_name}': 0 Gaussians fall inside the sonar frustum "
                f"(sensor pos={c2w[:3, 3].round(3).tolist()}, forward={c2w[:3, 0].round(3).tolist()})!\033[0m"
            )

        # img_az_rng has shape [num_azimuth_bins, num_range_bins] in [0, 1]
        img_az_rng = render_sonar_frame(
            splats=splats,
            c2w_np=c2w,
            sonar_cfg=sonar_cfg,
            device=device,
            enable_lambertian=use_lambertian,
            fixed_k=fixed_k,
            fixed_m=fixed_m,
            enable_range_diffusion=args.enable_range_diffusion,
            camera_model=camera_model,
        )

        # Transpose to [Range, Azimuth] for standard vertical-range sonar visualization (matching eval output)
        img_rng_az = img_az_rng.T
        out_png = os.path.join(img_dir, f"{frame_name}.png")
        imageio.imwrite(out_png, (np.clip(img_rng_az, 0.0, 1.0) * 255.0).astype(np.uint8))

        if args.save_pkl:
            # In SonarSplat .pkl files, 'ImagingSonar' is stored as [RangeBins, AzimuthBins]
            out_pkl = os.path.join(pkl_dir, f"{frame_name}.pkl")
            payload = {
                "PoseSensor": c2w,
                "ImagingSonar": img_rng_az.astype(np.float32),
            }
            with open(out_pkl, "wb") as pf:
                pickle.dump(payload, pf)

        if (idx + 1) % max(1, len(poses) // 10) == 0 or (idx + 1) == len(poses):
            print(
                f"[{idx + 1}/{len(poses)}] Saved {out_png} "
                f"(visible_GS={n_vis}, min={img_rng_az.min():.4f}, max={img_rng_az.max():.4f}, mean={img_rng_az.mean():.4f})"
            )

    print(f"Done! Rendered {len(poses)} sonar image(s) to {img_dir}")


if __name__ == "__main__":
    main()
