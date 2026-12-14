import json
import math
import os
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union

import cv2
import imageio
import matplotlib
import matplotlib.pyplot as plt
import nerfview
import numpy as np
import PIL
import torch
import torch.nn.functional as F
import tqdm
import tyro
import viser
import wandb
import yaml
from torch import Tensor
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.tensorboard import SummaryWriter
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from typing_extensions import Literal, assert_never

from fused_ssim import fused_ssim
from gsplat import _rasterization, _sonar_rasterization
from gsplat.compression import PngCompression
from gsplat.cuda._torch_impl_sonar import _saturate_returns
from gsplat.distributed import cli
from gsplat.optimizers import SelectiveAdam
from gsplat.rendering import rasterization
from gsplat.strategy import DefaultStrategy, MCMCStrategy, PruneOnlyStrategy
from gsplat.strategy.ops import _update_param_with_optimizer

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../"))
sys.path.append(parent_dir)

from datasets.traj import *
from lib_bilagrid import (
    BilateralGrid,
    color_correct,
    slice,
    total_variation_loss,
)
from sonar.dataset.dataloader import (
    SonarSensorDataParser,
    SonarSensorDataset,
    sample_points_in_elevation,
)
from sonar.img_metrics import calculate_niqe, compute_icv, total_variation
from sonar.utils import (
    create_frustum_wireframe,
    visualize_gaussians,
    visualize_img_and_gt,
    visualize_val_train_poses,
)
from utils import AppearanceOptModule, CameraOptModule, knn, rgb_to_sh, set_random_seed

def quat_to_normal(quats: torch.Tensor) -> torch.Tensor:
    """
    Extracts surface normal vector from quaternions [w, x, y, z].
    Corresponds to the 3rd principal axis (Z-axis) of the Gaussian rotation matrix.
    """
    q = F.normalize(quats, dim=-1)
    w, x, y, z = q.unbind(-1)
    nx = 2.0 * (x * z + w * y)
    ny = 2.0 * (y * z - w * x)
    nz = 1.0 - 2.0 * (x * x + y * y)
    normals = torch.stack([nx, ny, nz], dim=-1)
    return F.normalize(normals, p=2, dim=-1, eps=1e-7)


def normals_to_quats(normals: torch.Tensor) -> torch.Tensor:
    """
    Converts surface normal vectors [N, 3] into unit quaternions [N, 4] (w, x, y, z)
    such that quat_to_normal(quats) aligns with the given normals.
    """
    n = F.normalize(normals, p=2, dim=-1, eps=1e-7)
    nx, ny, nz = n.unbind(-1)
    w = 1.0 + nz
    x = -ny
    y = nx
    z = torch.zeros_like(nz)
    quats = torch.stack([w, x, y, z], dim=-1)
    # Handle antipodal normals where nz ~= -1
    antipodal = w < 1e-6
    if antipodal.any():
        quats[antipodal] = torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=quats.dtype, device=quats.device)
    return F.normalize(quats, p=2, dim=-1, eps=1e-7)


def load_ply_point_cloud(
    ply_path: str,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Loads a 3D point cloud from an ASCII or binary .ply file using pure Python/NumPy.
    Returns:
        points:  np.ndarray of shape (N, 3), float32
        normals: Optional[np.ndarray] of shape (N, 3), float32 (or None if not in PLY)
        rgbs:    Optional[np.ndarray] of shape (N, 3), float32 in [0, 1] (or None if not in PLY)
    """
    if not os.path.isfile(ply_path):
        raise FileNotFoundError(f"PLY file not found: {ply_path}")

    ply_type_map = {
        "char": "i1", "int8": "i1",
        "uchar": "u1", "uint8": "u1",
        "short": "i2", "int16": "i2",
        "ushort": "u2", "uint16": "u2",
        "int": "i4", "int32": "i4",
        "uint": "u4", "uint32": "u4",
        "float": "f4", "float32": "f4",
        "double": "f8", "float64": "f8",
    }

    with open(ply_path, "rb") as f:
        header_Format = "ascii"
        num_vertices = 0
        num_faces = 0
        vertex_props: List[Tuple[str, str]] = []
        in_vertex_element = False

        while True:
            line_bytes = f.readline()
            if not line_bytes:
                raise ValueError(f"Unexpected EOF while reading PLY header in {ply_path}")
            line = line_bytes.decode("ascii", errors="ignore").strip()
            if not line or line.startswith("comment"):
                continue
            tokens = line.split()
            if tokens[0] == "format":
                header_Format = tokens[1]
            elif tokens[0] == "element":
                if tokens[1] == "vertex":
                    num_vertices = int(tokens[2])
                    in_vertex_element = True
                elif tokens[1] == "face":
                    num_faces = int(tokens[2])
                    in_vertex_element = False
                else:
                    in_vertex_element = False
            elif tokens[0] == "property" and in_vertex_element:
                if tokens[1] == "list":
                    continue
                prop_type, prop_name = tokens[1], tokens[2]
                vertex_props.append((prop_name, ply_type_map.get(prop_type, "f4")))
            elif tokens[0] == "end_header":
                break

        if num_vertices <= 0:
            raise ValueError(f"No vertices found in PLY file: {ply_path}")

        prop_names = [p[0] for p in vertex_props]

        if header_Format == "ascii":
            raw_lines = []
            for _ in range(num_vertices):
                l = f.readline()
                if not l:
                    break
                raw_lines.append(l.decode("ascii", errors="ignore").strip())
            data_mat = np.loadtxt(raw_lines, dtype=np.float32)
            if data_mat.ndim == 1:
                data_mat = data_mat[None, :]
            col_dict = {name: data_mat[:, idx] for idx, name in enumerate(prop_names)}
        else:
            endian = "<" if "little" in header_Format else ">"
            dtype = np.dtype([(name, endian + dt) for name, dt in vertex_props])
            arr = np.frombuffer(f.read(num_vertices * dtype.itemsize), dtype=dtype, count=num_vertices)
            col_dict = {name: arr[name].astype(np.float32) for name in prop_names}

    for axis in ("x", "y", "z"):
        if axis not in col_dict:
            raise ValueError(f"PLY file {ply_path} is missing vertex coordinate '{axis}'. Found: {prop_names}")

    points = np.stack([col_dict["x"], col_dict["y"], col_dict["z"]], axis=-1).astype(np.float32)

    normals = None
    if all(k in col_dict for k in ("nx", "ny", "nz")):
        normals = np.stack([col_dict["nx"], col_dict["ny"], col_dict["nz"]], axis=-1).astype(np.float32)
    elif num_faces > 0:
        try:
            import open3d as o3d
            mesh = o3d.io.read_triangle_mesh(ply_path)
            if mesh.has_triangles():
                mesh.compute_vertex_normals()
                v_norms = np.asarray(mesh.vertex_normals, dtype=np.float32)
                if v_norms.shape == points.shape:
                    normals = v_norms
        except Exception:
            pass

    rgbs = None
    if all(k in col_dict for k in ("red", "green", "blue")):
        rgbs = np.stack([col_dict["red"], col_dict["green"], col_dict["blue"]], axis=-1).astype(np.float32)
        if rgbs.max() > 1.0:
            rgbs = rgbs / 255.0
        rgbs = np.clip(rgbs, 0.0, 1.0)
    elif all(k in col_dict for k in ("r", "g", "b")):
        rgbs = np.stack([col_dict["r"], col_dict["g"], col_dict["b"]], axis=-1).astype(np.float32)
        if rgbs.max() > 1.0:
            rgbs = rgbs / 255.0
        rgbs = np.clip(rgbs, 0.0, 1.0)
    elif all(k in col_dict for k in ("f_dc_0", "f_dc_1", "f_dc_2")):
        f_dc = np.stack([col_dict["f_dc_0"], col_dict["f_dc_1"], col_dict["f_dc_2"]], axis=-1).astype(np.float32)
        rgbs = np.clip(0.5 + 0.28209479177387814 * f_dc, 0.0, 1.0)

    return points, normals, rgbs

class SonarGMMNoiseModel(nn.Module):
    """
    GMM Noise Model from NAS-GS (Equations 18, 19, 20).
    Learns per-image azimuth and range GMM noise profiles.
    """
    def __init__(
        self,
        num_images: int,
        height: int,            # Number of Range bins (H)
        width: int,             # Number of Azimuth beams (W)
        min_range: float,
        max_range: float,
        hfov_deg: float,
        K: int = 4,             # Number of Gaussian components per slice
        init_gain: float = 0.01
    ):
        super().__init__()
        self.num_images = num_images
        self.H = height
        self.W = width
        self.K = K
        self.min_range = min_range
        self.max_range = max_range
        self.half_fov_rad = math.radians(hfov_deg / 2.0)

        # Precompute coordinate grids
        r_grid = torch.linspace(min_range, max_range, height)             # [H]
        th_grid = torch.linspace(-self.half_fov_rad, self.half_fov_rad, width)  # [W]
        self.register_buffer("r_grid", r_grid)
        self.register_buffer("th_grid", th_grid)

        # ----------------- a) Azimuth GMM Parameters (per row h) -----------------
        # Mixing logits: [N, H, K] -> softmax gives pi_{k,h}
        self.azimuth_pi_logits = nn.Parameter(torch.zeros(num_images, height, K))
        # Component means: [N, H, K] initialized across FOV
        init_az_means = torch.linspace(-self.half_fov_rad * 0.8, self.half_fov_rad * 0.8, K)
        self.azimuth_means = nn.Parameter(init_az_means.view(1, 1, K).repeat(num_images, height, 1))
        # Component log-stds: [N, H, K]
        self.azimuth_log_stds = nn.Parameter(torch.full((num_images, height, K), math.log(0.05)))
        # Gain g_h per range bin: [N, H] (in logit/log space for non-negativity)
        self.azimuth_log_gain = nn.Parameter(torch.full((num_images, height), math.log(init_gain)))

        # ----------------- b) Range GMM Parameters (per col w) -------------------
        # Mixing logits: [N, W, K] -> softmax gives \tilde{pi}_{k,w}
        self.range_pi_logits = nn.Parameter(torch.zeros(num_images, width, K))
        # Component means: [N, W, K] initialized across range window
        init_r_means = torch.linspace(min_range * 1.2, max_range * 0.8, K)
        self.range_means = nn.Parameter(init_r_means.view(1, 1, K).repeat(num_images, width, 1))
        # Component log-stds: [N, W, K]
        self.range_log_stds = nn.Parameter(torch.full((num_images, width, K), math.log(0.2)))
        # Gain \tilde{g}_w per azimuth beam: [N, W]
        self.range_log_gain = nn.Parameter(torch.full((num_images, width), math.log(init_gain)))

    def forward(self, img_idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            img_idx: Tensor containing current frame index (scalar or [1])
        Returns:
            N_total: Total combined noise [H, W]
            N_theta: Azimuth noise component [H, W]
            N_r: Range noise component [H, W]
        """
        idx = img_idx.squeeze().long()

        # 1. Compute Azimuth Noise N_theta(h, w) - Equation (18)
        # pi: [H, K], means: [H, K], stds: [H, K]
        pi_az = F.softmax(self.azimuth_pi_logits[idx], dim=-1)
        mu_az = self.azimuth_means[idx]
        sigma_az = torch.exp(self.azimuth_log_stds[idx]).clamp(min=1e-4)
        g_h = torch.exp(self.azimuth_log_gain[idx]).unsqueeze(-1)  # [H, 1]

        # BroadCast: theta_w [1, W, 1] vs mu_az [H, 1, K]
        th_diff = self.th_grid.view(1, self.W, 1) - mu_az.unsqueeze(1)  # [H, W, K]
        az_gaussians = torch.exp(-0.5 * (th_diff / sigma_az.unsqueeze(1)) ** 2)  # [H, W, K]
        N_theta = g_h * torch.sum(pi_az.unsqueeze(1) * az_gaussians, dim=-1)  # [H, W]

        # 2. Compute Range Noise N_r(h, w) - Equation (19)
        # pi_r: [W, K], means: [W, K], stds: [W, K]
        pi_r = F.softmax(self.range_pi_logits[idx], dim=-1)
        mu_r = self.range_means[idx]
        sigma_r = torch.exp(self.range_log_stds[idx]).clamp(min=1e-4)
        g_w = torch.exp(self.range_log_gain[idx]).unsqueeze(0)  # [1, W]

        # BroadCast: r_h [H, 1, 1] vs mu_r [1, W, K]
        r_diff = self.r_grid.view(self.H, 1, 1) - mu_r.unsqueeze(0)  # [H, W, K]
        r_gaussians = torch.exp(-0.5 * (r_diff / sigma_r.unsqueeze(0)) ** 2)  # [H, W, K]
        N_r = g_w * torch.sum(pi_r.unsqueeze(0) * r_gaussians, dim=-1)  # [H, W]

        # Total noise
        N_total = N_theta + N_r
        return N_total, N_theta, N_r

@dataclass
class Config:
    # =========================================================================
    # 1. PATHS (Passed from .sh script)
    # =========================================================================
    data_dir: str = "/home/guilherme/git/sonarsplat_dataset/sonarsplat_dataset/UM_dataset_matlab/data/wood_tablev2"
    result_dir: str = "/home/guilherme/git/sonarsplat_dataset/sonarsplat_dataset/UM_dataset_matlab/data/wood_tablev2/results_sonar_render/train_all_params"
    ckpt: Optional[List[str]] = None

   # =========================================================================
    # 2. GENERAL TRAINING & DATASET SETTINGS
    # =========================================================================
    train: bool = True
    disable_viewer: bool = True
    render_eval: bool = True
    wandb: bool = False
    port: int = 8080
    tb_every: int = 100
    tb_save_image: bool = True

    batch_size: int = 1
    steps_scaler: float = 1.0
    max_steps: int = 80_000
    eval_steps: List[int] = field(default_factory=lambda: list(range(1000, 80_001, 1000)))
    save_steps: List[int] = field(default_factory=lambda: list(range(1000, 80_001, 1000)))

    data_factor: int = 1
    test_every: int = 4          # Restored to 4 (matches original train_render.sh)
    global_scale: float = 1.0
    normalize_world_space: bool = False
    camera_model: Literal["pinhole", "ortho", "fisheye"] = "ortho"
    apply_mask: bool = False
    override_max_range: float = -1
    start_from_frame: int = 0    # Restored to 0
    end_at_frame: int = 10_000
    skip_frames: int = 1
    range_clear_start: int = 800
    range_clear_end: int = 0
    dset_keep_only_first_image: bool = False

    # =========================================================================
    # 3. INITIALIZATION & GAUSSIAN STRATEGY SETTINGS
    # =========================================================================
    init_type: str = "predefined"         # Options: "predefined" (from sonar images), "ply" (from .ply file), "random"
    init_ply_path: Optional[str] = None   # Path to .ply file when init_type="ply" (defaults to <data_dir>/init_points.ply if None)
    init_num_pts: int = 300_000           # Dense point cloud to represent fine pixel-level speckle grains
    init_extent: float = 1.0
    init_opa: float = 0.5
    init_scale: float = 0.005             # Small 1-pixel footprint so Gaussians form sharp speckle grains instead of smooth blobs
    init_threshold: float = 0.02          # Low threshold so dark background floor is densely populated with speckle Gaussians
    img_threshold: float = 0.0
    randomize_elevation: bool = True
    num_random_points: int = 15_000       # Extra ambient points across the volume for background speckle
    sh_degree: int = 3                    # High angular capacity so Gaussians can model view-dependent coherent speckle
    sh_degree_interval: int = 500         # Unlock SH degree 3 by step 1,500
    near_plane: float = -10.0
    far_plane: float = 10.0
    intermediate_azimuth_resolution: float = 0.05

    strategy: Union[DefaultStrategy, MCMCStrategy, PruneOnlyStrategy] = field(
        default_factory=lambda: PruneOnlyStrategy(
            prune_opa=0.005,              # Very low so subtle background speckle Gaussians are NOT deleted
            prune_scale3d=0.02,           # Prune wide blurry Gaussians; keep only sharp micro-splats
            refine_start_iter=500,
            refine_stop_iter=20_000,
            refine_every=500,
            verbose=True,
        )
    )

    # Elevation Sampling (ESDS)
    elevate_start_step: int = 0
    elevate_end_step: int = 2_500
    elevation_sampling_every: int = 1000
    elevate_loss_select: int = 80
    elevate_num_samples: int = 4
    elevate_sampling_duty_cycle: float = 0.2

    # =========================================================================
    # 4. LOSS WEIGHTS & PRIORS
    # =========================================================================
    ssim_lambda: float = 0.15
    tv_weight: float = 0.0                # MUST BE 0.0: TV loss directly erases speckle noise!
    edge_weight: float = 0.05             # Preserves crisp pixel-to-pixel speckle transitions
    speckle_weight: float = 0.35          # Forces local high-frequency speckle variance & roughness to match GT
    max_size_prior_weight: float = 60.0   # Prevents Gaussians from expanding into smooth low-pass filters
    opacity_supervision_start_step: int = 0
    opacity_supervision_end_step: int = 40_000
    opacity_supervision_weight: float = 0.0
    opacity_supervision_thresh: float = 0.12
    opacity_prior_weight: float = 0.0
    opacity_penalty_weight: float = 1.0
    opacity_reg: float = 0.0
    scale_reg: float = 0.0
    color_prior_weight: float = 0.0
    color_prior_asym: float = 0.08
    sat_region_prior_weight: float = 0.0
    sat_bg_prior_weight: float = 0.0
    sat_sparsity_prior_weight: float = 0.0
    sat_thresh: float = 0.0               # 0.0 so the entire dark background speckle floor is supervised

    # =========================================================================
    # 5. BASE SONARSPLAT STREAK SETTINGS
    # =========================================================================
    streak_start_step: int = 40_000
    streak_end_step: int = 80_000
    streak_interval: int = 1000
    streak_interval_ratio: float = 0.6
    skip_streak: bool = False

    # =========================================================================
    # 6. TRAINABLE PARAMETERS & STEP SCHEDULES [start_step, end_step)
    # =========================================================================
    train_means: bool = True
    means_start_step: int = 0
    means_end_step: int = 80_000

    train_scales: bool = True
    scales_start_step: int = 0
    scales_end_step: int = 80_000

    train_quats: bool = True
    quats_start_step: int = 0
    quats_end_step: int = 80_000
    lr_quats: float = 2e-3

    train_opacities: bool = True
    opacities_start_step: int = 0
    opacities_end_step: int = 80_000

    train_sh: bool = True
    sh_start_step: int = 0
    sh_end_step: int = 80_000

    train_sat_prob: bool = False
    sat_prob_start_step: int = 5000
    sat_prob_end_step: int = 80_000

    # --- A) Lambertian Model: Iss = k * cos^m(alpha) ---
    enable_lambertian: bool = True
    train_k: bool = True
    k_start_step: int = 0
    k_end_step: int = 80_000

    train_m: bool = False
    m_start_step: int = 0
    m_end_step: int = 80_000

    fixed_k_value: float = 0.1
    fixed_m_value: float = 2.0
    lr_k: float = 5e-2
    lr_m: float = 5e-3

    # --- B) HoloOcean Range Diffusion ---
    enable_range_diffusion: bool = False
    train_range_diffusion: bool = False
    range_diffusion_start_step: int = 0
    range_diffusion_end_step: int = max_steps
    lr_range_diffusion: float = 5e-3
    fixed_diff_lambda: float = 10.0
    deterministic_diffusion_in_eval: bool = True

    # --- C) HoloOcean Azimuth Streaking ---
    enable_holo_azimuth_streak: bool = False
    train_holo_azimuth_streak: bool = False
    holo_azimuth_streak_start_step: int = 0
    holo_azimuth_streak_end_step: int = max_steps
    lr_holo_azimuth_streak: float = 5e-3
    holo_azimuth_mode: Literal["bright", "dark", "both"] = "both"

    # --- D) Range Streak / Range Artifact Modeling ---
    enable_range_streak: bool = False
    train_range_streak: bool = False
    range_streak_start_step: int = 0
    range_streak_end_step: int = max_steps
    lr_range_streak: float = 5e-3
    range_streak_mode: Literal["bright", "dark", "both"] = "both"

    # --- E) NAS-GS GMM Noise Module (KEEP FALSE so it doesn't steal 3D Gaussian signal!) ---
    enable_gmm_noise: bool = False
    train_gmm_noise: bool = False
    gmm_start_step: int = 1000
    gmm_end_step: int = 20_000

    # =========================================================================
    # 7. MISC / VIEWER / TRAJECTORY OPTIONS
    # =========================================================================
    compression: Optional[Literal["png"]] = None
    render_traj_path: str = "unchanged"
    render_traj_interp_val: int = 1
    render_traj_amplitude: float = 0.25
    render_traj_freq: float = 10.0
    viz_samples: bool = False
    viz_gaussians: bool = False
    percent_select_true: float = 0.2
    num_rand: int = 1000
    packed: bool = False
    sparse_grad: bool = False
    visible_adam: bool = False
    antialiased: bool = False
    random_bkgd: bool = True
    pose_opt: bool = False
    pose_opt_lr: float = 1e-5
    pose_opt_reg: float = 1e-6
    pose_noise: float = 0.0
    lpips_net: Literal["vgg", "alex"] = "alex"

    def adjust_steps(self, factor: float):
        self.eval_steps = [int(i * factor) for i in self.eval_steps]
        self.save_steps = [int(i * factor) for i in self.save_steps]
        self.max_steps = int(self.max_steps * factor)
        self.sh_degree_interval = int(self.sh_degree_interval * factor)

        for attr in [
            "means_start_step", "means_end_step",
            "scales_start_step", "scales_end_step",
            "quats_start_step", "quats_end_step",
            "opacities_start_step", "opacities_end_step",
            "sh_start_step", "sh_end_step",
            "sat_prob_start_step", "sat_prob_end_step",
            "k_start_step", "k_end_step",
            "m_start_step", "m_end_step",
            "range_diffusion_start_step", "range_diffusion_end_step",
            "holo_azimuth_streak_start_step", "holo_azimuth_streak_end_step",
            "range_streak_start_step", "range_streak_end_step",
            "gmm_start_step", "gmm_end_step",
        ]:
            setattr(self, attr, int(getattr(self, attr) * factor))

        strategy = self.strategy
        if isinstance(strategy, DefaultStrategy):
            strategy.refine_start_iter = int(strategy.refine_start_iter * factor)
            strategy.refine_stop_iter = int(strategy.refine_stop_iter * factor)
            strategy.reset_every = int(strategy.reset_every * factor)
            strategy.refine_every = int(strategy.refine_every * factor)
        elif isinstance(strategy, MCMCStrategy):
            strategy.refine_start_iter = int(strategy.refine_start_iter * factor)
            strategy.refine_stop_iter = int(strategy.refine_stop_iter * factor)
            strategy.refine_every = int(strategy.refine_every * factor)
        elif isinstance(strategy, PruneOnlyStrategy):
            strategy.refine_start_iter = int(strategy.refine_start_iter * factor)
            strategy.refine_stop_iter = int(strategy.refine_stop_iter * factor)
            strategy.refine_every = int(strategy.refine_every * factor)
        else:
            assert_never(strategy)

def create_splats_with_optimizers(
    parser: SonarSensorDataParser,
    init_type: str = "predefined",
    init_num_pts: int = 100_000,
    init_extent: float = 1.0,
    init_opacity: float = 0.1,
    init_scale: float = 0.05,
    scene_scale: float = 1.0,
    sh_degree: int = 3,
    sparse_grad: bool = False,
    visible_adam: bool = False,
    batch_size: int = 1,
    device: str = "cuda",
    world_rank: int = 0,
    world_size: int = 1,
    cfg: Config = None,
) -> Tuple[torch.nn.ParameterDict, Dict[str, torch.optim.Optimizer]]:
    
    init_normals = None
    if init_type == "predefined":
        points = torch.from_numpy(parser.points).float()
        rgbs = torch.from_numpy(parser.points_rgb).float()
    elif init_type == "ply":
        ply_path = (
            cfg.init_ply_path
            if (cfg is not None and cfg.init_ply_path)
            else os.path.join(parser.data_dir, "init_points.ply")
        )
        print(f"\033[36mLoading initial Gaussian point cloud from PLY: {ply_path}\033[0m")
        pts_np, norms_np, rgbs_np = load_ply_point_cloud(ply_path)
        points = torch.from_numpy(pts_np).float()
        if rgbs_np is not None:
            rgbs = torch.from_numpy(rgbs_np).float()
        else:
            rgbs = torch.full_like(points, 0.5)
        if norms_np is not None:
            init_normals = torch.from_numpy(norms_np).float()
    elif init_type == "random":
        points = (
            init_extent
            * scene_scale
            * 0.9
            / 2.0
            * (torch.rand((init_num_pts, 3)) * 2 - 1)
        )
        points[:, 2] = 0
        rgbs = torch.rand((init_num_pts, 3))
    else:
        raise ValueError("Please specify a correct init_type: predefined, ply, or random")

    scales = torch.ones_like(points)
    scales = torch.log(scales * init_scale)

    points = points[world_rank::world_size]
    rgbs = rgbs[world_rank::world_size]
    scales = scales[world_rank::world_size]

    N = points.shape[0]
    if init_normals is not None:
        init_normals = init_normals[world_rank::world_size]
        quats = normals_to_quats(init_normals)
    else:
        quats = torch.rand((N, 4))
    opacities = torch.logit(torch.full((N,), init_opacity))
    sat_probability = torch.full((N,), -10.0, dtype=torch.float32)

    # 1. Lambertian parameters (k_raw, m_raw)
    init_k_raw = torch.zeros((N, 1), dtype=torch.float32)
    init_m_raw = torch.zeros((N, 1), dtype=torch.float32)

    # 2. HoloOcean Range Diffusion parameter (diff_lambda_raw)
    # Initialized around lambda = 10.0 -> minimal initial range smearing
    init_diff_lambda_raw = torch.full((N, 1), 10.0, dtype=torch.float32)

    # 3. HoloOcean Azimuth Streak & Range Streak parameters (per-Gaussian)
    # Initialized near 0 activation
    init_holo_streak_raw = torch.full((N, 1), 0.0, dtype=torch.float32)
    init_range_streak_prob = torch.full((N, 1), 0.0, dtype=torch.float32)

    lr_k = cfg.lr_k if cfg is not None else 1e-2
    lr_m = cfg.lr_m if cfg is not None else 1e-2
    lr_quats = cfg.lr_quats if cfg is not None else 2e-3
    lr_diff = cfg.lr_range_diffusion if cfg is not None else 1e-2
    lr_holo_az = cfg.lr_holo_azimuth_streak if cfg is not None else 2e-2
    lr_r_streak = cfg.lr_range_streak if cfg is not None else 2e-2

    params = [
        ("means", torch.nn.Parameter(points), 1.6e-4 * scene_scale),
        ("scales", torch.nn.Parameter(scales), 5e-3),
        ("quats", torch.nn.Parameter(quats), lr_quats),
        ("opacities", torch.nn.Parameter(opacities), 5e-2),
        ("sat_probability", torch.nn.Parameter(sat_probability), 2e-2),
        ("k_raw", torch.nn.Parameter(init_k_raw), lr_k),
        ("m_raw", torch.nn.Parameter(init_m_raw), lr_m),
        ("diff_lambda_raw", torch.nn.Parameter(init_diff_lambda_raw), lr_diff),
        ("holo_streak_raw", torch.nn.Parameter(init_holo_streak_raw), lr_holo_az),
        ("range_streak_probability", torch.nn.Parameter(init_range_streak_prob), lr_r_streak),
    ]

    colors = torch.zeros((N, (sh_degree + 1) ** 2, 3))
    colors[:, 0, :] = rgb_to_sh(rgbs)
    params.append(("sh0", torch.nn.Parameter(colors[:, :1, :]), 2.5e-2))
    params.append(("shN", torch.nn.Parameter(colors[:, 1:, :]), 2.5e-2 / 4.0))

    splats = torch.nn.ParameterDict({n: v for n, v, _ in params}).to(device)

    BS = batch_size * world_size
    if sparse_grad:
        optimizer_class = torch.optim.SparseAdam
    elif visible_adam:
        optimizer_class = SelectiveAdam
    else:
        optimizer_class = torch.optim.Adam

    # Register all splat keys in optimizers so gsplat strategy & ESDS can resize them safely
    optimizers = {
        name: optimizer_class(
            [{"params": splats[name], "lr": lr * math.sqrt(BS), "name": name}],
            eps=1e-15 / math.sqrt(BS),
            betas=(1 - BS * (1 - 0.9), 1 - BS * (1 - 0.999)),
        )
        for name, _, lr in params
    }
    return splats, optimizers

class Runner:
    """Engine for training and testing."""

    def __init__(
        self, local_rank: int, world_rank: int, world_size: int, cfg: Config
    ) -> None:
        set_random_seed(42 + local_rank)

        self.cfg = cfg
        self.world_rank = world_rank
        self.local_rank = local_rank
        self.world_size = world_size
        self.device = f"cuda:{local_rank}"

        os.makedirs(cfg.result_dir, exist_ok=True)
        self.ckpt_dir = f"{cfg.result_dir}/ckpts"
        os.makedirs(self.ckpt_dir, exist_ok=True)
        self.stats_dir = f"{cfg.result_dir}/stats"
        os.makedirs(self.stats_dir, exist_ok=True)
        self.render_dir = f"{cfg.result_dir}/renders"
        os.makedirs(self.render_dir, exist_ok=True)

        self.writer = SummaryWriter(log_dir=f"{cfg.result_dir}/tb")

        self.parser = SonarSensorDataParser(
            data_dir=cfg.data_dir,
            factor=cfg.data_factor,
            normalize=cfg.normalize_world_space,
            test_every=cfg.test_every,
            override_max_range=cfg.override_max_range,
            num_init_samples=cfg.init_num_pts,
            init_threshold=cfg.init_threshold,
            img_threshold=cfg.img_threshold,
            num_random_points=cfg.num_random_points,
            render_dir=self.render_dir,
            randomize_elevation=cfg.randomize_elevation,
            skip_frames=cfg.skip_frames,
            range_clear_start=cfg.range_clear_start,
            range_clear_end=cfg.range_clear_end,
            start_from_frame=cfg.start_from_frame,
            end_at_frame=cfg.end_at_frame,
            apply_mask=cfg.apply_mask,
            dset_keep_only_first_image=cfg.dset_keep_only_first_image,
            init_from_images=(cfg.init_type == "predefined"),
        )
        self.trainset = SonarSensorDataset(self.parser, split="train")
        self.valset = SonarSensorDataset(self.parser, split="val")

        height, width = list(self.parser.imsize_dict.values())[0]
        self.noise_model = SonarGMMNoiseModel(
            num_images=len(self.trainset),
            height=height,
            width=width,
            min_range=self.parser.min_range if hasattr(self.parser, "min_range") else 0.1,
            max_range=self.parser.max_range,
            hfov_deg=self.parser.hfov_deg,
            K=4,
            init_gain=0.01,
        ).to(self.device)

        self.noise_optimizer = torch.optim.Adam(
            self.noise_model.parameters(),
            lr=1e-3,
            weight_decay=1e-5,
        )

        print("\033[32mTrain set size: \033[0m", len(self.trainset))
        print("\033[32mVal set size: \033[0m", len(self.valset))
        self.scene_scale = self.parser.scene_scale * 1.1 * cfg.global_scale
        print("Scene scale:", self.scene_scale)

        self.splats, self.optimizers = create_splats_with_optimizers(
            self.parser,
            init_type=cfg.init_type,
            init_num_pts=cfg.init_num_pts,
            init_extent=cfg.init_extent,
            init_opacity=cfg.init_opa,
            init_scale=cfg.init_scale,
            scene_scale=self.scene_scale,
            sh_degree=cfg.sh_degree,
            sparse_grad=cfg.sparse_grad,
            visible_adam=cfg.visible_adam,
            batch_size=cfg.batch_size,
            device=self.device,
            world_rank=world_rank,
            world_size=world_size,
            cfg=cfg,
        )
        print("Model initialized. Number of GS:", len(self.splats["means"]))

        self.cfg.strategy.check_sanity(self.splats, self.optimizers)

        if isinstance(self.cfg.strategy, DefaultStrategy):
            self.strategy_state = self.cfg.strategy.initialize_state(
                scene_scale=self.scene_scale
            )
        elif isinstance(self.cfg.strategy, MCMCStrategy):
            self.strategy_state = self.cfg.strategy.initialize_state()
        elif isinstance(self.cfg.strategy, PruneOnlyStrategy):
            self.strategy_state = self.cfg.strategy.initialize_state(
                scene_scale=self.scene_scale
            )
        else:
            assert_never(self.cfg.strategy)

        self.compression_method = None
        if cfg.compression is not None:
            if cfg.compression == "png":
                self.compression_method = PngCompression()
            else:
                raise ValueError(f"Unknown compression strategy: {cfg.compression}")

        self.pose_optimizers = []
        if cfg.pose_opt:
            self.pose_adjust = CameraOptModule(len(self.trainset)).to(self.device)
            self.pose_adjust.zero_init()
            self.pose_optimizers = [
                torch.optim.Adam(
                    self.pose_adjust.parameters(),
                    lr=cfg.pose_opt_lr * math.sqrt(cfg.batch_size),
                    weight_decay=cfg.pose_opt_reg,
                )
            ]
            if world_size > 1:
                self.pose_adjust = DDP(self.pose_adjust)

        if cfg.pose_noise > 0.0:
            self.pose_perturb = CameraOptModule(len(self.trainset)).to(self.device)
            self.pose_perturb.random_init(cfg.pose_noise)
            if world_size > 1:
                self.pose_perturb = DDP(self.pose_perturb)

        self.bil_grid_optimizers = []

        self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(self.device)
        self.psnr = PeakSignalNoiseRatio(data_range=1.0).to(self.device)

        if cfg.lpips_net == "alex":
            self.lpips = LearnedPerceptualImagePatchSimilarity(
                net_type="alex", normalize=True
            ).to(self.device)
        elif cfg.lpips_net == "vgg":
            self.lpips = LearnedPerceptualImagePatchSimilarity(
                net_type="vgg", normalize=False
            ).to(self.device)
        else:
            raise ValueError(f"Unknown LPIPS network: {cfg.lpips_net}")

        if not self.cfg.disable_viewer:
            self.server = viser.ViserServer(port=cfg.port, verbose=False)
            self.viewer = nerfview.Viewer(
                server=self.server,
                render_fn=self._viewer_render_fn,
                mode="training",
            )

    def is_param_active(self, name: str, step: int) -> bool:
        """Returns True if parameter `name` is enabled and within its [start_step, end_step) window."""
        cfg = self.cfg
        schedule = {
            "means": (cfg.train_means, cfg.means_start_step, cfg.means_end_step),
            "scales": (cfg.train_scales, cfg.scales_start_step, cfg.scales_end_step),
            "quats": (cfg.train_quats, cfg.quats_start_step, cfg.quats_end_step),
            "opacities": (cfg.train_opacities, cfg.opacities_start_step, cfg.opacities_end_step),
            "sh0": (cfg.train_sh, cfg.sh_start_step, cfg.sh_end_step),
            "shN": (cfg.train_sh, cfg.sh_start_step, cfg.sh_end_step),
            "sat_probability": (cfg.train_sat_prob, cfg.sat_prob_start_step, cfg.sat_prob_end_step),
            "k_raw": (cfg.enable_lambertian and cfg.train_k, cfg.k_start_step, cfg.k_end_step),
            "m_raw": (cfg.enable_lambertian and cfg.train_m, cfg.m_start_step, cfg.m_end_step),
            "diff_lambda_raw": (
                cfg.enable_range_diffusion and cfg.train_range_diffusion,
                cfg.range_diffusion_start_step,
                cfg.range_diffusion_end_step,
            ),
            "holo_streak_raw": (
                cfg.enable_holo_azimuth_streak and cfg.train_holo_azimuth_streak,
                cfg.holo_azimuth_streak_start_step,
                cfg.holo_azimuth_streak_end_step,
            ),
            "range_streak_probability": (
                cfg.enable_range_streak and cfg.train_range_streak,
                cfg.range_streak_start_step,
                cfg.range_streak_end_step,
            ),
            "gmm_noise": (cfg.enable_gmm_noise and cfg.train_gmm_noise, cfg.gmm_start_step, cfg.gmm_end_step),
        }
        if name not in schedule:
            return True
        enabled, start_s, end_s = schedule[name]
        return enabled and (start_s <= step < end_s)

    def apply_holoocean_streak_transform(
        self, img: Tensor, streak_weight: Tensor, mode: str
    ) -> Tensor:
        """
        Applies HoloOcean's nonlinear streaking equations (Section III-E, Eqs. 14 & 15):
          - Eq. 14 (Bright Streaking):      I_hat = 1 - (1 - I)^2
          - Eq. 15 (Dark Gain Reduction):   I_hat = I^2
        """
        img_clamped = torch.clamp(img, 0.0, 1.0)
        i_bright = 1.0 - (1.0 - img_clamped) ** 2  # HoloOcean Eq. (14)
        i_dark = img_clamped ** 2                  # HoloOcean Eq. (15)

        if mode == "bright":
            w = torch.clamp(streak_weight, 0.0, 1.0)
            return (1.0 - w) * img_clamped + w * i_bright
        elif mode == "dark":
            w = torch.clamp(streak_weight, 0.0, 1.0)
            return (1.0 - w) * img_clamped + w * i_dark
        else:
            # "both": streak_weight in [-1, 1] -> positive = bright (Eq. 14), negative = dark (Eq. 15)
            w_pos = F.relu(streak_weight).clamp(0.0, 1.0)
            w_neg = F.relu(-streak_weight).clamp(0.0, 1.0)
            out = (1.0 - w_pos - w_neg) * img_clamped + w_pos * i_bright + w_neg * i_dark
            return torch.clamp(out, 0.0, 1.0)

    def rasterize_splats(
        self,
        camtoworlds: Tensor,
        Ks: Tensor,
        width: int,
        height: int,
        masks: Optional[Tensor] = None,
        use_polar: bool = False,
        step: int = 0,
        is_eval: bool = False,
        **kwargs,
    ) -> Tuple[Tensor, Dict]:
        means = self.splats["means"]
        quats = self.splats["quats"]
        scales = torch.exp(self.splats["scales"])
        opacities = torch.sigmoid(self.splats["opacities"])
        sat_probability = torch.sigmoid(self.splats["sat_probability"])
        image_ids = kwargs.pop("image_ids", None)
        colors = torch.cat([self.splats["sh0"], self.splats["shN"]], 1)

        sensor_pos = camtoworlds[0, :3, 3]
        ray_dir = F.normalize(means - sensor_pos, p=2, dim=-1, eps=1e-7)

        # ---------------------------------------------------------------------
        # 1. Lambertian Backscattering Model: Iss = k * cos^m(alpha)
        # ---------------------------------------------------------------------
        if self.cfg.enable_lambertian:
            normals = quat_to_normal(quats)
            cos_alpha = torch.sum(normals * -ray_dir, dim=-1, keepdim=True).abs()
            cos_alpha = torch.clamp(cos_alpha, min=1e-4, max=1.0)

            if self.cfg.train_k and step >= self.cfg.k_start_step:
                k = torch.sigmoid(self.splats["k_raw"])
            else:
                k = torch.full_like(self.splats["k_raw"], self.cfg.fixed_k_value)

            if self.cfg.train_m and step >= self.cfg.m_start_step:
                m = 1.0 + torch.sigmoid(self.splats["m_raw"])  # Bounded in [1.0, 2.0]
            else:
                m = torch.full_like(self.splats["m_raw"], self.cfg.fixed_m_value)

            Iss = k * torch.pow(cos_alpha, m)  # [N, 1]
            colors = colors * Iss.unsqueeze(1)

        # ---------------------------------------------------------------------
        # 2. HoloOcean Range Diffusion (Section III-D, Eqs. 7 & 8)
        #    r_tilde = r + w^r,  w^r ~ Exp(lambda)
        #    I_tilde = I * exp(-lambda * w^r)
        # ---------------------------------------------------------------------
        if self.cfg.enable_range_diffusion and step >= self.cfg.range_diffusion_start_step:
            if self.cfg.train_range_diffusion:
                # lambda > 0: rate of exponential decay
                diff_lambda = F.softplus(self.splats["diff_lambda_raw"]) + 0.5  # [N, 1]
            else:
                diff_lambda = torch.full_like(
                    self.splats["diff_lambda_raw"], self.cfg.fixed_diff_lambda
                )

            if is_eval and self.cfg.deterministic_diffusion_in_eval:
                # Expected value E[w^r] = 1 / lambda -> exp(-lambda * E[w^r]) = exp(-1)
                u_exp = torch.ones_like(diff_lambda)
            else:
                # Reparameterized sampling: w^r = -ln(U) / lambda where U ~ Uniform(0, 1)
                u_rand = torch.rand_like(diff_lambda).clamp(min=1e-6, max=1.0 - 1e-6)
                u_exp = -torch.log(u_rand)

            w_r = u_exp / diff_lambda  # Positive range delay w^r >= 0 (Eq. 7)
            # Perturb 3D Gaussian positions strictly outward along the acoustic ray
            means = means + w_r * ray_dir
            # Attenuate intensity by exp(-lambda * w^r) (Eq. 8)
            diffusion_attenuation = torch.exp(-diff_lambda * w_r)  # [N, 1]
            colors = colors * diffusion_attenuation.unsqueeze(1)

        # ---------------------------------------------------------------------
        # 3. Primary Sonar Rasterization
        # ---------------------------------------------------------------------
        rasterize_mode = "antialiased" if self.cfg.antialiased else "classic"
        render_powers, info = _sonar_rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            max_range=self.parser.max_range,
            sat_probability=sat_probability,
            colors=colors,
            viewmats=torch.linalg.inv(camtoworlds),
            Ks=Ks,
            width=width,
            height=height,
            packed=self.cfg.packed,
            sph=True,
            rasterize_mode=rasterize_mode,
            distributed=self.world_size > 1,
            camera_model=self.cfg.camera_model,
            **kwargs,
        )

        # ---------------------------------------------------------------------
        # 4. Per-Gaussian HoloOcean Azimuth Streaking (Eqs. 14 & 15)
        #    & Range Streaking (Along-Range Artifact)
        # ---------------------------------------------------------------------
        use_holo_az = (
            self.cfg.enable_holo_azimuth_streak
            and step >= self.cfg.holo_azimuth_streak_start_step
        )
        use_range_st = (
            self.cfg.enable_range_streak
            and step >= self.cfg.range_streak_start_step
        )

        if use_holo_az or use_range_st:
            # Map per-Gaussian streak parameters to [0, 1] so they can be splatted
            if self.cfg.holo_azimuth_mode == "both":
                # Map [-1, 1] into [0, 1] for non-negative rasterization, then unpack
                az_param = 0.5 * (torch.tanh(self.splats["holo_streak_raw"]) + 1.0)
            else:
                az_param = torch.sigmoid(self.splats["holo_streak_raw"])

            if self.cfg.range_streak_mode == "both":
                rng_param = 0.5 * (torch.tanh(self.splats["range_streak_probability"]) + 1.0)
            else:
                rng_param = torch.sigmoid(self.splats["range_streak_probability"])

            # Pack into 3-channel SH0-free tensor for direct linear splatting
            aux_colors = torch.cat(
                [az_param, rng_param, torch.zeros_like(az_param)], dim=-1
            ).unsqueeze(1)  # [N, 1, 3]

            aux_kwargs = dict(kwargs)
            aux_kwargs["sh_degree"] = 0
            _, aux_info = _sonar_rasterization(
                means=means.detach(),
                quats=quats.detach(),
                scales=scales.detach(),
                opacities=opacities.detach(),
                max_range=self.parser.max_range,
                sat_probability=torch.zeros_like(sat_probability),
                colors=aux_colors,
                viewmats=torch.linalg.inv(camtoworlds),
                Ks=Ks,
                width=width,
                height=height,
                packed=self.cfg.packed,
                sph=True,
                rasterize_mode=rasterize_mode,
                distributed=self.world_size > 1,
                camera_model=self.cfg.camera_model,
                **aux_kwargs,
            )

            # Extract splatted 2D parameter maps from unsaturated_returns
            aux_map = aux_info["unsaturated_returns"]  # [1, H, W, 3] or [1, H, W]
            if aux_map.ndim == 4 and aux_map.shape[-1] >= 2:
                az_map = aux_map[..., 0:1]
                rng_map = aux_map[..., 1:2]
            else:
                az_map = aux_map.unsqueeze(-1) if aux_map.ndim == 3 else aux_map
                rng_map = az_map

            # A) HoloOcean Azimuth Streaking (aggregated across azimuth dimension per range row)
            if use_holo_az:
                if self.cfg.holo_azimuth_mode == "both":
                    az_signed = (az_map - 0.5) * 2.0
                else:
                    az_signed = az_map
                # Mean streak activation across azimuth column dimension -> broadcast along row
                row_streak = az_signed.mean(dim=2, keepdim=True)
                render_powers = self.apply_holoocean_streak_transform(
                    render_powers, row_streak, self.cfg.holo_azimuth_mode
                )

            # B) Range Streaking (aggregated across range dimension per azimuth column)
            if use_range_st:
                if self.cfg.range_streak_mode == "both":
                    rng_signed = (rng_map - 0.5) * 2.0
                else:
                    rng_signed = rng_map
                # Mean streak activation along range row dimension -> broadcast along column
                col_streak = rng_signed.mean(dim=1, keepdim=True)
                render_powers = self.apply_holoocean_streak_transform(
                    render_powers, col_streak, self.cfg.range_streak_mode
                )

        render_powers = torch.clamp(render_powers, 0.0, 1.0)
        if masks is not None:
            render_powers[~masks] = 0
        return render_powers, info

    def train(self):
        cfg = self.cfg
        device = self.device
        world_rank = self.world_rank
        world_size = self.world_size

        if world_rank == 0:
            with open(f"{cfg.result_dir}/cfg.yml", "w") as f:
                yaml.dump(vars(cfg), f)

        max_steps = cfg.max_steps
        init_step = 0

        # Exponentially decay all active splat parameters so they stabilize in late training
        schedulers = [
            torch.optim.lr_scheduler.ExponentialLR(
                self.optimizers["means"], gamma=0.01 ** (1.0 / max_steps)
            ),
            torch.optim.lr_scheduler.ExponentialLR(
                self.optimizers["opacities"], gamma=0.05 ** (1.0 / max_steps)
            ),
            torch.optim.lr_scheduler.ExponentialLR(
                self.optimizers["scales"], gamma=0.05 ** (1.0 / max_steps)
            ),
            torch.optim.lr_scheduler.ExponentialLR(
                self.optimizers["quats"], gamma=0.05 ** (1.0 / max_steps)
            ),
            torch.optim.lr_scheduler.ExponentialLR(
                self.optimizers["sh0"], gamma=0.05 ** (1.0 / max_steps)
            ),
        ]
        if "shN" in self.optimizers:
            schedulers.append(
                torch.optim.lr_scheduler.ExponentialLR(
                    self.optimizers["shN"], gamma=0.05 ** (1.0 / max_steps)
                )
            )
        if cfg.pose_opt:
            schedulers.append(
                torch.optim.lr_scheduler.ExponentialLR(
                    self.pose_optimizers[0], gamma=0.01 ** (1.0 / max_steps)
                )
            )

        trainloader = torch.utils.data.DataLoader(
            self.trainset,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=4,
            persistent_workers=True,
            pin_memory=True,
        )
        trainloader_iter = iter(trainloader)

        print("-" * 100)
        print(f"Data Dir:                   {cfg.data_dir}")
        print(f"Result Dir:                 {cfg.result_dir}")
        print(f"Init Type:                  {cfg.init_type}" + (f" ({cfg.init_ply_path or os.path.join(cfg.data_dir, 'init_points.ply')})" if cfg.init_type == "ply" else ""))
        print(f"Lambertian enabled:         {cfg.enable_lambertian} (train_k={cfg.train_k}, train_m={cfg.train_m})")
        print(f"HoloOcean Range Diffusion:  {cfg.enable_range_diffusion} (steps {cfg.range_diffusion_start_step} -> {cfg.range_diffusion_end_step})")
        print(f"HoloOcean Azimuth Streak:   {cfg.enable_holo_azimuth_streak} (mode={cfg.holo_azimuth_mode}, steps {cfg.holo_azimuth_streak_start_step} -> {cfg.holo_azimuth_streak_end_step})")
        print(f"Range Streak Artifact:      {cfg.enable_range_streak} (mode={cfg.range_streak_mode}, steps {cfg.range_streak_start_step} -> {cfg.range_streak_end_step})")
        print(f"GMM Noise enabled:          {cfg.enable_gmm_noise} (steps {cfg.gmm_start_step} -> {cfg.gmm_end_step})")
        print("-" * 100)

        global_tic = time.time()
        pbar = tqdm.tqdm(range(init_step, max_steps))
        for step in pbar:
            if not cfg.disable_viewer:
                while self.viewer.state.status == "paused":
                    time.sleep(0.01)
                self.viewer.lock.acquire()
                tic = time.time()

            try:
                data = next(trainloader_iter)
            except StopIteration:
                trainloader_iter = iter(trainloader)
                data = next(trainloader_iter)

            sat_state = (
                (step > cfg.streak_start_step)
                & (step < cfg.streak_end_step)
                & (cfg.skip_streak)
            )

            camtoworlds = camtoworlds_gt = data["camtoworld"].to(device)
            Ks = data["K"].to(device)
            pixels = data["image"].to(device)
            num_train_rays_per_step = (
                pixels.shape[0] * pixels.shape[1] * pixels.shape[2]
            )
            image_ids = data["image_id"].to(device)
            masks = data["mask"].to(device) if "mask" in data else None
            near_plane = data["near_plane"].to(device)
            far_plane = data["far_plane"].to(device)

            height, width = pixels.shape[1:3]

            if cfg.pose_noise:
                camtoworlds = self.pose_perturb(camtoworlds, image_ids)

            if cfg.pose_opt:
                camtoworlds = self.pose_adjust(camtoworlds, image_ids)

            sh_degree_to_use = min(step // cfg.sh_degree_interval, cfg.sh_degree)

            renders, info = self.rasterize_splats(
                camtoworlds=camtoworlds,
                Ks=Ks,
                width=width,
                height=height,
                sh_degree=sh_degree_to_use,
                near_plane=near_plane,
                far_plane=far_plane,
                image_ids=image_ids,
                masks=masks,
                batch_per_iter=2000,
                step=step,
                is_eval=False,
            )

            # Squeeze out the trailing channel dimension to make it strictly [H, W]
            clean_out_img = renders[0].squeeze()

            if cfg.enable_gmm_noise and step >= cfg.gmm_start_step:
                noise_total, n_theta, n_r = self.noise_model(image_ids)
                # Ensure noise_total is also squeezed, though it usually defaults to [H, W]
                out_img = torch.clamp(clean_out_img + noise_total.squeeze(), 0.0, 1.0)
            else:
                out_img = clean_out_img

            self.cfg.strategy.step_pre_backward(
                params=self.splats,
                optimizers=self.optimizers,
                state=self.strategy_state,
                step=step,
                info=info,
            )

            # # --- NEW CLEAN PHOTOMETRIC MASKING ---
            # # Squeeze predictions and ground truth to strict 2D [H, W] maps
            # out_2d = out_img.squeeze()
            
            # gt_2d = pixels.squeeze()
            # if gt_2d.ndim == 3 and gt_2d.shape[-1] in [1, 3]:
            #     gt_2d = gt_2d[..., 0]
            # elif gt_2d.ndim == 3 and gt_2d.shape[0] in [1, 3]:
            #     gt_2d = gt_2d[0, ...]

            # # Create saturation mask directly in 2D
            # if sat_state or step > cfg.streak_end_step:
            #     sat_mask = torch.ones_like(gt_2d)
            # else:
            #     sat_mask = (gt_2d > cfg.sat_thresh).float()

            # pred_for_loss = sat_mask * out_2d
            # pixels_for_loss = sat_mask * gt_2d

            # # Reassign for subsequent steps (ESDS, TV loss, SSIM)
            # out_img = out_2d
            # pixels = pixels_for_loss

            # l1loss = F.l1_loss(pred_for_loss, pixels_for_loss)
            # # ---------------------------------------
            # max_size_loss = torch.mean(
            #     torch.relu(torch.exp(self.splats["scales"]) - cfg.init_scale)
            # )

            # if (
            #     step >= cfg.opacity_supervision_start_step
            #     and step <= cfg.opacity_supervision_end_step
            # ):
            #     opacity_gt_img = (
            #         pixels_for_loss > cfg.opacity_supervision_thresh
            #     ).float()
            #     opacity_pred = info["opacity_returns"].squeeze()
            #     opacity_supervision_loss = F.l1_loss(opacity_pred, opacity_gt_img)
            # else:
            #     opacity_supervision_loss = torch.tensor(0.0, device=device)

            # ssimloss = 1.0 - fused_ssim(
            #     pred_for_loss[None, None].repeat(1, 3, 1, 1),
            #     pixels[None, None].repeat(1, 3, 1, 1),
            #     padding="valid",
            # )

            # loss = (
            #     l1loss * (1.0 - cfg.ssim_lambda)
            #     + ssimloss * cfg.ssim_lambda
            #     + cfg.max_size_prior_weight * max_size_loss
            #     + cfg.opacity_supervision_weight * opacity_supervision_loss
            # )

                        # --- NEW CLEAN PHOTOMETRIC MASKING ---
            # Squeeze predictions and ground truth to strict 2D [H, W] maps
            out_2d = out_img.squeeze()
            
            gt_2d = pixels.squeeze()
            if gt_2d.ndim == 3 and gt_2d.shape[-1] in [1, 3]:
                gt_2d = gt_2d[..., 0]
            elif gt_2d.ndim == 3 and gt_2d.shape[0] in [1, 3]:
                gt_2d = gt_2d[0, ...]

            # Create saturation mask directly in 2D
            if sat_state or step > cfg.streak_end_step:
                sat_mask = torch.ones_like(gt_2d)
            else:
                sat_mask = (gt_2d > cfg.sat_thresh).float()

            pred_for_loss = sat_mask * out_2d
            pixels_for_loss = sat_mask * gt_2d

            # Reassign for subsequent steps (ESDS, TV loss, SSIM)
            out_img = out_2d
            pixels = pixels_for_loss

            # --- 1. Normalized Photometric L1 Loss (Smooths out variance) ---
            mask_count = sat_mask.sum().clamp(min=1.0)
            l1loss = torch.sum(torch.abs(pred_for_loss - pixels_for_loss)) / mask_count

            # --- 2. High-Frequency Edge/Gradient Loss (Drives Sharpness) ---
            pred_grad_r = pred_for_loss[1:, :] - pred_for_loss[:-1, :]
            gt_grad_r = pixels_for_loss[1:, :] - pixels_for_loss[:-1, :]
            pred_grad_az = pred_for_loss[:, 1:] - pred_for_loss[:, :-1]
            gt_grad_az = pixels_for_loss[:, 1:] - pixels_for_loss[:, :-1]

            grad_mask_r = sat_mask[1:, :] * sat_mask[:-1, :]
            grad_mask_az = sat_mask[:, 1:] * sat_mask[:, :-1]

            edge_loss = (
                torch.sum(torch.abs(pred_grad_r - gt_grad_r) * grad_mask_r) / grad_mask_r.sum().clamp(min=1.0)
                + torch.sum(torch.abs(pred_grad_az - gt_grad_az) * grad_mask_az) / grad_mask_az.sum().clamp(min=1.0)
            )
            # ---------------------------------------
            max_size_loss = torch.mean(
                torch.relu(torch.exp(self.splats["scales"]) - cfg.init_scale)
            )

            if (
                step >= cfg.opacity_supervision_start_step
                and step <= cfg.opacity_supervision_end_step
            ):
                opacity_gt_img = (
                    pixels_for_loss > cfg.opacity_supervision_thresh
                ).float()
                opacity_pred = info["opacity_returns"].squeeze()
                opacity_supervision_loss = F.l1_loss(opacity_pred, opacity_gt_img)
            else:
                opacity_supervision_loss = torch.tensor(0.0, device=device)

            ssimloss = 1.0 - fused_ssim(
                pred_for_loss[None, None].repeat(1, 3, 1, 1),
                pixels[None, None].repeat(1, 3, 1, 1),
                padding="valid",
            )

            # --- 3. Local Speckle Variance & Roughness Matching Loss ---
            # Decomposes pred and GT into local mean (3x3) and high-frequency speckle residual
            pred_4d = pred_for_loss[None, None]
            gt_4d = pixels_for_loss[None, None]
            pred_mean_3x3 = F.avg_pool2d(pred_4d, kernel_size=3, stride=1, padding=1)
            gt_mean_3x3 = F.avg_pool2d(gt_4d, kernel_size=3, stride=1, padding=1)

            # Local speckle standard deviation within 3x3 and 5x5 patches
            pred_std_3x3 = torch.sqrt(
                F.avg_pool2d((pred_4d - pred_mean_3x3) ** 2, kernel_size=3, stride=1, padding=1) + 1e-6
            )
            gt_std_3x3 = torch.sqrt(
                F.avg_pool2d((gt_4d - gt_mean_3x3) ** 2, kernel_size=3, stride=1, padding=1) + 1e-6
            )

            # Local high-frequency roughness (5x5 average of absolute neighbor differences)
            pred_rough_r = F.avg_pool2d(torch.abs(pred_grad_r)[None, None], kernel_size=5, stride=1, padding=2)
            gt_rough_r = F.avg_pool2d(torch.abs(gt_grad_r)[None, None], kernel_size=5, stride=1, padding=2)
            pred_rough_az = F.avg_pool2d(torch.abs(pred_grad_az)[None, None], kernel_size=5, stride=1, padding=2)
            gt_rough_az = F.avg_pool2d(torch.abs(gt_grad_az)[None, None], kernel_size=5, stride=1, padding=2)

            speckle_loss = (
                F.l1_loss(pred_std_3x3, gt_std_3x3)
                + 0.5 * (F.l1_loss(pred_rough_r, gt_rough_r) + F.l1_loss(pred_rough_az, gt_rough_az))
            )

            loss = (
                l1loss * (1.0 - cfg.ssim_lambda)
                + ssimloss * cfg.ssim_lambda
                + getattr(cfg, "edge_weight", 0.05) * edge_loss
                + getattr(cfg, "speckle_weight", 0.35) * speckle_loss
                + cfg.max_size_prior_weight * max_size_loss
                + cfg.opacity_supervision_weight * opacity_supervision_loss
            )

            # Total Variation (TV) loss for speckle suppression
            rendered_2d = out_img.squeeze()
            if rendered_2d.ndim == 2:
                diff_range = torch.abs(rendered_2d[1:, :] - rendered_2d[:-1, :])
                diff_azimuth = torch.abs(rendered_2d[:, 1:] - rendered_2d[:, :-1])
                tv_loss = diff_range.mean() + diff_azimuth.mean()
            else:
                tv_loss = torch.tensor(0.0, device=device)

            loss = loss + getattr(cfg, "tv_weight", 0.01) * tv_loss

            if cfg.opacity_reg > 0.0:
                loss = (
                    loss
                    + cfg.opacity_reg
                    * torch.abs(torch.sigmoid(self.splats["opacities"])).mean()
                )
            if cfg.scale_reg > 0.0:
                loss = (
                    loss
                    + cfg.scale_reg
                    * torch.abs(torch.exp(self.splats["scales"])).mean()
                )

            loss.backward()

            # Zero gradients for any parameter outside its [start_step, end_step) schedule
            for param_name, param in self.splats.items():
                if not self.is_param_active(param_name, step) and param.grad is not None:
                    param.grad.zero_()

            desc = f"loss={loss.item():.3f}| sh={sh_degree_to_use}| "

            # Logging & Diagnostics
            if world_rank == 0 and cfg.tb_every > 0 and step % cfg.tb_every == 0:
                mem = torch.cuda.max_memory_allocated() / 1024**3
                with torch.no_grad():
                    k_vals = (
                        torch.sigmoid(self.splats["k_raw"])
                        if self.cfg.train_k
                        else torch.tensor([self.cfg.fixed_k_value])
                    )
                    m_vals = (
                        (1.0 + torch.sigmoid(self.splats["m_raw"]))
                        if self.cfg.train_m
                        else torch.tensor([self.cfg.fixed_m_value])
                    )
                    diff_l_vals = F.softplus(self.splats["diff_lambda_raw"]) + 0.5
                    holo_az_vals = torch.sigmoid(self.splats["holo_streak_raw"])
                    rng_st_vals = torch.sigmoid(self.splats["range_streak_probability"])

                if cfg.wandb:
                    wandb.log(
                        {
                            "train/loss": loss.item(),
                            "train/l1loss": l1loss.item() * (1.0 - cfg.ssim_lambda),
                            "train/ssimloss": ssimloss.item() * cfg.ssim_lambda,
                            "train/k_mean": k_vals.mean().item(),
                            "train/m_mean": m_vals.mean().item(),
                            "train/diff_lambda_mean": diff_l_vals.mean().item(),
                            "train/holo_az_streak_mean": holo_az_vals.mean().item(),
                            "train/range_streak_mean": rng_st_vals.mean().item(),
                            "train/num_GS": len(self.splats["means"]),
                            "train/average_opacity": torch.sigmoid(
                                self.splats["opacities"]
                            ).mean().item(),
                            "train/mem": mem,
                        },
                        step=step,
                    )

                self.writer.add_scalar("train/loss", loss.item(), step)
                self.writer.add_scalar("train/l1loss", l1loss.item(), step)
                self.writer.add_scalar("train/k_mean", k_vals.mean().item(), step)
                self.writer.add_scalar("train/m_mean", m_vals.mean().item(), step)
                self.writer.add_scalar("train/diff_lambda_mean", diff_l_vals.mean().item(), step)
                self.writer.add_scalar("train/holo_az_streak_mean", holo_az_vals.mean().item(), step)
                self.writer.add_scalar("train/range_streak_mean", rng_st_vals.mean().item(), step)
                self.writer.add_scalar("train/num_GS", len(self.splats["means"]), step)
                self.writer.add_scalar("train/tv_loss", tv_loss.item(), step)
                if cfg.tb_save_image:
                    train_canvas = torch.cat([gt_2d.T, out_2d.T], dim=1).detach().clamp(0.0, 1.0)
                    self.writer.add_image("train/gt_vs_render", train_canvas.unsqueeze(0), step)
                self.writer.flush()

            # Checkpoint saving (PLY generation removed as requested)
            if step in [i - 1 for i in cfg.save_steps] or step == max_steps - 1:
                stats = {
                    "mem": torch.cuda.max_memory_allocated() / 1024**3,
                    "ellipse_time": time.time() - global_tic,
                    "num_GS": len(self.splats["means"]),
                }
                with open(
                    f"{self.stats_dir}/train_step{step:04d}_rank{self.world_rank}.json",
                    "w",
                ) as f:
                    json.dump(stats, f)
                ckpt_data = {"step": step, "splats": self.splats.state_dict()}

                if cfg.pose_opt:
                    ckpt_data["pose_adjust"] = (
                        self.pose_adjust.module.state_dict()
                        if world_size > 1
                        else self.pose_adjust.state_dict()
                    )
                ckpt_path = f"{self.ckpt_dir}/ckpt_{step}_rank{self.world_rank}.pt"
                torch.save(ckpt_data, ckpt_path)
                print(f"\n[Checkpoint] Saved checkpoint at step {step} -> {ckpt_path}")

            # Create visibility_mask if visible_adam is enabled
            if cfg.visible_adam:
                if cfg.packed:
                    visibility_mask = torch.zeros_like(
                        self.splats["opacities"], dtype=bool
                    )
                    visibility_mask.scatter_(0, info["gaussian_ids"], 1)
                else:
                    visibility_mask = (info["radii"] > 0).any(0)

            # Optimizer Step (only step parameters active at the current step)
            for name, optimizer in self.optimizers.items():
                if self.is_param_active(name, step):
                    if cfg.visible_adam:
                        optimizer.step(visibility_mask)
                    else:
                        optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            # Optimize GMM noise parameters if active at current step
            if self.is_param_active("gmm_noise", step):
                self.noise_optimizer.step()
            self.noise_optimizer.zero_grad(set_to_none=True)

            for optimizer in self.pose_optimizers:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for scheduler in schedulers:
                #if self.is_param_active("means", step):
                    scheduler.step()

            # Elevation Sampling (ESDS)
            if (
                step >= cfg.elevate_start_step
                and step <= cfg.elevate_end_step
                and step % cfg.elevation_sampling_every
                < int(cfg.elevation_sampling_every * cfg.elevate_sampling_duty_cycle)
            ):
                if pixels_for_loss.sum() > 0:
                    desc += " [Elevation Sampling]"
                    opacity_gt = (pixels > cfg.opacity_supervision_thresh).float()
                    opacity_loss = F.l1_loss(
                        info["opacity_returns"].squeeze() * opacity_gt,
                        opacity_gt,
                        reduction="none",
                    )
                    selection_mask = opacity_loss.bool()
                    elevate_loss_select = min(
                        cfg.elevate_loss_select, selection_mask.sum().item()
                    )
                    nonzero_idxs = torch.where(selection_mask.float() > 0.0)
                    if elevate_loss_select == cfg.elevate_loss_select:
                        random_idx = torch.tensor(
                            np.random.choice(
                                range(len(nonzero_idxs[0])),
                                size=elevate_loss_select,
                                replace=False,
                            )
                        )
                    else:
                        random_idx = torch.arange(elevate_loss_select)

                    rand_loss_idxs = (
                        nonzero_idxs[0][random_idx],
                        nonzero_idxs[1][random_idx],
                    )
                    top_loss_mask = torch.zeros_like(selection_mask)
                    top_loss_mask[rand_loss_idxs[0], rand_loss_idxs[1]] = 1.0

                    total_new_gaussians = int(
                        elevate_loss_select * cfg.elevate_num_samples
                    )
                    initial_points = sample_points_in_elevation(
                        return_threshold=0.0,
                        c2w=camtoworlds.squeeze().cpu().detach().numpy(),
                        image=top_loss_mask.cpu().numpy().squeeze(),
                        num_range_bins=width,
                        num_azimuth_bins=height,
                        max_range=self.parser.max_range,
                        hfov=self.parser.hfov_deg,
                        vfov=self.parser.vfov_deg,
                        num_samples=cfg.elevate_num_samples,
                    )

                    sampled_idxs = torch.randint(
                        0, len(self.splats["means"]), (total_new_gaussians,)
                    ).to(device)
                    new_opacities = (
                        torch.logit(torch.full((total_new_gaussians,), cfg.init_opa))
                        .float()
                        .to(device)
                    )
                    new_scales = (
                        torch.log(torch.full((total_new_gaussians, 3), cfg.init_scale))
                        .float()
                        .to(device)
                    )
                    new_sat_probability = torch.full(
                        (total_new_gaussians,), -10.0, device=device, dtype=torch.float32
                    )
                    new_quats = torch.rand(
                        (total_new_gaussians, 4), device=device, dtype=torch.float32
                    )
                    new_means = torch.tensor(
                        initial_points, device=device, dtype=torch.float32
                    )
                    new_k_raw = torch.zeros(
                        (total_new_gaussians, 1), device=device, dtype=torch.float32
                    )
                    new_m_raw = torch.zeros(
                        (total_new_gaussians, 1), device=device, dtype=torch.float32
                    )
                    new_diff_lambda_raw = torch.full(
                        (total_new_gaussians, 1), 10.0, device=device, dtype=torch.float32
                    )
                    new_holo_streak_raw = torch.zeros(
                        (total_new_gaussians, 1), device=device, dtype=torch.float32
                    )
                    new_range_streak_probability = torch.zeros(
                        (total_new_gaussians, 1), device=device, dtype=torch.float32
                    )

                    def param_fn(name: str, p: Tensor) -> Tensor:
                        if name == "opacities":
                            new_p = new_opacities
                        elif name == "scales":
                            new_p = new_scales
                        elif name == "sat_probability":
                            new_p = new_sat_probability
                        elif name == "means":
                            new_p = new_means
                        elif name == "quats":
                            new_p = new_quats
                        elif name == "k_raw":
                            new_p = new_k_raw
                        elif name == "m_raw":
                            new_p = new_m_raw
                        elif name == "diff_lambda_raw":
                            new_p = new_diff_lambda_raw
                        elif name == "holo_streak_raw":
                            new_p = new_holo_streak_raw
                        elif name == "range_streak_probability":
                            new_p = new_range_streak_probability
                        else:
                            new_p = p[sampled_idxs]
                        p_new = torch.cat([p, new_p])
                        return torch.nn.Parameter(p_new, requires_grad=p.requires_grad)

                    def optimizer_fn(key: str, v: Tensor) -> Tensor:
                        v_new = torch.zeros(
                            (len(sampled_idxs), *v.shape[1:]), device=v.device
                        )
                        return torch.cat([v, v_new])

                    _update_param_with_optimizer(
                        param_fn, optimizer_fn, self.splats, self.optimizers
                    )
                    for k, v in self.strategy_state.items():
                        if isinstance(v, torch.Tensor):
                            self.strategy_state[k] = torch.cat(
                                [v, torch.zeros((len(sampled_idxs), *v.shape[1:]), device=v.device, dtype=v.dtype)]
                            )

            # Strategy step post-backward
            if isinstance(self.cfg.strategy, DefaultStrategy):
                self.cfg.strategy.step_post_backward(
                    params=self.splats,
                    optimizers=self.optimizers,
                    state=self.strategy_state,
                    step=step,
                    info=info,
                    packed=cfg.packed,
                )
            elif isinstance(self.cfg.strategy, MCMCStrategy):
                self.cfg.strategy.step_post_backward(
                    params=self.splats,
                    optimizers=self.optimizers,
                    state=self.strategy_state,
                    step=step,
                    info=info,
                    lr=schedulers[0].get_last_lr()[0],
                )
            elif isinstance(self.cfg.strategy, PruneOnlyStrategy):
                self.cfg.strategy.step_post_backward(
                    params=self.splats,
                    optimizers=self.optimizers,
                    state=self.strategy_state,
                    step=step,
                    info=info,
                    packed=cfg.packed,
                )

            pbar.set_description(desc)

            if step in [i - 1 for i in cfg.eval_steps]:
                self.eval(step)

            if cfg.compression is not None and step in [i - 1 for i in cfg.eval_steps]:
                self.run_compression(step=step)

            if not cfg.disable_viewer:
                self.viewer.lock.release()
                num_train_steps_per_sec = 1.0 / (time.time() - tic)
                num_train_rays_per_sec = (
                    num_train_rays_per_step * num_train_steps_per_sec
                )
                self.viewer.state.num_train_rays_per_sec = num_train_rays_per_sec
                self.viewer.update(step, num_train_rays_per_step)

    @torch.no_grad()
    def eval(self, step: int, stage: str = "val"):
        print("Running evaluation...")
        cfg = self.cfg
        device = self.device
        world_rank = self.world_rank

        valloader = torch.utils.data.DataLoader(
            self.valset, batch_size=1, shuffle=False, num_workers=1
        )
        ellipse_time = 0
        os.makedirs(f"{cfg.result_dir}/test", exist_ok=True)
        os.makedirs(f"{cfg.result_dir}/test/gt_sonar_images", exist_ok=True)
        os.makedirs(f"{cfg.result_dir}/test/sonar_images", exist_ok=True)
        metrics = defaultdict(list)

        if cfg.render_eval:
            for i, data in enumerate(valloader):
                camtoworlds = data["camtoworld"].to(device)
                Ks = data["K"].to(device)
                pixels = data["image"].to(device)
                masks = data["mask"].to(device) if "mask" in data else None
                near_plane = data["near_plane"].to(device)
                far_plane = data["far_plane"].to(device)
                height, width = pixels.shape[1:3]

                torch.cuda.synchronize()
                tic = time.time()
                colors, info = self.rasterize_splats(
                    camtoworlds=camtoworlds,
                    Ks=Ks,
                    width=width,
                    height=height,
                    sh_degree=cfg.sh_degree,
                    near_plane=near_plane,
                    far_plane=far_plane,
                    masks=masks,
                    step=step,
                    is_eval=True,
                )
                torch.cuda.synchronize()
                ellipse_time += time.time() - tic

                colors = torch.clamp(colors, 0.0, 1.0)

                # ========================== STEP D (STANDARDIZED) ==========================
                # Squeeze all tensors down to strict 2D [H, W] single-channel maps
                clean_2d = colors.squeeze()
                if clean_2d.ndim == 3 and clean_2d.shape[-1] in [1, 3]:
                    clean_2d = clean_2d[..., 0]
                elif clean_2d.ndim == 3 and clean_2d.shape[0] in [1, 3]:
                    clean_2d = clean_2d[0, ...]

                gt_2d = pixels.squeeze()
                if gt_2d.ndim == 3 and gt_2d.shape[-1] in [1, 3]:
                    gt_2d = gt_2d[..., 0]
                elif gt_2d.ndim == 3 and gt_2d.shape[0] in [1, 3]:
                    gt_2d = gt_2d[0, ...]

                # Add GMM noise if active, otherwise reuse clean_2d
                if cfg.enable_gmm_noise and step >= cfg.gmm_start_step:
                    curr_img_id = data["image_id"].to(device)
                    noise_map, _, _ = self.noise_model(curr_img_id)
                    noisy_2d = torch.clamp(clean_2d + noise_map.squeeze(), 0.0, 1.0)
                else:
                    noisy_2d = clean_2d

                if world_rank == 0:
                    # 1. Transpose each image to place Range vertically and Azimuth horizontally
                    gt_trans = gt_2d.T
                    clean_trans = clean_2d.T
                    noisy_trans = noisy_2d.T

                    # 2. Concatenate horizontally side-by-side: [Range, 3 * Azimuth]
                    canvas_2d = torch.cat([gt_trans, clean_trans, noisy_trans], dim=1).clamp(0.0, 1.0)
                    val_frame_idx = int(self.valset.indices[i])

                    # Log validation render directly to TensorBoard (instead of saving PNGs to renders/ folder)
                    if cfg.tb_save_image:
                        self.writer.add_image(
                            f"{stage}/frame_{val_frame_idx:04d}",
                            canvas_2d.unsqueeze(0),
                            step,
                        )

                    # 3. Compute metrics on un-transposed predictions
                    p_gt = gt_2d.unsqueeze(0).unsqueeze(0)
                    p_pred = clean_2d.unsqueeze(0).unsqueeze(0)

                    metrics["psnr"].append(self.psnr(p_pred, p_gt))
                    metrics["ssim"].append(self.ssim(p_pred, p_gt))
                # ===========================================================================

            # Only save individual PNG files to disk on the final step (or when running eval-only from ckpt)
            is_last_eval = (step >= cfg.max_steps - 1) or (
                len(cfg.eval_steps) > 0 and step == cfg.eval_steps[-1] - 1
            ) or (cfg.ckpt is not None)
            if world_rank == 0 and is_last_eval:
                near_p = torch.tensor([-np.radians(self.parser.vfov_deg / 2.0)], device=device).float()
                far_p = torch.tensor([np.radians(self.parser.vfov_deg / 2.0)], device=device).float()
                for full_idx in range(len(self.parser.images)):
                    cam_id = self.parser.camera_ids[full_idx]
                    K_full = torch.from_numpy(self.parser.Ks_dict[cam_id].copy()).float().unsqueeze(0).to(device)
                    c2w_full = torch.from_numpy(self.parser.camtoworlds[full_idx]).float().unsqueeze(0).to(device)
                    gt_full = torch.from_numpy(self.parser.images[full_idx]).float().to(device)
                    h_full, w_full = gt_full.shape[:2]

                    colors_full, _ = self.rasterize_splats(
                        camtoworlds=c2w_full,
                        Ks=K_full,
                        width=w_full,
                        height=h_full,
                        sh_degree=cfg.sh_degree,
                        near_plane=near_p,
                        far_plane=far_p,
                        step=step,
                        is_eval=True,
                    )
                    clean_full = torch.clamp(colors_full, 0.0, 1.0).squeeze()
                    if clean_full.ndim == 3 and clean_full.shape[-1] in [1, 3]:
                        clean_full = clean_full[..., 0]
                    elif clean_full.ndim == 3 and clean_full.shape[0] in [1, 3]:
                        clean_full = clean_full[0, ...]

                    gt_np = (gt_full.T.cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
                    clean_np = (clean_full.T.cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
                    PIL.Image.fromarray(gt_np, mode="L").save(
                        f"{cfg.result_dir}/test/gt_sonar_images/{full_idx:04d}.png"
                    )
                    PIL.Image.fromarray(clean_np, mode="L").save(
                        f"{cfg.result_dir}/test/sonar_images/{full_idx:04d}.png"
                    )

        if world_rank == 0:
            ellipse_time /= max(len(valloader), 1)
            stats = {k: torch.stack(v).mean().item() for k, v in metrics.items()}
            stats.update(
                {
                    "ellipse_time": ellipse_time,
                    "num_GS": len(self.splats["means"]),
                }
            )
            with open(f"{self.stats_dir}/{stage}_step{step:04d}.json", "w") as f:
                json.dump(stats, f)
            for k, v in stats.items():
                self.writer.add_scalar(f"{stage}/{k}", v, step)
            self.writer.flush()

    @torch.no_grad()
    def _viewer_render_fn(
        self, camera_state: nerfview.CameraState, img_wh: Tuple[int, int]
    ):
        W, H = img_wh
        c2w = torch.from_numpy(camera_state.c2w).float().to(self.device)
        K = torch.from_numpy(camera_state.get_K(img_wh)).float().to(self.device)

        render_colors, _ = self.rasterize_splats(
            camtoworlds=c2w[None],
            Ks=K[None],
            width=W,
            height=H,
            sh_degree=self.cfg.sh_degree,
            radius_clip=3.0,
            is_eval=True,
        )
        return render_colors[0].cpu().numpy()

def main(local_rank: int, world_rank: int, world_size: int, cfg: Config):
    if world_size > 1 and not cfg.disable_viewer:
        cfg.disable_viewer = True
        if world_rank == 0:
            print("Viewer is disabled in distributed training.")

    runner = Runner(local_rank, world_rank, world_size, cfg)

    if cfg.wandb:
        wandb.init(
            project="uwgs_training",
            config=cfg,
            group=cfg.data_dir.split("/")[-1],
        )

    if cfg.ckpt is not None:
        ckpts = [torch.load(file, map_location=runner.device) for file in cfg.ckpt]
        for k in runner.splats.keys():
            runner.splats[k].data = torch.cat([ckpt["splats"][k] for ckpt in ckpts])
        step = ckpts[0]["step"]
        runner.eval(step=step)
    else:
        runner.train()


if __name__ == "__main__":
    configs = {
        "prune_only": (
            "Gaussian splatting training with prune-only strategy (Default).",
            Config(),
        ),
        "default": (
            "Gaussian splatting training using densification heuristics.",
            Config(strategy=DefaultStrategy(verbose=True)),
        ),
        "mcmc": (
            "Gaussian splatting training using MCMC densification.",
            Config(strategy=MCMCStrategy(verbose=True)),
        ),
    }
    cfg = tyro.extras.overridable_config_cli(configs)
    cfg.adjust_steps(cfg.steps_scaler)
    cli(main, cfg, verbose=True)