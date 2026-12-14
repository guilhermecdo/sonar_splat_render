import math
import torch
import torch.nn as nn
import torch.nn.functional as F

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