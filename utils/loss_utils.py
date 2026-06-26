#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
import torch.nn.functional as F
from torch.autograd import Variable
from math import exp
from utils.point_utils import get_image_coor_from_world_points2
from utils.general_utils import build_scaling_rotation, build_rotation
def l1_loss(network_output, gt):
    return torch.abs((network_output - gt)).mean()

def l2_loss(network_output, gt):
    return ((network_output - gt) ** 2).mean()

def gaussian(window_size, sigma):
    gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
    return gauss / gauss.sum()


def smooth_loss(disp, img):
    grad_disp_x = torch.abs(disp[:,1:-1, :-2] + disp[:,1:-1,2:] - 2 * disp[:,1:-1,1:-1])
    grad_disp_y = torch.abs(disp[:,:-2, 1:-1] + disp[:,2:,1:-1] - 2 * disp[:,1:-1,1:-1])
    grad_img_x = torch.mean(torch.abs(img[:, 1:-1, :-2] - img[:, 1:-1, 2:]), 0, keepdim=True) * 0.5
    grad_img_y = torch.mean(torch.abs(img[:, :-2, 1:-1] - img[:, 2:, 1:-1]), 0, keepdim=True) * 0.5
    grad_disp_x *= torch.exp(-grad_img_x)
    grad_disp_y *= torch.exp(-grad_img_y)
    return grad_disp_x.mean() + grad_disp_y.mean()

def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
    return window

def ssim(img1, img2, window_size=11, size_average=True):
    channel = img1.size(-3)
    window = create_window(window_size, channel)

    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)

    return _ssim(img1, img2, window, window_size, channel, size_average)

def _ssim(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)

def get_fea_loss(fea1, fea2):
    #c h w
    gathered_norm1 = fea1.norm(dim=0, keepdim=True)
    gathered_norm2 = fea2.norm(dim=0, keepdim=True)

    corr = (fea1 * fea2).sum(dim=0, keepdim=True) \
               / gathered_norm1.clamp(min=1e-9) / gathered_norm2.clamp(min=1e-9) # 1 1 h w
    corr = corr.squeeze()
    corr_loss = (1 - corr).abs()
    diff_mask = (corr_loss < 0.5).float()
    sample_loss = (corr_loss * diff_mask).mean()
    return sample_loss

def get_fea_loss_with_confidence(render_fea, target_fea, confidence_map):
    """
    render_fea: [C, H, W] or [1, C, H, W]
    target_fea: [C, H, W] or [1, C, H, W]
    confidence_map: [H, W] or [1, H, W]

    return:
        scalar weighted feature loss
    """
    import torch
    import torch.nn.functional as F

    if render_fea.dim() == 4:
        render_fea = render_fea.squeeze(0)   # [C, H, W]
    if target_fea.dim() == 4:
        target_fea = target_fea.squeeze(0)   # [C, H, W]
    if confidence_map.dim() == 3:
        confidence_map = confidence_map.squeeze(0)   # [H, W]

    # cosine similarity per pixel
    render_fea = F.normalize(render_fea, dim=0)
    target_fea = F.normalize(target_fea, dim=0)

    cos_sim = (render_fea * target_fea).sum(dim=0)   # [H, W]
    fea_err = 1.0 - cos_sim                          # [H, W]

    # confidence-weighted average
    conf = confidence_map.clamp(0.05, 0.95)
    weight = 0.7 + 0.3 * conf
    weighted_loss = (weight * fea_err).sum() / (weight.sum() + 1e-8)
    return weighted_loss

def get_mvs_depth_loss(render_depth, mvs_depth, confidence_map):
    import torch
    import torch.nn.functional as F

    render_depth = render_depth.squeeze()
    mvs_depth = mvs_depth.squeeze()
    confidence_map = confidence_map.squeeze()

    # 如果分辨率不同，把 MVS depth/conf resize 到 render depth
    if render_depth.shape != mvs_depth.shape:
        mvs_depth = F.interpolate(
            mvs_depth[None, None],
            size=render_depth.shape,
            mode='bilinear',
            align_corners=False
        ).squeeze()

        confidence_map = F.interpolate(
            confidence_map[None, None],
            size=render_depth.shape,
            mode='bilinear',
            align_corners=False
        ).squeeze()

    valid = mvs_depth > 0
    if valid.sum() == 0:
        return torch.tensor(0.0, device=render_depth.device)

    # 温和权重
    conf = confidence_map.clamp(0.05, 0.95)
    weight = 0.7 + 0.3 * conf

    # 相对误差 + Charbonnier
    diff = torch.abs(render_depth - mvs_depth) / (mvs_depth.abs() + 1e-6)
    charbonnier = torch.sqrt(diff * diff + 1e-6)

    loss = (weight[valid] * charbonnier[valid]).sum() / (weight[valid].sum() + 1e-8)
    return loss

def get_disk_fea_loss(fea1, fea2):
    #c h w
    gathered_norm1 = fea1.norm(dim=0, keepdim=True)
    gathered_norm2 = fea2.norm(dim=0, keepdim=True)

    corr = (fea1 * fea2).sum(dim=0, keepdim=True) \
               / gathered_norm1.clamp(min=1e-9) / gathered_norm2.clamp(min=1e-9) # 1 1 h w
    corr = corr.squeeze()
    corr_loss = (1 - corr).abs()
    return corr_loss

def generate_binary_mask(n, k, device, n_views=3):
    mask = torch.zeros(n, dtype=torch.int, device=device)
    
    indices = torch.randperm(n, device=device)[:k]
    mask[indices] = 1
    mask_sig = mask.clone() > 0.5
    mask = mask[None].repeat(n_views, 1).reshape(-1) > 0.5
    
    return mask, mask_sig

def generate_2d_grid(device, k=2.12, n=7):
    linspace = torch.linspace(-k, k, n, device=device)
    x, y = torch.meshgrid(linspace, linspace, indexing='ij')
    grid = torch.stack([x, y], dim=-1).view(-1, 2)
    return grid[None]#1 k2 2

def get_disk_reg_loss(gaussians, view_ref, view_src, surf_normal, mask, patch_num=7, n_views=3, use_confidence=True):
    sample_num = patch_num ** 2
    num_pts = gaussians.get_scaling.shape[0]

    # ----------------------------------------
    # 1. robust mask handling
    # ----------------------------------------
    if not torch.is_tensor(mask):
        mask = torch.tensor(mask, device=gaussians.get_scaling.device)

    mask = mask.bool()

    if mask.dim() == 0:
        mask = mask.expand(num_pts)
    elif mask.dim() > 1:
        mask = mask.reshape(-1)

    if mask.numel() != num_pts:
        raise ValueError(
            f"[get_disk_reg_loss] mask size mismatch: mask_numel={mask.numel()}, gaussian_num={num_pts}, mask_shape={mask.shape}"
        )

    valid_idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
    if valid_idx.numel() == 0:
        return torch.tensor(0.0, device=mask.device, dtype=torch.float32)

    max_samples = min(1024 * 10, valid_idx.numel())
    rand_perm = torch.randperm(valid_idx.numel(), device=mask.device)[:max_samples]
    sampled_idx = valid_idx[rand_perm]

    # ----------------------------------------
    # 2. gaussian params
    # ----------------------------------------
    scales = gaussians.get_scaling[sampled_idx]   # [Ns, 2]
    scales = torch.cat([scales, torch.zeros_like(scales[:, :1])], dim=-1)  # [Ns, 3]

    gs_rotation = build_rotation(gaussians.get_rotation[sampled_idx])  # [Ns, 3, 3]
    gs_normal = torch.nn.functional.normalize(
        gs_rotation[:, :, 2], p=2.0, dim=-1, eps=1e-12
    )  # [Ns, 3]

    # ----------------------------------------
    # 3. rendered normal alignment
    # 在“全量点一一对应”方案下，当前 view 的 mask 对应当前 view 像素
    # ----------------------------------------
    rend_normal_all = surf_normal.reshape(3, -1).permute(1, 0)   # [H*W, 3]

    if rend_normal_all.shape[0] < sampled_idx.max() + 1:
        # 这里意味着 sampled_idx 是全局索引，不能直接对应当前 view 像素
        # 先退化处理：只取当前 view 对应的局部索引
        local_sample_num = min(rend_normal_all.shape[0], gs_normal.shape[0])
        rend_normal = rend_normal_all[:local_sample_num]
        gs_normal = gs_normal[:local_sample_num]
    else:
        rend_normal = rend_normal_all[sampled_idx]

    normal_error = (1 - (rend_normal * gs_normal).sum(dim=-1)).mean()

    # ----------------------------------------
    # 4. disk patch sample points
    # ----------------------------------------
    L = build_scaling_rotation(scales, gaussians._rotation[sampled_idx])  # [Ns, 3, 3]
    L = L[:, None, :, :]  # [Ns, 1, 3, 3]

    sample_points2d = generate_2d_grid(scales.device, n=patch_num)  # [1, K, 2]
    assert sample_points2d.shape[1] == sample_num

    sample_points3d = torch.cat(
        [sample_points2d, torch.zeros_like(sample_points2d[:, :, :1])], dim=-1
    )  # [1, K, 3]

    mean = gaussians._xyz[sampled_idx][:, None]  # [Ns, 1, 3]

    samples = torch.matmul(L, sample_points3d[:, :, :, None])  # [Ns, K, 3, 1]
    samples = samples.squeeze(-1) + mean                       # [Ns, K, 3]
    samples = samples.reshape(-1, 3)                           # [Ns*K, 3]

    # ----------------------------------------
    # 5. project to ref / src views
    # ----------------------------------------
    coor, _, _ = get_image_coor_from_world_points2(samples, view_ref, mode="scale")
    coor = coor.permute(1, 0)[None, None]  # [1, 1, Ns*K, 2]

    coor_src, _, _ = get_image_coor_from_world_points2(samples, view_src, mode="scale")
    coor_src = coor_src.permute(1, 0)[None, None]  # [1, 1, Ns*K, 2]

    ref_fea = view_ref.feature
    src_fea = view_src.feature

    proj_ref = F.grid_sample(
        ref_fea, coor, mode='bilinear', padding_mode='zeros', align_corners=False
    ).squeeze()

    if ref_fea.dim() == 4:
        proj_ref = proj_ref.reshape(ref_fea.shape[1], -1)
    else:
        proj_ref = proj_ref.reshape(ref_fea.shape[0], -1)

    proj_src = F.grid_sample(
        src_fea, coor_src, mode='bilinear', padding_mode='zeros', align_corners=False
    ).squeeze()

    if src_fea.dim() == 4:
        proj_src = proj_src.reshape(src_fea.shape[1], -1)
    else:
        proj_src = proj_src.reshape(src_fea.shape[0], -1)

    # ----------------------------------------
    # 6. feature consistency loss
    # ----------------------------------------
    loss = get_disk_fea_loss(proj_ref, proj_src)
    loss = loss.reshape(-1, sample_num).mean(dim=-1)

    if use_confidence and hasattr(gaussians, "point_confidence"):
        sampled_conf = gaussians.point_confidence[sampled_idx].clamp(0.05, 0.95)
        sampled_weight = 0.7 + 0.3 * sampled_conf
    else:
        sampled_weight = torch.ones_like(loss)

    valid_mask = loss < 0.5
    if valid_mask.sum() == 0:
        return normal_error

    disk_loss = (sampled_weight[valid_mask] * loss[valid_mask]).sum() / (sampled_weight[valid_mask].sum() + 1e-8)

    normal_term = 1 - (rend_normal * gs_normal).sum(dim=-1)
    normal_error = (sampled_weight * normal_term).sum() / (sampled_weight.sum() + 1e-8)

    return disk_loss + normal_error





def get_view_idx(views, name):
    for idx, view in enumerate(views):
        if view.image_name == name:
            return idx
        