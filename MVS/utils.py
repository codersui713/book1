import numpy as np
import re
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os, cv2
import matplotlib.pyplot as plt
import math
import json

class DotDict(dict):
    """A dictionary that supports dot notation access to keys."""
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(f"'DotDict' object has no attribute '{key}'") 

def read_pfm(filename):
    file = open(filename, 'rb')
    color = None
    width = None
    height = None
    scale = None
    endian = None

    header = file.readline().decode('utf-8').rstrip()
    if header == 'PF':
        color = True
    elif header == 'Pf':
        color = False
    else:
        raise Exception('Not a PFM file.')

    dim_match = re.match(r'^(\d+)\s(\d+)\s$', file.readline().decode('utf-8'))
    if dim_match:
        width, height = map(int, dim_match.groups())
    else:
        raise Exception('Malformed PFM header.')

    scale = float(file.readline().rstrip())
    if scale < 0:  # little-endian
        endian = '<'
        scale = -scale
    else:
        endian = '>'  # big-endian

    data = np.fromfile(file, endian + 'f')
    shape = (height, width, 3) if color else (height, width)

    data = np.reshape(data, shape)
    data = np.flipud(data)
    file.close()
    return data, scale

def depths_to_points(view, depthmap):
    c2w = (view.world_view_transform.T).inverse()
    W, H = view.image_width, view.image_height
    ndc2pix = torch.tensor([
        [W / 2, 0, 0, (W) / 2],
        [0, H / 2, 0, (H) / 2],
        [0, 0, 0, 1]]).float().cuda().T
    projection_matrix = c2w.T @ view.full_proj_transform
    intrins = (projection_matrix @ ndc2pix)[:3,:3].T
    
    grid_x, grid_y = torch.meshgrid(torch.arange(W, device='cuda').float(), torch.arange(H, device='cuda').float(), indexing='xy')
    points = torch.stack([grid_x, grid_y, torch.ones_like(grid_x)], dim=-1).reshape(-1, 3)
    rays_d = points @ intrins.inverse().T @ c2w[:3,:3].T
    rays_o = c2w[:3,3]
    points = depthmap.reshape(-1, 1) * rays_d + rays_o
    return points

def depth_to_normal(view, depth):
    """
        view: view camera
        depth: depthmap 
    """
    points = depths_to_points(view, depth).reshape(*depth.shape[1:], 3)
    output = torch.zeros_like(points)
    dx = torch.cat([points[2:, 1:-1] - points[:-2, 1:-1]], dim=0)
    dy = torch.cat([points[1:-1, 2:] - points[1:-1, :-2]], dim=1)
    normal_map = torch.nn.functional.normalize(torch.cross(dx, dy, dim=-1), dim=-1)
    output[1:-1, 1:-1, :] = normal_map
    return output

def read_json_to_dict(file_path):
    with open(file_path, 'r', encoding='utf-8') as file:
        data = json.load(file)
    return data

def load_cam_from_txt(filepath):

    with open(filepath, 'r') as f:
        lines = [line.strip() for line in f if line.strip() != '']  

    assert len(lines) == 3 + 4 + 1

    K = np.array([[float(v) for v in lines[i].split()] for i in range(3)])
    w2c = np.array([[float(v) for v in lines[i].split()] for i in range(3, 7)])
    dp_min, dp_max = map(float, lines[7].split())

    return K, w2c, dp_min, dp_max

def get_depth_value(depth_min, depth_max, num_depth=192):
    depth_interval = (depth_max - depth_min) / num_depth
    init_depth_hypotheses = np.arange(depth_min, depth_interval * (num_depth - 0.5) + depth_min, depth_interval, dtype=np.float32)
    depth_values =          np.arange(depth_min, depth_interval * (num_depth - 0.5) + depth_min, depth_interval, dtype=np.float32)
    return init_depth_hypotheses, depth_values

def depth2wpoint(depth, K, w2c, w, h):
    '''
    depth 1 h w
    K 3 3 
    w2c 4 4
    '''
    u = torch.arange(0, w, device=depth.device).unsqueeze(0).repeat(h, 1).float()# h w 
    v = torch.arange(0, h, device=depth.device).unsqueeze(1).repeat(1, w).float()# h w 
    ones = torch.ones_like(u)# h w 
    image_coor = (torch.stack([u, v, ones], dim=-1) * depth[0, :, :, None]).reshape(-1, 3)[:, :, None]  # h w 3 - > n 3 1
    cam_coor = torch.matmul(torch.inverse(K[None]), image_coor)#1 3 3 @ n 3 1-> n 3 1
    cam_coor_h = torch.cat([cam_coor, torch.ones_like(cam_coor[:, 1, None, :])], dim=1)#  n 4 1 
    world_coor_h = torch.matmul(torch.inverse(w2c[None]),  cam_coor_h)#n 4 1
    point_cloud = world_coor_h[:, :3, 0] /  world_coor_h[:, 3] # n 3

    return point_cloud

def project_world_to_image(points_world, K, w2c):
    """
    points_world: [N, 3]
    K: [3, 3]
    w2c: [4, 4]
    return:
        uv: [N, 2]
        z: [N]
    """
    ones = torch.ones((points_world.shape[0], 1), device=points_world.device, dtype=points_world.dtype)
    points_world_h = torch.cat([points_world, ones], dim=1)  # [N, 4]

    points_cam_h = (w2c @ points_world_h.T).T
    points_cam = points_cam_h[:, :3]
    z = points_cam[:, 2]

    x = points_cam[:, 0] / (z + 1e-8)
    y = points_cam[:, 1] / (z + 1e-8)

    u = K[0, 0] * x + K[0, 2]
    v = K[1, 1] * y + K[1, 2]

    uv = torch.stack([u, v], dim=1)
    return uv, z


def bilinear_sample_torch(img, uv):
    """
    img: [H, W] or [C, H, W]
    uv: [N, 2] pixel coordinates
    return:
        [N] or [N, C]
    """
    if img.dim() == 2:
        img = img.unsqueeze(0)  # [1, H, W]

    C, H, W = img.shape

    x = uv[:, 0]
    y = uv[:, 1]

    x_norm = 2.0 * x / max(W - 1, 1) - 1.0
    y_norm = 2.0 * y / max(H - 1, 1) - 1.0

    grid = torch.stack([x_norm, y_norm], dim=1).view(1, -1, 1, 2)

    sampled = F.grid_sample(
        img.unsqueeze(0),   # [1, C, H, W]
        grid,               # [1, N, 1, 2]
        mode='bilinear',
        padding_mode='zeros',
        align_corners=True
    )  # [1, C, N, 1]

    sampled = sampled.squeeze(0).squeeze(-1).T  # [N, C]
    if C == 1:
        sampled = sampled[:, 0]
    return sampled


def rgb_to_gray_torch(img):
    """
    img: [3, H, W], value range [0,1]
    """
    return 0.2989 * img[0] + 0.5870 * img[1] + 0.1140 * img[2]


def depth2wpoint_with_confidence_filter(
    ref_depth,
    ref_img,
    ref_K,
    ref_w2c,
    all_imgs,
    all_depths,
    all_Ks,
    all_w2cs,
    ref_conf=None,
    min_consistent_views=1,
    max_reproj_depth_error=0.03,
    max_photo_error=0.10,
    min_valid_score=0.45
):
    """
    ref_depth: [1, H, W]
    ref_img:   [3, H, W], [0,1]
    ref_K:     [3, 3]
    ref_w2c:   [4, 4]

    all_imgs:   list of [3, H, W]
    all_depths: list of [1, H, W]
    all_Ks:     list of [3, 3]
    all_w2cs:   list of [4, 4]

    ref_conf: [1, H, W] or [H, W] or None

    return:
        filtered_points: [M, 3]
        filtered_colors: [M, 3]
        filtered_scores: [M]
        keep_mask: [H*W]
    """
    device = ref_depth.device
    _, H, W = ref_depth.shape

    # 1. raw points
    points_world = depth2wpoint(ref_depth, ref_K, ref_w2c, W, H)  # [N, 3]

    # 2. reference pixels
    u = torch.arange(0, W, device=device).unsqueeze(0).repeat(H, 1).float()
    v = torch.arange(0, H, device=device).unsqueeze(1).repeat(1, W).float()
    uv_ref = torch.stack([u, v], dim=-1).reshape(-1, 2)  # [N, 2]

    # 3. ref color / gray
    ref_colors = ref_img.permute(1, 2, 0).reshape(-1, 3)  # [N, 3]
    ref_gray = rgb_to_gray_torch(ref_img).reshape(-1)     # [N]

    # 4. confidence
    if ref_conf is not None:
        if ref_conf.dim() == 3:
            mvs_score = ref_conf[0].reshape(-1).clamp(0.0, 1.0)
        else:
            mvs_score = ref_conf.reshape(-1).clamp(0.0, 1.0)
    else:
        mvs_score = torch.ones(points_world.shape[0], device=device)

    valid_view_count = torch.zeros(points_world.shape[0], device=device)
    depth_score_sum = torch.zeros(points_world.shape[0], device=device)
    photo_score_sum = torch.zeros(points_world.shape[0], device=device)

    for src_img, src_depth, src_K, src_w2c in zip(all_imgs, all_depths, all_Ks, all_w2cs):
        # skip self
        if torch.allclose(src_w2c, ref_w2c):
            continue

        uv_src, z_proj = project_world_to_image(points_world, src_K, src_w2c)

        inside = (
            (z_proj > 1e-6) &
            (uv_src[:, 0] >= 0) & (uv_src[:, 0] <= W - 1) &
            (uv_src[:, 1] >= 0) & (uv_src[:, 1] <= H - 1)
        )

        if inside.sum() == 0:
            continue

        src_depth_map = src_depth[0]
        src_gray_map = rgb_to_gray_torch(src_img)

        sampled_depth = torch.zeros_like(z_proj)
        sampled_gray = torch.zeros_like(z_proj)

        sampled_depth[inside] = bilinear_sample_torch(src_depth_map, uv_src[inside])
        sampled_gray[inside] = bilinear_sample_torch(src_gray_map, uv_src[inside])

        # depth consistency
        depth_error = torch.abs(sampled_depth - z_proj)
        depth_consistent = inside & (sampled_depth > 0) & (
            depth_error < max_reproj_depth_error * torch.clamp(z_proj, min=1.0)
        )

        # photometric consistency
        photo_error = torch.abs(sampled_gray - ref_gray)
        photo_consistent = inside & (photo_error < max_photo_error)

        consistent = depth_consistent & photo_consistent
        valid_view_count += consistent.float()

        depth_score_this = torch.exp(
            -depth_error / (max_reproj_depth_error * torch.clamp(z_proj, min=1.0) + 1e-8)
        )
        photo_score_this = torch.exp(
            -photo_error / (max_photo_error + 1e-8)
        )

        depth_score_sum += depth_score_this * inside.float()
        photo_score_sum += photo_score_this * inside.float()

    num_other_views = max(len(all_imgs) - 1, 1)
    vis_score = valid_view_count / num_other_views
    depth_score = depth_score_sum / num_other_views
    photo_score = photo_score_sum / num_other_views

    final_score = (
        0.35 * vis_score +
        0.30 * depth_score +
        0.25 * photo_score +
        0.10 * mvs_score
    )

    keep = (valid_view_count >= min_consistent_views) & (final_score >= min_valid_score)

    filtered_points = points_world[keep]
    filtered_colors = ref_colors[keep]
    filtered_scores = final_score[keep]

    return filtered_points, filtered_colors, filtered_scores, keep