import torch
import torch.nn.functional as F


def init_reliability_from_confidence(
    confidence,
    min_r=0.05,
    max_r=0.95,
    default=0.5,
):
    """
    Initialize per-Gaussian reliability from MVS confidence.

    Args:
        confidence: Tensor with shape [N], [N, 1], or any flattenable shape.
        min_r: Minimum reliability value.
        max_r: Maximum reliability value.
        default: Default value used for NaN or missing confidence.

    Returns:
        reliability: Tensor with shape [N, 1], detached from graph.
    """
    if confidence is None:
        raise ValueError("confidence should not be None when initializing reliability")

    confidence = torch.nan_to_num(confidence, nan=default, posinf=max_r, neginf=min_r)
    reliability = confidence.reshape(-1, 1)
    reliability = torch.clamp(reliability, min=min_r, max=max_r)
    return reliability.detach()


def reliability_to_opacity(
    reliability,
    a=4.0,
    b=-2.0,
    min_opacity=1e-4,
    max_opacity=0.999,
):
    """
    Convert reliability to initial opacity value.

    opacity = sigmoid(a * reliability + b)

    Note:
        This function returns opacity value in [0, 1], not inverse-sigmoid parameter.
        If GaussianModel stores opacity in inverse-sigmoid space, convert it at call site.

    Args:
        reliability: Tensor with shape [N, 1].
        a: Scale coefficient.
        b: Bias coefficient.
        min_opacity: Lower clamp.
        max_opacity: Upper clamp.

    Returns:
        opacity: Tensor with shape [N, 1].
    """
    opacity = torch.sigmoid(a * reliability + b)
    opacity = torch.clamp(opacity, min=min_opacity, max=max_opacity)
    return opacity.detach()


def reliability_adjust_scale(
    base_scale,
    reliability,
    gamma=0.5,
):
    """
    Adjust Gaussian scale according to reliability.

    Low reliability -> larger scale.
    High reliability -> scale close to base_scale.

    scale = base_scale * exp(gamma * (1 - reliability))

    Args:
        base_scale: Tensor, usually [N, 3] or [N, k].
        reliability: Tensor with shape [N, 1].
        gamma: Strength of scale adjustment.

    Returns:
        adjusted_scale: Tensor with same shape as base_scale.
    """
    if reliability.dim() == 1:
        reliability = reliability.reshape(-1, 1)

    while reliability.dim() < base_scale.dim():
        reliability = reliability.unsqueeze(-1)

    adjusted_scale = base_scale * torch.exp(gamma * (1.0 - reliability))
    return adjusted_scale.detach()


def get_curriculum_tau(
    iteration,
    total_iterations,
    tau_start=0.8,
    tau_mid=0.6,
    tau_end=0.4,
    stage1=0.3,
    stage2=0.6,
):
    """
    Return current confidence threshold according to training progress.

    Args:
        iteration: Current training iteration.
        total_iterations: Total training iterations.
        tau_start: Threshold used in early training.
        tau_mid: Threshold used in middle training.
        tau_end: Threshold used in late training.
        stage1: First progress boundary.
        stage2: Second progress boundary.

    Returns:
        tau: float
    """
    if total_iterations <= 0:
        return tau_end

    progress = float(iteration) / float(total_iterations)

    if progress < stage1:
        return tau_start
    elif progress < stage2:
        return tau_mid
    else:
        return tau_end


def confidence_to_soft_weight(
    confidence,
    tau,
    temperature=0.1,
    min_weight=0.05,
):
    """
    Convert confidence map to soft supervision weight.

    weight = sigmoid((confidence - tau) / temperature)

    Args:
        confidence: Tensor.
        tau: Current confidence threshold.
        temperature: Sigmoid temperature.
        min_weight: Minimum weight to avoid zero supervision.

    Returns:
        weight: Tensor with same shape as confidence.
    """
    temperature = max(float(temperature), 1e-6)
    confidence = torch.nan_to_num(confidence, nan=0.0, posinf=1.0, neginf=0.0)
    confidence = torch.clamp(confidence, 0.0, 1.0)
    weight = torch.sigmoid((confidence - tau) / temperature)
    weight = torch.clamp(weight, min=min_weight, max=1.0)
    return weight.detach()


def compute_photo_error_map(rendered_image, gt_image):
    """
    Compute per-pixel photometric error map.

    Args:
        rendered_image: Tensor with shape [3, H, W].
        gt_image: Tensor with shape [3, H, W].

    Returns:
        error_map: Tensor with shape [1, H, W].
    """
    if rendered_image.dim() == 4:
        rendered_image = rendered_image.squeeze(0)
    if gt_image.dim() == 4:
        gt_image = gt_image.squeeze(0)

    error = torch.mean(
        torch.abs(rendered_image.detach() - gt_image.detach()),
        dim=0,
        keepdim=True,
    )
    return error


def compute_feature_error_map(rendered_feature, mvs_feature, eps=1e-6):
    """
    Compute per-pixel feature cosine error map.

    Args:
        rendered_feature: Tensor with shape [C, H, W] or [1, C, H, W].
        mvs_feature: Tensor with shape [C, H, W] or [1, C, H, W].

    Returns:
        error_map: Tensor with shape [1, H, W].
    """
    if rendered_feature.dim() == 4:
        rendered_feature = rendered_feature.squeeze(0)
    if mvs_feature.dim() == 4:
        mvs_feature = mvs_feature.squeeze(0)

    rendered_feature = rendered_feature.detach()
    mvs_feature = mvs_feature.detach()

    rendered_norm = F.normalize(rendered_feature, p=2.0, dim=0, eps=eps)
    mvs_norm = F.normalize(mvs_feature, p=2.0, dim=0, eps=eps)

    cosine_sim = torch.sum(rendered_norm * mvs_norm, dim=0, keepdim=True)
    error = 1.0 - cosine_sim
    error = torch.clamp(error, 0.0, 2.0)
    return error


def compute_normal_error_map(rend_normal, surf_normal):
    """
    Compute per-pixel normal consistency error map.

    Args:
        rend_normal: Tensor with shape [3, H, W] or [1, 3, H, W].
        surf_normal: Tensor with shape [3, H, W] or [1, 3, H, W].

    Returns:
        error_map: Tensor with shape [1, H, W].
    """
    if rend_normal.dim() == 4:
        rend_normal = rend_normal.squeeze(0)
    if surf_normal.dim() == 4:
        surf_normal = surf_normal.squeeze(0)

    rend_normal = rend_normal.detach()
    surf_normal = surf_normal.detach()

    normal_dot = torch.sum(rend_normal * surf_normal, dim=0, keepdim=True)
    error = 1.0 - normal_dot
    error = torch.clamp(error, 0.0, 2.0)
    return error


def update_reliability_ema(
    old_reliability,
    mvs_confidence,
    photo_error,
    feature_error,
    normal_error,
    visibility_score,
    momentum=0.95,
    tau_photo=0.1,
    tau_feat=0.1,
    tau_normal=0.1,
    min_r=0.05,
    max_r=0.95,
):
    """
    Update per-Gaussian reliability using EMA.

    r_hat = C * exp(-e_photo / tau_photo)
              * exp(-e_feat / tau_feat)
              * exp(-e_normal / tau_normal)
              * visibility_score

    new_r = momentum * old_r + (1 - momentum) * r_hat

    Args:
        old_reliability: Tensor [N, 1].
        mvs_confidence: Tensor [N, 1].
        photo_error: Tensor [N, 1].
        feature_error: Tensor [N, 1].
        normal_error: Tensor [N, 1].
        visibility_score: Tensor [N, 1].
        momentum: EMA momentum.
        tau_photo: Temperature for photo error.
        tau_feat: Temperature for feature error.
        tau_normal: Temperature for normal error.
        min_r: Minimum reliability.
        max_r: Maximum reliability.

    Returns:
        new_reliability: Tensor [N, 1], detached.
    """
    old_reliability = old_reliability.detach()
    mvs_confidence = mvs_confidence.detach()
    photo_error = photo_error.detach()
    feature_error = feature_error.detach()
    normal_error = normal_error.detach()
    visibility_score = visibility_score.detach()

    tau_photo = max(float(tau_photo), 1e-6)
    tau_feat = max(float(tau_feat), 1e-6)
    tau_normal = max(float(tau_normal), 1e-6)

    r_hat = (
        mvs_confidence
        * torch.exp(-photo_error / tau_photo)
        * torch.exp(-feature_error / tau_feat)
        * torch.exp(-normal_error / tau_normal)
        * visibility_score
    )

    r_hat = torch.nan_to_num(r_hat, nan=min_r, posinf=max_r, neginf=min_r)
    new_reliability = momentum * old_reliability + (1.0 - momentum) * r_hat
    new_reliability = torch.clamp(new_reliability, min=min_r, max=max_r)

    return new_reliability.detach()


def _get_camera_image_size(camera):
    """
    Return image height and width from camera object.

    Returns:
        H, W
    """
    if hasattr(camera, "image_height") and hasattr(camera, "image_width"):
        return int(camera.image_height), int(camera.image_width)

    if hasattr(camera, "original_image"):
        img = camera.original_image
        if img.dim() == 3:
            return int(img.shape[-2]), int(img.shape[-1])
        if img.dim() == 4:
            return int(img.shape[-2]), int(img.shape[-1])

    if hasattr(camera, "image"):
        img = camera.image
        if img.dim() == 3:
            return int(img.shape[-2]), int(img.shape[-1])
        if img.dim() == 4:
            return int(img.shape[-2]), int(img.shape[-1])

    raise AttributeError("Cannot infer camera image size from camera object.")


def project_points_to_camera(points_world, camera, eps=1e-6):
    """
    Project world-space points to a camera.

    Args:
        points_world: Tensor [N, 3]
        camera: camera object used by this codebase
        eps: numerical epsilon

    Returns:
        grid: Tensor [1, N, 1, 2], normalized coordinates in [-1, 1]
        valid: BoolTensor [N]
        depth: Tensor [N, 1], positive camera-space or projected depth
    """
    if points_world.dim() != 2 or points_world.shape[-1] != 3:
        raise ValueError(f"points_world should have shape [N, 3], got {points_world.shape}")

    n_points = points_world.shape[0]
    device = points_world.device
    dtype = points_world.dtype

    points_h = torch.cat(
        [points_world, torch.ones((n_points, 1), device=device, dtype=dtype)],
        dim=-1,
    )

    if hasattr(camera, "full_proj_transform"):
        full_proj = camera.full_proj_transform.to(device=device, dtype=dtype)
        proj = points_h @ full_proj
        denom = proj[:, 3:4]
        denom_safe = torch.where(
            denom.abs() > eps,
            denom,
            torch.full_like(denom, eps),
        )
        ndc = proj[:, :3] / denom_safe
        x_ndc = ndc[:, 0]
        y_ndc = ndc[:, 1]
        depth = denom
    elif hasattr(camera, "world_view_transform") and hasattr(camera, "projection_matrix"):
        world_view = camera.world_view_transform.to(device=device, dtype=dtype)
        projection = camera.projection_matrix.to(device=device, dtype=dtype)
        proj = (points_h @ world_view) @ projection
        denom = proj[:, 3:4]
        denom_safe = torch.where(
            denom.abs() > eps,
            denom,
            torch.full_like(denom, eps),
        )
        ndc = proj[:, :3] / denom_safe
        x_ndc = ndc[:, 0]
        y_ndc = ndc[:, 1]
        depth = denom
    else:
        raise AttributeError(
            "Camera does not provide full_proj_transform or compatible projection fields."
        )

    grid = torch.stack([x_ndc, y_ndc], dim=-1).reshape(1, n_points, 1, 2)
    valid = (
        torch.isfinite(grid.reshape(n_points, 2)).all(dim=-1)
        & torch.isfinite(depth.reshape(-1))
        & (depth.reshape(-1) > eps)
        & (x_ndc >= -1.0)
        & (x_ndc <= 1.0)
        & (y_ndc >= -1.0)
        & (y_ndc <= 1.0)
    )

    return grid, valid, depth.reshape(-1, 1)


def sample_map_at_points(value_map, grid, valid=None, default=0.0, mode="bilinear"):
    """
    Sample image/map values at projected point locations.

    Args:
        value_map: Tensor [H,W], [1,H,W], [C,H,W], or [1,C,H,W]
        grid: Tensor [1,N,1,2]
        valid: Optional BoolTensor [N]
        default: value used for invalid points
        mode: grid_sample mode

    Returns:
        sampled: Tensor [N,C]
    """
    if value_map.dim() == 2:
        value_map = value_map.unsqueeze(0).unsqueeze(0)
    elif value_map.dim() == 3:
        value_map = value_map.unsqueeze(0)
    elif value_map.dim() == 4:
        pass
    else:
        raise ValueError(f"Unsupported value_map shape: {value_map.shape}")

    value_map = value_map.to(grid.device).float()
    sampled = F.grid_sample(
        value_map,
        grid,
        mode=mode,
        padding_mode="zeros",
        align_corners=True,
    )

    sampled = sampled.squeeze(0).squeeze(-1).transpose(0, 1).contiguous()

    if valid is not None:
        sampled = sampled.clone()
        sampled[~valid] = default

    return sampled


def compute_view_angle_weight(points_world, ref_camera, src_camera, angle_tau=0.5):
    """
    Compute view-angle weight between reference and source cameras.

    Returns:
        weight: Tensor [N, 1]
    """
    if not hasattr(ref_camera, "camera_center") or not hasattr(src_camera, "camera_center"):
        return torch.ones((points_world.shape[0], 1), device=points_world.device)

    angle_tau = max(float(angle_tau), 1e-6)
    ref_center = ref_camera.camera_center.to(points_world.device, dtype=points_world.dtype)
    src_center = src_camera.camera_center.to(points_world.device, dtype=points_world.dtype)

    dir_ref = F.normalize(points_world - ref_center.reshape(1, 3), p=2.0, dim=-1, eps=1e-6)
    dir_src = F.normalize(points_world - src_center.reshape(1, 3), p=2.0, dim=-1, eps=1e-6)
    cos_angle = (dir_ref * dir_src).sum(dim=-1, keepdim=True)
    cos_angle = torch.clamp(cos_angle, -1.0, 1.0)
    weight = torch.exp(-(1.0 - cos_angle) / angle_tau)
    return torch.clamp(weight, 0.0, 1.0).detach()


def compute_depth_consistency_weight(
    projected_depth,
    sampled_depth,
    valid,
    depth_tau=0.03,
):
    """
    Compute depth consistency weight between projected Gaussian depth and sampled source depth.

    Args:
        projected_depth: Tensor [N,1]
        sampled_depth: Tensor [N,1]
        valid: BoolTensor [N]
        depth_tau: temperature

    Returns:
        weight: Tensor [N,1]
    """
    depth_tau = max(float(depth_tau), 1e-6)

    sampled_depth = sampled_depth.reshape(-1, 1)
    projected_depth = projected_depth.reshape(-1, 1)

    depth_valid = valid.reshape(-1, 1) & (sampled_depth > 0)

    rel_diff = torch.abs(projected_depth - sampled_depth) / (sampled_depth.abs() + 1e-6)
    weight = torch.exp(-rel_diff / depth_tau)

    weight = torch.where(depth_valid, weight, torch.zeros_like(weight))
    weight = torch.clamp(weight, 0.0, 1.0)
    return weight.detach()


def _get_camera_depth_map(camera):
    if hasattr(camera, "depth"):
        return camera.depth
    if hasattr(camera, "mvs_depth"):
        return camera.mvs_depth
    if hasattr(camera, "mono_depth"):
        return camera.mono_depth
    return None


def compute_source_view_weight(
    points_world,
    ref_camera,
    src_camera,
    opt=None,
):
    """
    Compute a scalar reliability weight for one source view.

    Components:
        visibility
        source confidence
        depth consistency
        view angle

    Returns:
        scalar_weight: scalar Tensor
        debug_info: dict
    """
    points_world = points_world.detach()
    if points_world.numel() == 0:
        return points_world.new_tensor(0.0), {"valid_ratio": 0.0}

    grid, valid, projected_depth = project_points_to_camera(points_world, src_camera)

    if valid.sum() == 0:
        return points_world.new_tensor(0.0), {
            "valid_ratio": 0.0,
            "confidence": 0.0,
            "depth": 0.0,
            "angle": 0.0,
            "weight": 0.0,
        }

    w_visibility = valid.float().mean()

    if hasattr(src_camera, "photometric_confidence"):
        src_conf = sample_map_at_points(
            src_camera.photometric_confidence,
            grid,
            valid=valid,
            default=0.0,
        )
        if src_conf[valid].numel() > 0:
            w_conf = src_conf[valid].mean()
        else:
            w_conf = points_world.new_tensor(0.0)
    else:
        w_conf = points_world.new_tensor(1.0)

    src_depth = _get_camera_depth_map(src_camera)
    if src_depth is not None:
        sampled_depth = sample_map_at_points(
            src_depth,
            grid,
            valid=valid,
            default=0.0,
        )
        depth_weight_per_point = compute_depth_consistency_weight(
            projected_depth,
            sampled_depth,
            valid,
            depth_tau=getattr(opt, "dgpr_depth_tau", 0.03) if opt is not None else 0.03,
        )
        valid_depth_weight = depth_weight_per_point[valid]
        if valid_depth_weight.numel() > 0:
            w_depth = valid_depth_weight.mean()
        else:
            w_depth = points_world.new_tensor(0.0)
    else:
        w_depth = points_world.new_tensor(1.0)

    angle_weight_per_point = compute_view_angle_weight(
        points_world,
        ref_camera,
        src_camera,
        angle_tau=getattr(opt, "dgpr_angle_tau", 0.5) if opt is not None else 0.5,
    )
    if valid.any():
        w_angle = angle_weight_per_point[valid].mean()
    else:
        w_angle = points_world.new_tensor(0.0)

    scalar_weight = w_visibility * w_conf * w_depth * w_angle
    scalar_weight = torch.nan_to_num(scalar_weight, nan=0.0, posinf=1.0, neginf=0.0)
    scalar_weight = torch.clamp(scalar_weight, min=0.0, max=1.0).detach()

    debug_info = {
        "valid_ratio": float(w_visibility.detach().cpu()),
        "confidence": float(w_conf.detach().cpu()),
        "depth": float(w_depth.detach().cpu()),
        "angle": float(w_angle.detach().cpu()),
        "weight": float(scalar_weight.detach().cpu()),
    }

    return scalar_weight, debug_info
