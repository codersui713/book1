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
import numpy as np
from utils.general_utils import inverse_sigmoid, get_expon_lr_func, build_rotation
from torch import nn
import os
from utils.system_utils import mkdir_p
from plyfile import PlyData, PlyElement
from utils.sh_utils import RGB2SH
from simple_knn._C import distCUDA2
from utils.graphics_utils import BasicPointCloud
from utils.general_utils import strip_symmetric, build_scaling_rotation
from utils.reliability_utils import (
    init_reliability_from_confidence,
    reliability_to_opacity,
    reliability_adjust_scale,
    compute_photo_error_map,
    compute_feature_error_map,
    compute_normal_error_map,
    project_points_to_camera,
    sample_map_at_points,
    update_reliability_ema,
)

class GaussianModel:

    def setup_functions(self):
        def build_covariance_from_scaling_rotation(center, scaling, scaling_modifier, rotation):
            RS = build_scaling_rotation(torch.cat([scaling * scaling_modifier, torch.ones_like(scaling)], dim=-1), rotation).permute(0,2,1)
            trans = torch.zeros((center.shape[0], 4, 4), dtype=torch.float, device="cuda")
            trans[:,:3,:3] = RS
            trans[:, 3,:3] = center
            trans[:, 3, 3] = 1
            return trans
        
        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log

        self.covariance_activation = build_covariance_from_scaling_rotation
        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid
        self.rotation_activation = torch.nn.functional.normalize


    def __init__(self, sh_degree : int):
        self.active_sh_degree = 0
        self.max_sh_degree = sh_degree  
        self._xyz = torch.empty(0)
        self._features_dc = torch.empty(0)
        self._features_rest = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)
        self._reliability = torch.empty(0)
        self._mvs_confidence = torch.empty(0)
        self._reliability_bad_counter = torch.empty(0, dtype=torch.int32)
        self.reliability_options = None
        self.max_radii2D = torch.empty(0)
        self.xyz_gradient_accum = torch.empty(0)
        self.denom = torch.empty(0)
        self.optimizer = None
        self.percent_dense = 0
        self.spatial_lr_scale = 0
        self.init_mode = "conf"
        self.use_conf_init = True
        self.last_reliability_mean = 0.0
        self.last_reliability_min = 0.0
        self.last_reliability_max = 0.0
        self.last_reliability_valid_ratio = 0.0
        self.last_reliability_updated = False
        self.last_sgu_candidate_count = 0
        self.last_sgu_update_count = 0
        self.last_sgu_update_ratio = 0.0
        self.last_sgu_old_r_mean = 0.0
        self.last_sgu_updated_r_mean = 0.0
        self.last_sgu_candidate_ncc_mean = 0.0
        self.last_sgu_old_ncc_mean = 0.0
        self.last_sgu_candidate_ncc_nan_ratio = 0.0
        self.last_sgu_old_ncc_nan_ratio = 0.0
        self.last_sgu_base_update_count = 0
        self.last_sgu_gate_pass_count = 0
        self.last_sgu_final_update_count = 0
        self.last_sgu_candidate_old_r_mean = 0.0
        self.last_sgu_gate_old_r_mean = 0.0
        self.last_sgu_updated_old_r_mean = 0.0
        self.last_sgu_min_old_r = 0.0
        self.last_sgu_max_old_r = 0.0
        self.last_sgu_ratio_over_candidates = 0.0
        self.last_sgu_ratio_over_base_update = 0.0
        self.last_sgu_indices_shape = None
        self.last_sgu_candidate_indices_shape = None
        self.last_sgu_reliability_shape = None
        self.last_densify_candidate_count = 0
        self.last_densify_selected_count = 0
        self.last_densify_gate_candidates = 0
        self.last_densify_gate_passed = 0
        self.last_densify_actual_new = 0
        self.last_densify_points_before = 0
        self.last_densify_points_after = 0
        self.last_prune_base_count = 0
        self.last_prune_reliability_count = 0
        self.last_prune_total_count = 0
        self.last_prune_points_before = 0
        self.last_prune_points_after = 0
        self.last_prune_low_reliability_count = 0
        self.last_prune_low_opacity_count = 0
        self.last_prune_low_rel_and_low_opacity_count = 0
        self.last_prune_long_bad_count = 0
        self.setup_functions()

    def capture(self):
        return (
            self.active_sh_degree,
            self._xyz,
            self._features_dc,
            self._features_rest,
            self._scaling,
            self._rotation,
            self._opacity,
            self.max_radii2D,
            self.xyz_gradient_accum,
            self.denom,
            self.optimizer.state_dict(),
            self.spatial_lr_scale,
            self._reliability,
            self._mvs_confidence,
            self._reliability_bad_counter,
        )
    
    def restore(self, model_args, training_args):
        base_model_args = model_args[:12]
        (self.active_sh_degree, 
        self._xyz, 
        self._features_dc, 
        self._features_rest,
        self._scaling, 
        self._rotation, 
        self._opacity,
        self.max_radii2D, 
        xyz_gradient_accum, 
        denom,
        opt_dict, 
        self.spatial_lr_scale) = base_model_args
        self.training_setup(training_args)
        self.xyz_gradient_accum = xyz_gradient_accum
        self.denom = denom
        self.optimizer.load_state_dict(opt_dict)
        self._restore_reliability_from_checkpoint(model_args)
        self.check_reliability_consistency()

    def set_reliability_options(self, opt):
        """
        Store optimization options for reliability-aware initialization.
        This should be called before Scene initializes Gaussians.
        """
        self.reliability_options = opt

    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling) #.clamp(max=1)
    
    @property
    def get_rotation(self):
        return self.rotation_activation(self._rotation)
    
    @property
    def get_xyz(self):
        return self._xyz
    
    @property
    def get_features(self):
        features_dc = self._features_dc
        features_rest = self._features_rest
        return torch.cat((features_dc, features_rest), dim=1)
    
    @property
    def get_opacity(self):
        return self.opacity_activation(self._opacity)

    @property
    def get_reliability(self):
        if self._reliability is None or self._reliability.numel() == 0:
            return torch.ones_like(self.get_opacity) * 0.5
        return self._reliability

    @property
    def get_mvs_confidence(self):
        if self._mvs_confidence is None or self._mvs_confidence.numel() == 0:
            return torch.ones_like(self.get_opacity) * 0.5
        return self._mvs_confidence

    def check_reliability_consistency(self):
        """
        Ensure reliability tensors have the same number of elements as Gaussians.
        """
        if self._xyz is None or self._xyz.numel() == 0:
            return

        n = self._xyz.shape[0]

        if self._reliability is not None and self._reliability.numel() > 0:
            assert self._reliability.shape[0] == n, (
                f"reliability size mismatch: {self._reliability.shape[0]} vs {n}"
            )

        if self._mvs_confidence is not None and self._mvs_confidence.numel() > 0:
            assert self._mvs_confidence.shape[0] == n, (
                f"mvs_confidence size mismatch: {self._mvs_confidence.shape[0]} vs {n}"
            )

        if self._reliability_bad_counter is not None and self._reliability_bad_counter.numel() > 0:
            assert self._reliability_bad_counter.shape[0] == n, (
                f"bad_counter size mismatch: {self._reliability_bad_counter.shape[0]} vs {n}"
            )

    def _set_default_reliability(self, num_points, device, default=0.5):
        self._reliability = torch.ones((num_points, 1), device=device) * default
        self._mvs_confidence = torch.ones((num_points, 1), device=device) * default
        self._reliability_bad_counter = torch.zeros(
            (num_points, 1),
            dtype=torch.int32,
            device=device,
        )

    def _restore_reliability_from_checkpoint(self, model_args):
        n = self._xyz.shape[0]
        device = self._xyz.device
        if len(model_args) >= 15:
            self._reliability = model_args[-3].to(device).reshape(-1, 1).detach()
            self._mvs_confidence = model_args[-2].to(device).reshape(-1, 1).detach()
            self._reliability_bad_counter = model_args[-1].to(device).reshape(-1, 1).detach()
            self._reliability_bad_counter = self._reliability_bad_counter.to(dtype=torch.int32)
        else:
            self._set_default_reliability(n, device)

    def _extend_reliability_state(self, num_new, device):
        if num_new <= 0:
            return
        if self._reliability is None or self._reliability.numel() == 0:
            self._set_default_reliability(self.get_xyz.shape[0], device)
            return
        self._reliability = torch.cat(
            [self._reliability, torch.ones((num_new, 1), device=device) * 0.5],
            dim=0,
        )
        self._mvs_confidence = torch.cat(
            [self._mvs_confidence, torch.ones((num_new, 1), device=device) * 0.5],
            dim=0,
        )
        self._reliability_bad_counter = torch.cat(
            [
                self._reliability_bad_counter,
                torch.zeros((num_new, 1), dtype=torch.int32, device=device),
            ],
            dim=0,
        )

    def _prune_reliability_state(self, valid_points_mask):
        valid_points_mask = valid_points_mask.reshape(-1).bool()
        if self._reliability is not None and self._reliability.numel() > 0:
            self._reliability = self._reliability[valid_points_mask]
        if self._mvs_confidence is not None and self._mvs_confidence.numel() > 0:
            self._mvs_confidence = self._mvs_confidence[valid_points_mask]
        if self._reliability_bad_counter is not None and self._reliability_bad_counter.numel() > 0:
            self._reliability_bad_counter = self._reliability_bad_counter[valid_points_mask]

    def _prune_auxiliary_state(self, valid_points_mask):
        valid_points_mask = valid_points_mask.reshape(-1).bool()

        if hasattr(self, "pre_all") and self.pre_all is not None and self.pre_all.shape[0] == valid_points_mask.shape[0]:
            self.pre_all = self.pre_all[valid_points_mask]
        if hasattr(self, "pre_color") and self.pre_color is not None and self.pre_color.shape[0] == valid_points_mask.shape[0]:
            self.pre_color = self.pre_color[valid_points_mask]
        if (
            hasattr(self, "point_confidence")
            and self.point_confidence is not None
            and self.point_confidence.shape[0] == valid_points_mask.shape[0]
        ):
            self.point_confidence = self.point_confidence[valid_points_mask]
        if hasattr(self, "density_mask") and self.density_mask is not None and self.density_mask.shape[0] == valid_points_mask.shape[0]:
            self.density_mask = self.density_mask[valid_points_mask]
        if hasattr(self, "view_indexs") and self.view_indexs is not None:
            pruned_view_indexs = []
            for view_index in self.view_indexs:
                if view_index is not None and view_index.shape[0] == valid_points_mask.shape[0]:
                    pruned_view_indexs.append(view_index[valid_points_mask])
                else:
                    pruned_view_indexs.append(view_index)
            self.view_indexs = pruned_view_indexs

    def _ensure_reliability_state(self, opt=None):
        if self._xyz is None or self._xyz.numel() == 0:
            return

        n = self._xyz.shape[0]
        device = self._xyz.device
        default_r = getattr(opt, "reliability_default", 0.5) if opt is not None else 0.5

        if self._reliability is None or self._reliability.numel() == 0:
            self._reliability = torch.ones((n, 1), device=device) * default_r

        if self._mvs_confidence is None or self._mvs_confidence.numel() == 0:
            self._mvs_confidence = torch.ones((n, 1), device=device) * default_r

        if self._reliability_bad_counter is None or self._reliability_bad_counter.numel() == 0:
            self._reliability_bad_counter = torch.zeros(
                (n, 1),
                dtype=torch.int32,
                device=device,
            )

    @staticmethod
    def _squeeze_batch_map(value):
        if value is not None and value.dim() == 4:
            return value.squeeze(0)
        return value

    @staticmethod
    def _safe_tensor_mean(x):
        if x is None:
            return 0.0
        if isinstance(x, (list, tuple)):
            total = None
            count = 0
            for item in x:
                if item is None or item.numel() == 0:
                    continue
                item = item.detach().float()
                valid = torch.isfinite(item)
                valid_count = int(valid.sum().detach().cpu())
                if valid_count == 0:
                    continue
                item_sum = item[valid].sum()
                total = item_sum if total is None else total + item_sum.to(total.device)
                count += valid_count
            if count == 0:
                return 0.0
            return float((total / count).detach().cpu())
        if x.numel() == 0:
            return 0.0
        x = x.detach().float()
        valid = torch.isfinite(x)
        if valid.sum() == 0:
            return 0.0
        return float(x[valid].mean().detach().cpu())

    @staticmethod
    def _invalid_tensor_ratio(x):
        if x is None:
            return 0.0
        if isinstance(x, (list, tuple)):
            invalid_count = 0
            total_count = 0
            for item in x:
                if item is None or item.numel() == 0:
                    continue
                item = item.detach().float()
                valid = torch.isfinite(item)
                total_count += int(item.numel())
                invalid_count += int((~valid).sum().detach().cpu())
            return float(invalid_count / max(total_count, 1))
        if x.numel() == 0:
            return 0.0
        valid = torch.isfinite(x.detach().float())
        return float((~valid).sum().detach().cpu() / max(x.numel(), 1))

    @torch.no_grad()
    def update_dynamic_reliability(
        self,
        viewpoint_cam,
        rendered_image,
        gt_image,
        rendered_feature=None,
        mvs_feature=None,
        rend_normal=None,
        surf_normal=None,
        visibility_filter=None,
        opt=None,
    ):
        """
        Dynamically update per-Gaussian reliability using current rendering errors.
        """
        if self._xyz is None or self._xyz.numel() == 0:
            return

        n = self._xyz.shape[0]
        device = self._xyz.device
        default_r = getattr(opt, "reliability_default", 0.5) if opt is not None else 0.5

        self._ensure_reliability_state(opt)
        self.check_reliability_consistency()

        photo_error_map = compute_photo_error_map(rendered_image, gt_image).to(device)

        if rendered_feature is not None and mvs_feature is not None:
            rendered_feature = self._squeeze_batch_map(rendered_feature.detach())
            mvs_feature = self._squeeze_batch_map(mvs_feature.detach())
            if rendered_feature.shape[0] == mvs_feature.shape[0]:
                if mvs_feature.shape[-2:] != rendered_feature.shape[-2:]:
                    mvs_feature = torch.nn.functional.interpolate(
                        mvs_feature.unsqueeze(0),
                        size=rendered_feature.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    ).squeeze(0)
                feature_error_map = compute_feature_error_map(rendered_feature, mvs_feature).to(device)
            else:
                feature_error_map = torch.zeros_like(photo_error_map)
        else:
            feature_error_map = torch.zeros_like(photo_error_map)

        if rend_normal is not None and surf_normal is not None:
            rend_normal = self._squeeze_batch_map(rend_normal.detach())
            surf_normal = self._squeeze_batch_map(surf_normal.detach())
            if surf_normal.shape[-2:] != rend_normal.shape[-2:]:
                surf_normal = torch.nn.functional.interpolate(
                    surf_normal.unsqueeze(0),
                    size=rend_normal.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0)
            normal_error_map = compute_normal_error_map(rend_normal, surf_normal).to(device)
        else:
            normal_error_map = torch.zeros_like(photo_error_map)

        points = self.get_xyz.detach()
        try:
            grid, valid, _ = project_points_to_camera(points, viewpoint_cam)
        except Exception:
            self.last_reliability_mean = float(self._reliability.mean().detach().cpu())
            self.last_reliability_min = float(self._reliability.min().detach().cpu())
            self.last_reliability_max = float(self._reliability.max().detach().cpu())
            self.last_reliability_valid_ratio = 0.0
            return

        valid = valid.to(device)
        if visibility_filter is not None:
            visibility_filter = visibility_filter.reshape(-1).bool().to(device)
            if visibility_filter.shape[0] == valid.shape[0]:
                valid = valid & visibility_filter

        photo_error = sample_map_at_points(
            photo_error_map,
            grid,
            valid=valid,
            default=1.0,
        )
        feature_error = sample_map_at_points(
            feature_error_map,
            grid,
            valid=valid,
            default=1.0,
        )
        normal_error = sample_map_at_points(
            normal_error_map,
            grid,
            valid=valid,
            default=1.0,
        )

        photo_error = photo_error.reshape(n, -1).mean(dim=1, keepdim=True)
        feature_error = feature_error.reshape(n, -1).mean(dim=1, keepdim=True)
        normal_error = normal_error.reshape(n, -1).mean(dim=1, keepdim=True)

        if hasattr(viewpoint_cam, "photometric_confidence"):
            view_conf = sample_map_at_points(
                viewpoint_cam.photometric_confidence,
                grid,
                valid=valid,
                default=default_r,
            )
            view_conf = view_conf.reshape(n, -1).mean(dim=1, keepdim=True)
        else:
            view_conf = torch.ones((n, 1), device=device) * default_r

        mvs_prior = 0.5 * self.get_mvs_confidence.detach() + 0.5 * view_conf.detach()
        visibility_score = valid.float().reshape(-1, 1)

        new_reliability = update_reliability_ema(
            old_reliability=self._reliability,
            mvs_confidence=mvs_prior,
            photo_error=photo_error,
            feature_error=feature_error,
            normal_error=normal_error,
            visibility_score=visibility_score,
            momentum=getattr(opt, "reliability_momentum", 0.95) if opt is not None else 0.95,
            tau_photo=getattr(opt, "reliability_tau_photo", 0.1) if opt is not None else 0.1,
            tau_feat=getattr(opt, "reliability_tau_feat", 0.1) if opt is not None else 0.1,
            tau_normal=getattr(opt, "reliability_tau_normal", 0.1) if opt is not None else 0.1,
            min_r=getattr(opt, "reliability_min", 0.05) if opt is not None else 0.05,
            max_r=getattr(opt, "reliability_max", 0.95) if opt is not None else 0.95,
        )

        idx = valid.nonzero(as_tuple=False).reshape(-1)
        if idx.numel() > 0:
            self._reliability[idx] = new_reliability[idx]

        low = self._reliability < (getattr(opt, "prune_reliability_threshold", 0.25) if opt is not None else 0.25)
        low_flat = low.reshape(-1)
        self._reliability_bad_counter[low_flat] += 1
        self._reliability_bad_counter[~low_flat] = 0

        self.last_reliability_mean = float(self._reliability.mean().detach().cpu())
        self.last_reliability_min = float(self._reliability.min().detach().cpu())
        self.last_reliability_max = float(self._reliability.max().detach().cpu())
        self.last_reliability_valid_ratio = float(valid.float().mean().detach().cpu())
        self.last_reliability_updated = True
    
    def get_covariance(self, scaling_modifier = 1):
        return self.covariance_activation(self.get_xyz, self.get_scaling, scaling_modifier, self._rotation)

    def oneupSHdegree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    def create_from_pcd(self, pcd : BasicPointCloud, spatial_lr_scale : float):
        self.spatial_lr_scale = spatial_lr_scale
        fused_point_cloud = torch.tensor(np.asarray(pcd.points)).float().cuda()
        fused_color = RGB2SH(torch.tensor(np.asarray(pcd.colors)).float().cuda())
        features = torch.zeros((fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().cuda()
        features[:, :3, 0 ] = fused_color
        features[:, 3:, 1:] = 0.0

        print("Number of points at initialisation : ", fused_point_cloud.shape[0])

        dist2 = torch.clamp_min(distCUDA2(torch.from_numpy(np.asarray(pcd.points)).float().cuda()), 0.0000001)
        scales = torch.log(torch.sqrt(dist2))[...,None].repeat(1, 2)
        rots = torch.rand((fused_point_cloud.shape[0], 4), device="cuda")

        opacities = self.inverse_opacity_activation(0.1 * torch.ones((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda"))

        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._features_dc = nn.Parameter(features[:,:,0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(features[:,:,1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")
        self._set_default_reliability(fused_point_cloud.shape[0], fused_point_cloud.device)

    def create_from_all_depth(self, views, spatial_lr_scale):
        self.spatial_lr_scale = spatial_lr_scale
        opt = getattr(self, "reliability_options", None)

        self.view_indexs = []
        points_list = []
        color_list = []
        fea_list = []
        conf_list = []

        idx_tensor = torch.zeros(len(views), device="cuda")
        view_idx = 0

        for view in views:
            # 恢复全量点，一一对应
            view_points = view.points
            view_color = view.original_image.cuda().reshape(3, -1).permute(1, 0)

            if view.feature.dim() == 4:
                feature_map = view.feature.squeeze(0)   # [C, H, W]
            else:
                feature_map = view.feature

            view_feature = feature_map.reshape(feature_map.shape[0], -1).permute(1, 0)

            # 置信度
            if hasattr(view, "point_confidence"):
                view_conf = view.point_confidence
            else:
                view_conf = torch.ones(view_points.shape[0], device="cuda") * 0.1

            assert view_points.shape[0] == view_color.shape[0], \
                f"points/color size mismatch: {view_points.shape[0]} vs {view_color.shape[0]}"
            assert view_points.shape[0] == view_feature.shape[0], \
                f"points/feature size mismatch: {view_points.shape[0]} vs {view_feature.shape[0]}"
            assert view_points.shape[0] == view_conf.shape[0], \
                f"points/confidence size mismatch: {view_points.shape[0]} vs {view_conf.shape[0]}"

            points_list.append(view_points)
            color_list.append(view_color)
            fea_list.append(view_feature)
            conf_list.append(view_conf)

            # 恢复原始 view_indexs 结构
            view_idx_tensor = idx_tensor.clone()
            view_idx_tensor[view_idx] = 1
            view_idx_tensor = view_idx_tensor[:, None].repeat(1, view_points.shape[0]).reshape(-1, 1)
            self.view_indexs.append(view_idx_tensor)

            view_idx += 1

        pre_color = torch.cat(color_list, dim=0)
        pre_fea = torch.cat(fea_list, dim=0)
        fused_point_cloud = torch.cat(points_list, dim=0)

        self.pre_color = pre_color.clone()
        self.pre_all = torch.cat([pre_color, pre_fea], dim=-1).detach()

        self.point_confidence = torch.cat(conf_list, dim=0).detach()
        device = fused_point_cloud.device
        num_points = fused_point_cloud.shape[0]
        default_conf = getattr(opt, "reliability_default", 0.5) if opt is not None else 0.5

        conf = self.point_confidence if self.point_confidence is not None else None
        if conf is None:
            conf = torch.ones((num_points, 1), device=device) * default_conf
        else:
            conf = conf.to(device).reshape(-1, 1)
            if conf.shape[0] != num_points:
                conf = torch.ones((num_points, 1), device=device) * default_conf

        self._mvs_confidence = init_reliability_from_confidence(
            conf,
            min_r=getattr(opt, "reliability_min", 0.05) if opt is not None else 0.05,
            max_r=getattr(opt, "reliability_max", 0.95) if opt is not None else 0.95,
            default=default_conf,
        ).to(device)
        self._reliability = self._mvs_confidence.clone().detach()
        self._reliability_bad_counter = torch.zeros(
            (num_points, 1),
            dtype=torch.int32,
            device=device,
        )

        fused_point_cloud_color = pre_color
        fused_color = RGB2SH(fused_point_cloud_color)

        features = torch.zeros(
            (fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)
        ).float().cuda()

        features[:, :3, 0] = fused_color
        features[:, 3:, 1:] = 0.0
        dist2 = torch.clamp_min(distCUDA2(fused_point_cloud).float().cuda(), 0.0000001)
        base_scales = torch.log(torch.sqrt(dist2))[..., None].repeat(1, 2)
        use_reliability = bool(getattr(opt, "use_reliability", False)) if opt is not None else False
        init_mode = getattr(opt, "init_mode", self.init_mode) if opt is not None else self.init_mode
        
        if self.use_conf_init:
            # confidence-aware init
            scales = base_scales + 0.2 * (1.0 - self.point_confidence).unsqueeze(-1)

            init_opacity = (0.05 + 0.15 * self.point_confidence).clamp(0.05, 0.20)
            opacities = self.inverse_opacity_activation(init_opacity[:, None])
        else:
            # baseline init
            scales = base_scales
            opacities = self.inverse_opacity_activation(
                0.1 * torch.ones((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda")
            )

        if use_reliability and init_mode == "reliability_exp":
            opacity_value = reliability_to_opacity(
                self._reliability,
                a=getattr(opt, "opacity_conf_a", 4.0),
                b=getattr(opt, "opacity_conf_b", -2.0),
            ).to(device)
            opacities = self.inverse_opacity_activation(opacity_value)

            base_scale = torch.exp(scales)
            adjusted_scale = reliability_adjust_scale(
                base_scale,
                self._reliability,
                gamma=getattr(opt, "scale_conf_gamma", 0.5),
            ).to(device)
            scales = torch.log(torch.clamp(adjusted_scale, min=1e-8))

        rots = torch.rand((fused_point_cloud.shape[0], 4), device="cuda")
        print(f"[MODULE] init_mode = {self.init_mode}")
        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._features_dc = nn.Parameter(features[:, :, 0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(features[:, :, 1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))

        self.density_mask = torch.ones((fused_point_cloud.shape[0], 1), device="cuda")
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")
        self.check_reliability_consistency()



    def get_point_from_depth(self, depth, view):
        K = view.K.float()
        w2c = view.w2c.float()

        _, h, w = depth.shape
        u = torch.arange(0, w, device=depth.device).unsqueeze(0).repeat(h, 1).float()# h w 
        v = torch.arange(0, h, device=depth.device).unsqueeze(1).repeat(1, w).float()# h w 
        ones = torch.ones_like(u)# h w 
        image_coor = (torch.stack([u, v, ones], dim=-1) * depth[0, :, :, None]).reshape(-1, 3)[:, :, None]  # h w 3 - > n 3 1
        cam_coor = torch.matmul(torch.inverse(K[None]), image_coor)#1 3 3 @ n 3 1-> n 3 1
        cam_coor_h = torch.cat([cam_coor, torch.ones_like(cam_coor[:, 1, None, :])], dim=1)#  n 4 1 
        world_coor_h = torch.matmul(torch.inverse(w2c[None]),  cam_coor_h)#n 4 1
        point_cloud = world_coor_h[:, :3, 0] /  world_coor_h[:, 3] # n 3
        #point_cloud.reshape(h, w, -1),
        return  point_cloud

    def training_setup(self, training_args):
        self.percent_dense = training_args.percent_dense
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")

        l = [
            {'params': [self._xyz], 'lr': training_args.position_lr_init * self.spatial_lr_scale, "name": "xyz"},
            {'params': [self._features_dc], 'lr': training_args.feature_lr, "name": "f_dc"},
            {'params': [self._features_rest], 'lr': training_args.feature_lr / 20.0, "name": "f_rest"},
            {'params': [self._opacity], 'lr': training_args.opacity_lr, "name": "opacity"},
            {'params': [self._scaling], 'lr': training_args.scaling_lr, "name": "scaling"},
            {'params': [self._rotation], 'lr': training_args.rotation_lr, "name": "rotation"}
        ]

        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
        self.xyz_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init*self.spatial_lr_scale,
                                                    lr_final=training_args.position_lr_final*self.spatial_lr_scale,
                                                    lr_delay_mult=training_args.position_lr_delay_mult,
                                                    max_steps=training_args.position_lr_max_steps)

    def update_learning_rate(self, iteration):
        ''' Learning rate scheduling per step '''
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                lr = self.xyz_scheduler_args(iteration)
                param_group['lr'] = lr
                return lr

    def construct_list_of_attributes(self):
        l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        # All channels except the 3 DC
        for i in range(self._features_dc.shape[1]*self._features_dc.shape[2]):
            l.append('f_dc_{}'.format(i))
        for i in range(self._features_rest.shape[1]*self._features_rest.shape[2]):
            l.append('f_rest_{}'.format(i))
        l.append('opacity')
        for i in range(self._scaling.shape[1]):
            l.append('scale_{}'.format(i))
        for i in range(self._rotation.shape[1]):
            l.append('rot_{}'.format(i))
        return l

    def save_ply(self, path):
        mkdir_p(os.path.dirname(path))

        xyz = self._xyz.detach().cpu().numpy()
        normals = np.zeros_like(xyz)
        f_dc = self._features_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        f_rest = self._features_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        opacities = self._opacity.detach().cpu().numpy()
        scale = self._scaling.detach().cpu().numpy()
        rotation = self._rotation.detach().cpu().numpy()

        dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes()]

        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        attributes = np.concatenate((xyz, normals, f_dc, f_rest, opacities, scale, rotation), axis=1)
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(path)

        if self._reliability is not None and self._reliability.numel() > 0:
            self.check_reliability_consistency()
            rel_path = path.replace(".ply", "_reliability.pt")
            torch.save(
                {
                    "reliability": self._reliability.detach().cpu(),
                    "mvs_confidence": self._mvs_confidence.detach().cpu(),
                    "bad_counter": self._reliability_bad_counter.detach().cpu(),
                },
                rel_path,
            )

    def reset_opacity(self):
        opacities_new = self.inverse_opacity_activation(torch.min(self.get_opacity, torch.ones_like(self.get_opacity)*0.01))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        self._opacity = optimizable_tensors["opacity"]

    def load_ply(self, path):
        plydata = PlyData.read(path)

        xyz = np.stack((np.asarray(plydata.elements[0]["x"]),
                        np.asarray(plydata.elements[0]["y"]),
                        np.asarray(plydata.elements[0]["z"])),  axis=1)
        opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]

        features_dc = np.zeros((xyz.shape[0], 3, 1))
        features_dc[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc_0"])
        features_dc[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc_1"])
        features_dc[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc_2"])

        extra_f_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_rest_")]
        extra_f_names = sorted(extra_f_names, key = lambda x: int(x.split('_')[-1]))
        assert len(extra_f_names)==3*(self.max_sh_degree + 1) ** 2 - 3
        features_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
        for idx, attr_name in enumerate(extra_f_names):
            features_extra[:, idx] = np.asarray(plydata.elements[0][attr_name])
        # Reshape (P,F*SH_coeffs) to (P, F, SH_coeffs except DC)
        features_extra = features_extra.reshape((features_extra.shape[0], 3, (self.max_sh_degree + 1) ** 2 - 1))

        scale_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("scale_")]
        scale_names = sorted(scale_names, key = lambda x: int(x.split('_')[-1]))
        scales = np.zeros((xyz.shape[0], len(scale_names)))
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(plydata.elements[0][attr_name])

        rot_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rot")]
        rot_names = sorted(rot_names, key = lambda x: int(x.split('_')[-1]))
        rots = np.zeros((xyz.shape[0], len(rot_names)))
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray(plydata.elements[0][attr_name])

        self._xyz = nn.Parameter(torch.tensor(xyz, dtype=torch.float, device="cuda").requires_grad_(True))
        self._features_dc = nn.Parameter(torch.tensor(features_dc, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(torch.tensor(features_extra, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._opacity = nn.Parameter(torch.tensor(opacities, dtype=torch.float, device="cuda").requires_grad_(True))
        self._scaling = nn.Parameter(torch.tensor(scales, dtype=torch.float, device="cuda").requires_grad_(True))
        self._rotation = nn.Parameter(torch.tensor(rots, dtype=torch.float, device="cuda").requires_grad_(True))

        self.active_sh_degree = self.max_sh_degree
        rel_path = path.replace(".ply", "_reliability.pt")
        n = self._xyz.shape[0]
        device = self._xyz.device

        if os.path.exists(rel_path):
            rel_data = torch.load(rel_path, map_location=device)
            self._reliability = rel_data.get(
                "reliability",
                torch.ones((n, 1), device=device) * 0.5,
            ).to(device).reshape(-1, 1).detach()
            self._mvs_confidence = rel_data.get(
                "mvs_confidence",
                torch.ones((n, 1), device=device) * 0.5,
            ).to(device).reshape(-1, 1).detach()
            self._reliability_bad_counter = rel_data.get(
                "bad_counter",
                torch.zeros((n, 1), dtype=torch.int32, device=device),
            ).to(device).reshape(-1, 1).to(dtype=torch.int32).detach()
        else:
            self._set_default_reliability(n, device)

        self.check_reliability_consistency()

    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(group['params'][0], None)
                if stored_state is not None:
                    stored_state["exp_avg"] = torch.zeros_like(tensor)
                    stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                    del self.optimizer.state[group['params'][0]]
                    group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                    self.optimizer.state[group['params'][0]] = stored_state
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def _prune_optimizer(self, mask):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter((group["params"][0][mask].requires_grad_(True)))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def prune_points(self, mask):
        mask = mask.reshape(-1).bool().to(self.get_xyz.device)
        if mask.numel() != self.get_xyz.shape[0]:
            raise ValueError(
                f"prune mask size mismatch: mask_numel={mask.numel()}, gaussian_num={self.get_xyz.shape[0]}"
            )

        self._ensure_reliability_state()
        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask)

        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        self.xyz_gradient_accum = self.xyz_gradient_accum[valid_points_mask]

        self.denom = self.denom[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]
        self._prune_reliability_state(valid_points_mask)
        self._prune_auxiliary_state(valid_points_mask)
        self.check_reliability_consistency()

    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            assert len(group["params"]) == 1
            extension_tensor = tensors_dict[group["name"]]
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:

                stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=0)
                stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=0)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def densification_postfix(
        self,
        new_xyz,
        new_features_dc,
        new_features_rest,
        new_opacities,
        new_scaling,
        new_rotation,
        new_reliability=None,
        new_mvs_confidence=None,
        new_reliability_bad_counter=None,
        new_pre_all=None,
        new_pre_color=None,
        new_point_confidence=None,
        new_view_indexs=None,
    ):
        num_new = int(new_xyz.shape[0])
        self.last_densify_actual_new += num_new
        device = new_xyz.device
        self._ensure_reliability_state()

        if new_reliability is None:
            new_reliability = torch.ones((num_new, 1), device=device) * 0.5
        else:
            new_reliability = new_reliability.to(device=device, dtype=self._reliability.dtype).reshape(-1, 1)

        if new_mvs_confidence is None:
            new_mvs_confidence = torch.ones((num_new, 1), device=device) * 0.5
        else:
            new_mvs_confidence = new_mvs_confidence.to(device=device, dtype=self._mvs_confidence.dtype).reshape(-1, 1)

        if new_reliability_bad_counter is None:
            new_reliability_bad_counter = torch.zeros((num_new, 1), dtype=torch.int32, device=device)
        else:
            new_reliability_bad_counter = (
                new_reliability_bad_counter.to(device=device)
                .reshape(-1, 1)
                .to(dtype=torch.int32)
            )

        if new_reliability.shape[0] != num_new:
            raise ValueError(
                f"new_reliability size mismatch: {new_reliability.shape[0]} vs {num_new}"
            )
        if new_mvs_confidence.shape[0] != num_new:
            raise ValueError(
                f"new_mvs_confidence size mismatch: {new_mvs_confidence.shape[0]} vs {num_new}"
            )
        if new_reliability_bad_counter.shape[0] != num_new:
            raise ValueError(
                f"new_reliability_bad_counter size mismatch: {new_reliability_bad_counter.shape[0]} vs {num_new}"
            )

        d = {"xyz": new_xyz,
        "f_dc": new_features_dc,
        "f_rest": new_features_rest,
        "opacity": new_opacities,
        "scaling" : new_scaling,
        "rotation" : new_rotation}

        optimizable_tensors = self.cat_tensors_to_optimizer(d)
        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]
        self._reliability = torch.cat(
            [self._reliability.to(device), new_reliability.detach()],
            dim=0,
        )
        self._mvs_confidence = torch.cat(
            [self._mvs_confidence.to(device), new_mvs_confidence.detach()],
            dim=0,
        )
        self._reliability_bad_counter = torch.cat(
            [self._reliability_bad_counter.to(device), new_reliability_bad_counter.detach()],
            dim=0,
        )
        if hasattr(self, "pre_all") and self.pre_all is not None:
            if new_pre_all is None:
                new_pre_all = torch.zeros((num_new, self.pre_all.shape[1]), device=device, dtype=self.pre_all.dtype)
            else:
                new_pre_all = new_pre_all.to(device=device, dtype=self.pre_all.dtype).reshape(num_new, self.pre_all.shape[1])
            self.pre_all = torch.cat([self.pre_all.to(device), new_pre_all.detach()], dim=0)
        if hasattr(self, "pre_color") and self.pre_color is not None:
            if new_pre_color is None:
                new_pre_color = torch.zeros((num_new, self.pre_color.shape[1]), device=device, dtype=self.pre_color.dtype)
            else:
                new_pre_color = new_pre_color.to(device=device, dtype=self.pre_color.dtype).reshape(num_new, self.pre_color.shape[1])
            self.pre_color = torch.cat([self.pre_color.to(device), new_pre_color.detach()], dim=0)
        if hasattr(self, "point_confidence") and self.point_confidence is not None:
            if new_point_confidence is None:
                new_point_confidence = torch.ones((num_new,), device=device, dtype=self.point_confidence.dtype) * 0.5
            else:
                new_point_confidence = new_point_confidence.to(device=device, dtype=self.point_confidence.dtype).reshape(-1)
            self.point_confidence = torch.cat([self.point_confidence.to(device).reshape(-1), new_point_confidence.detach()], dim=0)
        if hasattr(self, "density_mask") and self.density_mask is not None:
            new_density_mask = torch.ones((num_new, self.density_mask.shape[1]), device=device, dtype=self.density_mask.dtype)
            self.density_mask = torch.cat([self.density_mask.to(device), new_density_mask], dim=0)
        if hasattr(self, "view_indexs") and self.view_indexs is not None:
            appended_view_indexs = []
            for view_id, view_index in enumerate(self.view_indexs):
                view_index = view_index.to(device)
                if new_view_indexs is not None:
                    new_view_index = new_view_indexs[view_id].to(device=device, dtype=view_index.dtype).reshape(num_new, view_index.shape[1])
                else:
                    new_view_index = torch.zeros((num_new, view_index.shape[1]), device=device, dtype=view_index.dtype)
                appended_view_indexs.append(torch.cat([view_index, new_view_index.detach()], dim=0))
            self.view_indexs = appended_view_indexs

        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")
        self.check_reliability_consistency()

    def densify_and_split(self, grads, grad_threshold, scene_extent, N=2, reliability_gate=None):
        n_init_points = self.get_xyz.shape[0]
        self._ensure_reliability_state()
        # Extract points that satisfy the gradient condition
        padded_grad = torch.zeros((n_init_points), device="cuda")
        padded_grad[:grads.shape[0]] = grads.squeeze()
        selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.get_scaling, dim=1).values > self.percent_dense*scene_extent)
        if reliability_gate is not None:
            reliability_gate = reliability_gate.reshape(-1).bool().to(selected_pts_mask.device)
            if reliability_gate.numel() == grads.shape[0] and reliability_gate.shape != selected_pts_mask.shape:
                padded_gate = torch.zeros_like(selected_pts_mask)
                padded_gate[:reliability_gate.numel()] = reliability_gate
                reliability_gate = padded_gate
            if reliability_gate.shape == selected_pts_mask.shape:
                selected_pts_mask = torch.logical_and(selected_pts_mask, reliability_gate)

        stds = self.get_scaling[selected_pts_mask].repeat(N,1)
        stds = torch.cat([stds, 0 * torch.ones_like(stds[:,:1])], dim=-1)
        means = torch.zeros_like(stds)
        samples = torch.normal(mean=means, std=stds)
        rots = build_rotation(self._rotation[selected_pts_mask]).repeat(N,1,1)
        new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.get_xyz[selected_pts_mask].repeat(N, 1)
        new_scaling = self.scaling_inverse_activation(self.get_scaling[selected_pts_mask].repeat(N,1) / (0.8*N))
        new_rotation = self._rotation[selected_pts_mask].repeat(N,1)
        new_features_dc = self._features_dc[selected_pts_mask].repeat(N,1,1)
        new_features_rest = self._features_rest[selected_pts_mask].repeat(N,1,1)
        new_opacity = self._opacity[selected_pts_mask].repeat(N,1)
        new_reliability = self.get_reliability[selected_pts_mask].clone().detach().repeat(N, 1)
        new_mvs_confidence = self.get_mvs_confidence[selected_pts_mask].clone().detach().repeat(N, 1)
        new_reliability_bad_counter = torch.zeros_like(
            self._reliability_bad_counter[selected_pts_mask]
        ).repeat(N, 1)
        new_pre_all = self.pre_all[selected_pts_mask].clone().detach().repeat(N, 1) if hasattr(self, "pre_all") else None
        new_pre_color = self.pre_color[selected_pts_mask].clone().detach().repeat(N, 1) if hasattr(self, "pre_color") else None
        new_point_confidence = (
            self.point_confidence[selected_pts_mask].clone().detach().reshape(-1).repeat(N)
            if hasattr(self, "point_confidence")
            else None
        )
        new_view_indexs = (
            [view_index[selected_pts_mask].clone().detach().repeat(N, 1) for view_index in self.view_indexs]
            if hasattr(self, "view_indexs")
            else None
        )

        self.densification_postfix(
            new_xyz,
            new_features_dc,
            new_features_rest,
            new_opacity,
            new_scaling,
            new_rotation,
            new_reliability=new_reliability,
            new_mvs_confidence=new_mvs_confidence,
            new_reliability_bad_counter=new_reliability_bad_counter,
            new_pre_all=new_pre_all,
            new_pre_color=new_pre_color,
            new_point_confidence=new_point_confidence,
            new_view_indexs=new_view_indexs,
        )

        prune_filter = torch.cat((selected_pts_mask, torch.zeros(N * selected_pts_mask.sum(), device="cuda", dtype=bool)))
        self.prune_points(prune_filter)
        self.check_reliability_consistency()

    def densify_and_clone(self, grads, grad_threshold, scene_extent, reliability_gate=None):
        self._ensure_reliability_state()
        # Extract points that satisfy the gradient condition
        selected_pts_mask = torch.where(torch.norm(grads, dim=-1) >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.get_scaling, dim=1).values <= self.percent_dense*scene_extent)
        if reliability_gate is not None:
            reliability_gate = reliability_gate.reshape(-1).bool().to(selected_pts_mask.device)
            if reliability_gate.shape == selected_pts_mask.shape:
                selected_pts_mask = torch.logical_and(selected_pts_mask, reliability_gate)
        
        new_xyz = self._xyz[selected_pts_mask]
        new_features_dc = self._features_dc[selected_pts_mask]
        new_features_rest = self._features_rest[selected_pts_mask]
        new_opacities = self._opacity[selected_pts_mask]
        new_scaling = self._scaling[selected_pts_mask]
        new_rotation = self._rotation[selected_pts_mask]
        new_reliability = self.get_reliability[selected_pts_mask].clone().detach()
        new_mvs_confidence = self.get_mvs_confidence[selected_pts_mask].clone().detach()
        new_reliability_bad_counter = torch.zeros_like(
            self._reliability_bad_counter[selected_pts_mask]
        )
        new_pre_all = self.pre_all[selected_pts_mask].clone().detach() if hasattr(self, "pre_all") else None
        new_pre_color = self.pre_color[selected_pts_mask].clone().detach() if hasattr(self, "pre_color") else None
        new_point_confidence = (
            self.point_confidence[selected_pts_mask].clone().detach().reshape(-1)
            if hasattr(self, "point_confidence")
            else None
        )
        new_view_indexs = (
            [view_index[selected_pts_mask].clone().detach() for view_index in self.view_indexs]
            if hasattr(self, "view_indexs")
            else None
        )

        self.densification_postfix(
            new_xyz,
            new_features_dc,
            new_features_rest,
            new_opacities,
            new_scaling,
            new_rotation,
            new_reliability=new_reliability,
            new_mvs_confidence=new_mvs_confidence,
            new_reliability_bad_counter=new_reliability_bad_counter,
            new_pre_all=new_pre_all,
            new_pre_color=new_pre_color,
            new_point_confidence=new_point_confidence,
            new_view_indexs=new_view_indexs,
        )
        self.check_reliability_consistency()

    def densify_and_prune(self, max_grad, min_opacity, extent, max_screen_size, opt=None, iteration=None):
        self.last_densify_actual_new = 0
        self.last_densify_points_before = int(self._xyz.shape[0])
        self.last_densify_points_after = int(self._xyz.shape[0])
        self.last_prune_points_before = int(self._xyz.shape[0])
        self.last_prune_points_after = int(self._xyz.shape[0])
        self.last_prune_low_reliability_count = 0
        self.last_prune_low_opacity_count = 0
        self.last_prune_low_rel_and_low_opacity_count = 0
        self.last_prune_long_bad_count = 0

        grads = self.xyz_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0

        depth = self.get_xyz[:,2].clamp(min=1e-6)
        mean_depth = depth.mean()
        depth_weight = (depth / (mean_depth + 1e-6)).clamp(0.5, 2.0).reshape(-1, 1)
        prob = torch.rand_like(depth_weight)
        grads = grads * depth_weight * (prob < depth_weight)

        reliability_gate = None
        num_points = self.get_xyz.shape[0]
        self.last_densify_candidate_count = int(num_points)
        self.last_densify_selected_count = int(num_points)
        self.last_densify_gate_candidates = int(num_points)
        self.last_densify_gate_passed = int(num_points)
        if getattr(opt, "densify_mode", "base") == "reliability":
            self._ensure_reliability_state(opt)
            if self._reliability is not None and self._reliability.numel() > 0:
                reliability_gate = (
                    self.get_reliability.reshape(-1)
                    > getattr(opt, "densify_reliability_threshold", 0.35)
                )
                if reliability_gate.numel() == num_points:
                    self.last_densify_candidate_count = int(reliability_gate.numel())
                    self.last_densify_selected_count = int(reliability_gate.sum().detach().cpu())
                    self.last_densify_gate_candidates = self.last_densify_candidate_count
                    self.last_densify_gate_passed = self.last_densify_selected_count
                else:
                    reliability_gate = None

        self.densify_and_clone(grads, max_grad, extent, reliability_gate=reliability_gate)
        self.densify_and_split(grads, max_grad, extent, reliability_gate=reliability_gate)

        prune_mask = (self.get_opacity < min_opacity).squeeze()
        if max_screen_size:
            big_points_vs = self.max_radii2D > max_screen_size
            big_points_ws = self.get_scaling.max(dim=1).values > 0.1 * extent
            prune_mask = torch.logical_or(torch.logical_or(prune_mask, big_points_vs), big_points_ws)

        base_prune_mask = prune_mask.clone()
        reliability_prune_mask = torch.zeros_like(prune_mask, dtype=torch.bool)
        if (
            getattr(opt, "prune_mode", "base") == "reliability"
            and iteration is not None
            and iteration > getattr(opt, "reliability_prune_after", 1000)
        ):
            self._ensure_reliability_state(opt)
            if self._reliability is not None and self._reliability.numel() > 0:
                reliability = self.get_reliability.reshape(-1)
                opacity = self.get_opacity.reshape(-1)
                if reliability.shape[0] == prune_mask.reshape(-1).shape[0]:
                    low_reliability = reliability < getattr(opt, "prune_reliability_threshold", 0.25)
                    low_opacity = opacity < getattr(opt, "low_reliability_opacity_threshold", 0.01)
                    low_rel_and_low_opacity = torch.logical_and(low_reliability, low_opacity)
                    self.last_prune_low_reliability_count = int(low_reliability.sum().detach().cpu())
                    self.last_prune_low_opacity_count = int(low_opacity.sum().detach().cpu())
                    self.last_prune_low_rel_and_low_opacity_count = int(
                        low_rel_and_low_opacity.sum().detach().cpu()
                    )
                    reliability_prune_mask = low_rel_and_low_opacity
                    if (
                        self._reliability_bad_counter is not None
                        and self._reliability_bad_counter.numel() > 0
                    ):
                        long_bad = self._reliability_bad_counter.reshape(-1) >= 3
                        self.last_prune_long_bad_count = int(long_bad.sum().detach().cpu())
                        reliability_prune_mask = torch.logical_or(
                            reliability_prune_mask,
                            torch.logical_and(long_bad, low_opacity),
                        )
                    reliability_prune_mask = reliability_prune_mask.reshape_as(prune_mask)
                    prune_mask = torch.logical_or(prune_mask, reliability_prune_mask)

        self.last_prune_base_count = int(base_prune_mask.sum().detach().cpu())
        self.last_prune_reliability_count = int(reliability_prune_mask.sum().detach().cpu())
        self.last_prune_total_count = int(prune_mask.sum().detach().cpu())
        self.last_prune_points_before = int(self._xyz.shape[0])
        self.prune_points(prune_mask)
        self.last_prune_points_after = int(self._xyz.shape[0])
        self.last_densify_points_after = int(self._xyz.shape[0])
        self.check_reliability_consistency()

        torch.cuda.empty_cache()

    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        self.xyz_gradient_accum[update_filter] += torch.norm(viewspace_point_tensor.grad[update_filter], dim=-1, keepdim=True)
        self.denom[update_filter] += 1
    def _update_points_legacy(self, views, nccs, points_nccs, render_points, render_normals):
        """
        Confidence-gated selective Gaussian update.
        在原始 NCC 选择基础上，引入 point_confidence 进行软更新。
        """
        for i, (view, ncc, points_ncc, render_point, normal) in enumerate(
            zip(views, nccs, points_nccs, render_points, render_normals)
        ):
            # 当前视图对应的全局 Gaussian mask
            view_index = self.view_indexs[i].squeeze() > 0.5   # [N_total]

            # 点级 mask（当前视图下）
            selected_pts_mask = torch.logical_and(ncc < points_ncc, ncc < 0.5)   # [N_view]

            # 当前视图没有可更新点，直接跳过
            if selected_pts_mask.sum() == 0:
                continue

            # 扩展为全局 Gaussian mask
            selected_pts_mask_all = selected_pts_mask[None, :].repeat(3, 1).reshape(-1)  # n -> 3n
            selected_pts_mask_all = torch.logical_and(selected_pts_mask_all, view_index.cuda())

            new_xyz = self._xyz.clone()
            new_rotation = self._rotation.clone()
            new_scaling = self._scaling.clone()

            # 当前视图的像素级 normal -> 点级
            normal = normal.reshape(3, -1).permute(1, 0)   # [N_view, 3]
            points_xyz = render_point                       # [N_view, 3]

            sel_xyz = points_xyz[selected_pts_mask]        # [N_sel, 3]
            sel_normal = normal[selected_pts_mask]         # [N_sel, 3]

            min_scaling = self._scaling.min()
            sel_scaling = torch.ones((sel_xyz.shape[0], 2), dtype=torch.float, device="cuda") * min_scaling

            new_xyz[selected_pts_mask_all] = sel_xyz

            # 目前仍只更新 xyz，rotation / scaling 先不动
            # new_rotation[selected_pts_mask_all] = ...
            # new_scaling[selected_pts_mask_all] = ...

            optimizable_xyz = self.replace_tensor_to_optimizer(new_xyz, "xyz")
            self._xyz = optimizable_xyz["xyz"]



  
    def update_points(
        self,
        views,
        nccs,
        points_nccs,
        render_points,
        render_normals,
        mode="on",
        opt=None,
    ):
        """
        Selectively update Gaussian positions from rendered depth candidates.
        """
        def _candidate_better(new_score, old_score, margin, lower_is_better=True):
            if lower_is_better:
                return new_score < old_score - margin
            return new_score > old_score + margin

        def _expand_to_global_mask(local_mask, view_index):
            local_mask = local_mask.reshape(-1).bool()
            view_index = view_index.reshape(-1).bool().to(local_mask.device)
            repeat_count = max(1, view_index.numel() // max(local_mask.numel(), 1))
            expanded = local_mask[None, :].repeat(repeat_count, 1).reshape(-1)
            if expanded.numel() != view_index.numel():
                fixed = torch.zeros_like(view_index)
                count = min(fixed.numel(), expanded.numel())
                fixed[:count] = expanded[:count]
                expanded = fixed
            return torch.logical_and(expanded, view_index)

        mode = mode or "on"
        self.last_sgu_candidate_count = 0
        self.last_sgu_update_count = 0
        self.last_sgu_update_ratio = 0.0
        self.last_sgu_old_r_mean = 0.0
        self.last_sgu_updated_r_mean = 0.0
        self.last_sgu_candidate_ncc_mean = 0.0
        self.last_sgu_old_ncc_mean = 0.0
        self.last_sgu_candidate_ncc_nan_ratio = 0.0
        self.last_sgu_old_ncc_nan_ratio = 0.0
        self.last_sgu_base_update_count = 0
        self.last_sgu_gate_pass_count = 0
        self.last_sgu_final_update_count = 0
        self.last_sgu_candidate_old_r_mean = 0.0
        self.last_sgu_gate_old_r_mean = 0.0
        self.last_sgu_updated_old_r_mean = 0.0
        self.last_sgu_min_old_r = 0.0
        self.last_sgu_max_old_r = 0.0
        self.last_sgu_ratio_over_candidates = 0.0
        self.last_sgu_ratio_over_base_update = 0.0
        self.last_sgu_indices_shape = None
        self.last_sgu_candidate_indices_shape = None
        self.last_sgu_reliability_shape = None
        candidate_count = 0
        update_count = 0
        base_update_count = 0
        gate_pass_count = 0
        final_update_count = 0
        candidate_old_r_sum = self._xyz.new_tensor(0.0)
        candidate_old_r_count = 0
        gate_old_r_sum = self._xyz.new_tensor(0.0)
        gate_old_r_count = 0
        updated_old_r_sum = self._xyz.new_tensor(0.0)
        updated_old_r_count = 0
        updated_r_sum = self._xyz.new_tensor(0.0)
        updated_r_count = 0
        candidate_ncc_values = []
        old_ncc_values = []
        min_old_r = None
        max_old_r = None

        if mode == "reliability":
            self._ensure_reliability_state(opt)
        sgu_gate_mode = getattr(opt, "sgu_gate_mode", "soft") if opt is not None else "soft"

        for i, (view, ncc, points_ncc, render_point, normal) in enumerate(
            zip(views, nccs, points_nccs, render_points, render_normals)
        ):
            view_index = self.view_indexs[i].squeeze() > 0.5
            view_index = view_index.to(ncc.device)
            ncc = ncc.reshape(-1)
            points_ncc = points_ncc.reshape(-1)
            if render_point.dim() != 2:
                render_point = render_point.reshape(-1, render_point.shape[-1])
            if ncc.numel() != points_ncc.numel():
                aligned_count = min(ncc.numel(), points_ncc.numel(), render_point.shape[0])
                if aligned_count == 0:
                    continue
                ncc = ncc[:aligned_count]
                points_ncc = points_ncc[:aligned_count]
                render_point = render_point[:aligned_count]

            if mode == "reliability":
                local_global_idx = view_index.to(self._xyz.device).nonzero(as_tuple=False).reshape(-1)
                aligned_count = min(
                    ncc.numel(),
                    points_ncc.numel(),
                    render_point.shape[0],
                    local_global_idx.numel(),
                )
                if aligned_count == 0:
                    continue

                ncc = ncc[:aligned_count]
                points_ncc = points_ncc[:aligned_count]
                render_point = render_point[:aligned_count]
                candidate_indices = local_global_idx[:aligned_count]
                old_r = self._reliability[candidate_indices].reshape(-1).to(ncc.device)

                base_update = _candidate_better(
                    new_score=ncc,
                    old_score=points_ncc,
                    margin=getattr(opt, "sgu_update_margin", 0.02) if opt is not None else 0.02,
                    lower_is_better=True,
                )
                base_update = torch.logical_and(base_update, ncc < 0.5)
                assert old_r.shape[0] == base_update.shape[0], (
                    f"SGU reliability shape mismatch: old_r={old_r.shape}, base_update={base_update.shape}"
                )

                candidate_num = int(candidate_indices.shape[0])
                candidate_count += candidate_num
                base_count = int(base_update.sum().detach().cpu())
                base_update_count += base_count

                reliability_gate = old_r > (
                    getattr(opt, "sgu_reliability_threshold", 0.3) if opt is not None else 0.3
                )
                gate_count = int(reliability_gate.sum().detach().cpu())
                gate_pass_count += gate_count
                protect_high_reliability = ~(
                    (old_r > (getattr(opt, "sgu_keep_high_reliability", 0.75) if opt is not None else 0.75))
                    & (~base_update)
                )
                if sgu_gate_mode == "strict":
                    selected_pts_mask = base_update & reliability_gate
                elif sgu_gate_mode == "repair_low":
                    low_r = old_r < (
                        getattr(opt, "sgu_reliability_threshold", 0.3) if opt is not None else 0.3
                    )
                    selected_pts_mask = base_update & (reliability_gate | low_r)
                else:
                    selected_pts_mask = base_update & reliability_gate & protect_high_reliability
                assert selected_pts_mask.shape[0] == candidate_indices.shape[0], (
                    f"SGU update mask mismatch: update_mask={selected_pts_mask.shape}, "
                    f"candidate_indices={candidate_indices.shape}"
                )
                final_count = int(selected_pts_mask.sum().detach().cpu())
                final_update_count += final_count

                candidate_old_r_sum = candidate_old_r_sum + old_r.detach().to(self._xyz.device).sum()
                candidate_old_r_count += int(old_r.numel())
                if gate_count > 0:
                    gate_old_r_sum = gate_old_r_sum + old_r[reliability_gate].detach().to(self._xyz.device).sum()
                    gate_old_r_count += gate_count
                if final_count > 0:
                    updated_old_r_sum = updated_old_r_sum + old_r[selected_pts_mask].detach().to(self._xyz.device).sum()
                    updated_old_r_count += final_count
                candidate_ncc_values.append(ncc.detach())
                old_ncc_values.append(points_ncc.detach())

                local_min_old_r = old_r.detach().min()
                local_max_old_r = old_r.detach().max()
                min_old_r = local_min_old_r if min_old_r is None else torch.minimum(min_old_r, local_min_old_r)
                max_old_r = local_max_old_r if max_old_r is None else torch.maximum(max_old_r, local_max_old_r)
                self.last_sgu_indices_shape = tuple(candidate_indices.shape)
                self.last_sgu_candidate_indices_shape = tuple(candidate_indices.shape)
                self.last_sgu_reliability_shape = tuple(self._reliability.shape)

            else:
                selected_pts_mask = torch.logical_and(ncc < points_ncc, ncc < 0.5)
                candidate_count += int(selected_pts_mask.sum().detach().cpu())

            if selected_pts_mask.sum() == 0:
                continue

            if mode == "reliability":
                selected_global_idx = candidate_indices[selected_pts_mask.to(candidate_indices.device)]
            else:
                selected_pts_mask_all = _expand_to_global_mask(selected_pts_mask, view_index).to(self._xyz.device)
                selected_global_idx = selected_pts_mask_all.nonzero(as_tuple=False).reshape(-1)
            if selected_global_idx.numel() == 0:
                continue

            new_xyz = self._xyz.clone()
            points_xyz = render_point
            sel_xyz = points_xyz[selected_pts_mask].to(new_xyz.device)

            if selected_global_idx.numel() != sel_xyz.shape[0]:
                count = min(selected_global_idx.numel(), sel_xyz.shape[0])
                selected_global_idx = selected_global_idx[:count]
                sel_xyz = sel_xyz[:count]

            new_xyz[selected_global_idx] = sel_xyz

            optimizable_xyz = self.replace_tensor_to_optimizer(new_xyz, "xyz")
            self._xyz = optimizable_xyz["xyz"]

            if mode == "reliability" and selected_global_idx.numel() > 0:
                self._reliability[selected_global_idx] = torch.clamp(
                    self._reliability[selected_global_idx] + 0.02,
                    min=getattr(opt, "reliability_min", 0.05) if opt is not None else 0.05,
                    max=getattr(opt, "reliability_max", 0.95) if opt is not None else 0.95,
                )
                updated_r_sum = updated_r_sum + self._reliability[selected_global_idx].detach().sum()
                updated_r_count += int(selected_global_idx.numel())

            update_count += int(selected_global_idx.numel())

        self.last_sgu_candidate_count = int(candidate_count)
        self.last_sgu_update_count = int(update_count)
        self.last_sgu_update_ratio = float(update_count / max(candidate_count, 1))
        if mode == "reliability":
            assert gate_pass_count <= candidate_count, (
                f"SGU gate_pass_count should be <= candidate_count: {gate_pass_count} > {candidate_count}"
            )
            assert base_update_count <= candidate_count, (
                f"SGU base_update_count should be <= candidate_count: {base_update_count} > {candidate_count}"
            )
            assert final_update_count <= base_update_count, (
                f"SGU final_update_count should be <= base_update_count: {final_update_count} > {base_update_count}"
            )
            self.last_sgu_base_update_count = int(base_update_count)
            self.last_sgu_gate_pass_count = int(gate_pass_count)
            self.last_sgu_final_update_count = int(final_update_count)
            self.last_sgu_ratio_over_candidates = float(final_update_count / max(candidate_count, 1))
            self.last_sgu_ratio_over_base_update = float(final_update_count / max(base_update_count, 1))
            self.last_sgu_candidate_old_r_mean = (
                float((candidate_old_r_sum / candidate_old_r_count).detach().cpu())
                if candidate_old_r_count > 0
                else 0.0
            )
            self.last_sgu_gate_old_r_mean = (
                float((gate_old_r_sum / gate_old_r_count).detach().cpu())
                if gate_old_r_count > 0
                else 0.0
            )
            self.last_sgu_updated_old_r_mean = (
                float((updated_old_r_sum / updated_old_r_count).detach().cpu())
                if updated_old_r_count > 0
                else 0.0
            )
            self.last_sgu_old_r_mean = self.last_sgu_candidate_old_r_mean
            self.last_sgu_updated_r_mean = (
                float((updated_r_sum / updated_r_count).detach().cpu()) if updated_r_count > 0 else 0.0
            )
            self.last_sgu_candidate_ncc_mean = self._safe_tensor_mean(candidate_ncc_values)
            self.last_sgu_old_ncc_mean = self._safe_tensor_mean(old_ncc_values)
            self.last_sgu_candidate_ncc_nan_ratio = self._invalid_tensor_ratio(candidate_ncc_values)
            self.last_sgu_old_ncc_nan_ratio = self._invalid_tensor_ratio(old_ncc_values)
            self.last_sgu_min_old_r = float(min_old_r.detach().cpu()) if min_old_r is not None else 0.0
            self.last_sgu_max_old_r = float(max_old_r.detach().cpu()) if max_old_r is not None else 0.0
