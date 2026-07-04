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

from argparse import ArgumentParser, Namespace
import sys
import os

class GroupParams:
    pass

class ParamGroup:
    def __init__(self, parser: ArgumentParser, name : str, fill_none = False):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            shorthand = False
            if key.startswith("_"):
                shorthand = True
                key = key[1:]
            t = type(value)
            value = value if not fill_none else None 
            option_strings = ["--" + key]
            if shorthand:
                option_strings.append("-" + key[0:1])
            if any(option in parser._option_string_actions for option in option_strings):
                continue
            if shorthand:
                if t == bool:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, action="store_true")
                else:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, type=t)
            else:
                if t == bool:
                    group.add_argument("--" + key, default=value, action="store_true")
                else:
                    group.add_argument("--" + key, default=value, type=t)

    def extract(self, args):
        group = GroupParams()
        for arg in vars(args).items():
            if arg[0] in vars(self) or ("_" + arg[0]) in vars(self):
                setattr(group, arg[0], arg[1])
        return group

class ModelParams(ParamGroup): 
    def __init__(self, parser, sentinel=False):
        self.sh_degree = 3
        self._source_path = ""
        self._model_path = ""
        self._images = "images"
        self._resolution = 2
        self._white_background = False
        self.data_device = "cuda"
        self.eval = False
        self.render_items = ['RGB', 'Alpha', 'Normal', 'Depth', 'Edge', 'Curvature']
        self.init_mode = "mvs"  # mvs | conf | conf_linear | reliability_exp
        self.disable_conf_init = False
        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        g = super().extract(args)
        g.source_path = os.path.abspath(g.source_path)
        return g

class PipelineParams(ParamGroup):
    def __init__(self, parser):
        self.convert_SHs_python = False
        self.compute_cov3D_python = False
        self.depth_ratio = 0.0
        self.debug = False
        super().__init__(parser, "Pipeline Parameters")

class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        self.iterations = 70_00
        self.position_lr_init = 0.00016
        self.position_lr_final = 0.0000016
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 70_00
        self.feature_lr = 0.0025
        self.opacity_lr = 0.05
        self.scaling_lr = 0.005
        self.rotation_lr = 0.001
        self.percent_dense = 0.01
        self.lambda_dssim = 0.2
        self.lambda_dist = 1000
        self.lambda_normal = 0.05
        self.lambda_fea = 0.2
        self.lambda_dr = 1

        self.init_mode = "mvs"  # mvs | conf | conf_linear | reliability_exp
        self.use_reliability = False
        self.reliability_min = 0.05
        self.reliability_max = 0.95
        self.reliability_default = 0.5
        self.opacity_conf_a = 4.0
        self.opacity_conf_b = -2.0
        self.scale_conf_gamma = 0.5

        self.feature_mode = "conf"  # off | base | conf | curriculum_conf | dynamic_reliability
        self.feature_tau_start = 0.8
        self.feature_tau_mid = 0.6
        self.feature_tau_end = 0.4
        self.feature_temperature = 0.1
        self.feature_curriculum_stage1 = 0.3
        self.feature_curriculum_stage2 = 0.6

        self.dgpr_mode = "conf"  # off | base | conf | all | visibility_multi
        self.dgpr_source_mode = "all"  # single | all
        self.dgpr_num_sources = 2
        self.dgpr_min_conf = 0.2
        self.dgpr_depth_tau = 0.03
        self.dgpr_angle_tau = 0.5
        self.dgpr_weight_eps = 1e-6

        self.use_dynamic_reliability = False
        self.reliability_update_interval = 100
        self.reliability_momentum = 0.95
        self.reliability_tau_photo = 0.1
        self.reliability_tau_feat = 0.1
        self.reliability_tau_normal = 0.1

        self.sgu_mode = "on"  # off | on | reliability
        self.sgu_reliability_threshold = 0.3
        self.sgu_update_margin = 0.02
        self.sgu_keep_high_reliability = 0.75
        self.sgu_alpha_ncc = 1.0
        self.sgu_beta_reliability = 0.3
        self.sgu_gamma_normal = 0.2

        self.disable_softfeat = False
        self.single_source_disk = False
        self.disable_disk_conf = False
        self.opacity_cull = 0.05

        self.densify_mode = "base"  # base | reliability
        self.prune_mode = "base"  # base | reliability
        self.densify_reliability_threshold = 0.35
        self.prune_reliability_threshold = 0.25
        self.low_reliability_opacity_threshold = 0.01
        self.reliability_prune_after = 1000

        self.densification_interval = 100
        self.opacity_reset_interval = 1000
        self.densify_from_iter = 500
        self.densify_until_iter = 5_000
        self.densify_grad_threshold = 0.0002
        super().__init__(parser, "Optimization Parameters")

def get_combined_args(parser : ArgumentParser):
    cmdlne_string = sys.argv[1:]
    cfgfile_string = "Namespace()"
    args_cmdline = parser.parse_args(cmdlne_string)

    try:
        cfgfilepath = os.path.join(args_cmdline.model_path, "cfg_args")
        print("Looking for config file in", cfgfilepath)
        with open(cfgfilepath) as cfg_file:
            print("Config file found: {}".format(cfgfilepath))
            cfgfile_string = cfg_file.read()
    except TypeError:
        print("Config file not found at")
        pass
    args_cfgfile = eval(cfgfile_string)

    merged_dict = vars(args_cfgfile).copy()
    for k,v in vars(args_cmdline).items():
        if v != None:
            merged_dict[k] = v
    return Namespace(**merged_dict)
