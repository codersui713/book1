import os
import re
import csv
import time
import argparse
import subprocess
from pathlib import Path


# =========================
# Default DTU settings
# =========================

DEFAULT_SCENES = [24, 37, 40, 55, 63, 65, 69, 83, 97, 105, 106, 110, 114, 118, 122]

# Per-scene render/fusion settings from Sparse2DGS-style DTU script
NUM_CLUSTER_MAP = {
    24: 1, 37: 500, 40: 500, 55: 500, 63: 500,
    65: 1, 69: 1, 83: 1, 97: 1, 105: 1,
    106: 1, 110: 1, 114: 1, 118: 1, 122: 1,
}

DEPTH_TRUNC_MAP = {
    24: 3, 37: 6, 40: 6, 55: 6, 63: 6,
    65: 3, 69: 3, 83: 3, 97: 3, 105: 3,
    106: 3, 110: 3, 114: 3, 118: 3, 122: 3,
}


# =========================
# Method definitions
# =========================

RELIABILITY_ARGS = """
--use_reliability
--init_mode reliability_exp
--reliability_min 0.05
--reliability_max 0.95
--reliability_default 0.5
--opacity_conf_a 1.73
--opacity_conf_b -3.03
--scale_conf_gamma 0.5
--feature_mode curriculum_conf
--feature_tau_start 0.8
--feature_tau_mid 0.6
--feature_tau_end 0.4
--feature_temperature 0.1
--feature_curriculum_stage1 0.3
--feature_curriculum_stage2 0.6
"""

VISIBILITY_DGPR_ARGS = """
--dgpr_mode visibility_multi
--dgpr_num_sources 2
--dgpr_depth_tau 0.03
--dgpr_angle_tau 0.5
--dgpr_weight_eps 1e-6
--dgpr_source_mode all
"""

DYNAMIC_RELIABILITY_ARGS = """
--use_dynamic_reliability
--reliability_update_interval 100
--reliability_momentum 0.98
--reliability_tau_photo 0.2
--reliability_tau_feat 0.2
--reliability_tau_normal 0.2
"""

METHODS = {
    "A0": {
        "name": "A0_baseline",
        "train_args": """
            --init_mode conf
            --feature_mode conf
            --dgpr_mode conf
            --dgpr_source_mode all
        """,
    },
    "A1": {
        "name": "A1_reliability_init_feature",
        "train_args": RELIABILITY_ARGS + """
            --dgpr_mode conf
            --dgpr_source_mode all
        """,
    },
    "C1": {
        "name": "C1_visibility_main",
        "train_args": RELIABILITY_ARGS + VISIBILITY_DGPR_ARGS,
    },
    "C2": {
        "name": "C2_dynamic_reliability_full",
        "train_args": RELIABILITY_ARGS + VISIBILITY_DGPR_ARGS + DYNAMIC_RELIABILITY_ARGS,
    },
}


# =========================
# Helpers
# =========================

def clean_args(s: str) -> str:
    return " ".join(s.split())


def run_cmd(cmd: str, log_file: Path, dry_run: bool = False, stop_on_error: bool = True):
    log_file.parent.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 100)
    print(cmd)
    print("=" * 100 + "\n")

    if dry_run:
        return 0, ""

    output_lines = []

    with open(log_file, "w", encoding="utf-8") as f:
        process = subprocess.Popen(
            cmd,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        for line in process.stdout:
            print(line, end="")
            f.write(line)
            output_lines.append(line)

        process.wait()

    output = "".join(output_lines)

    if process.returncode != 0:
        msg = f"\n[ERROR] Command failed with return code {process.returncode}. Log: {log_file}\n"
        print(msg)
        if stop_on_error:
            raise RuntimeError(msg)

    return process.returncode, output


def parse_eval_output(output: str):
    """
    evaluate_single_scene.py usually ends with:
    1.5562815638619312 3.2311223035063352 2.393701933684133
    """
    float_line_pattern = re.compile(
        r"^\s*([-+]?\d*\.\d+|\d+)\s+([-+]?\d*\.\d+|\d+)\s+([-+]?\d*\.\d+|\d+)\s*$"
    )

    for line in reversed(output.strip().splitlines()):
        m = float_line_pattern.match(line)
        if m:
            return float(m.group(1)), float(m.group(2)), float(m.group(3))

    return None, None, None


def append_result(csv_path: Path, row: dict):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    exists = csv_path.exists()

    fieldnames = [
        "method_key", "method_name", "scene", "iteration",
        "num_cluster", "depth_trunc",
        "accuracy", "completeness", "overall",
        "mesh_path",
    ]

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def checkpoint_path(model_path: Path, iteration: int):
    return model_path / "point_cloud" / f"iteration_{iteration}" / "point_cloud.ply"


def mesh_path(model_path: Path, iteration: int):
    return model_path / "train" / f"ours_{iteration}" / "fuse_post.ply"


# =========================
# Main stages
# =========================

def train_one_scene(args, method_key: str, scene: int):
    method = METHODS[method_key]
    method_name = method["name"]

    source = Path(args.data_base_path) / f"scan{scene}"
    model_path = Path(args.output_root) / method_name / f"scan{scene}"
    ckpt = checkpoint_path(model_path, args.iteration)

    if ckpt.exists() and not args.force_train:
        print(f"[SKIP TRAIN] {method_name} scan{scene}: checkpoint exists: {ckpt}")
        return

    common_args = f"""
        -r 2
        --depth_ratio 1
        --lambda_dist 1000
        --sgu_mode on
        --densify_mode base
        --prune_mode base
        --iterations {args.iteration}
    """

    if args.quiet_train:
        common_args += " --quiet"

    cmd = (
        f"OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES={args.gpu} "
        f"python train.py "
        f"-s {source} "
        f"-m {model_path} "
        f"{clean_args(common_args)} "
        f"{clean_args(method['train_args'])}"
    )

    log_file = model_path / "logs" / f"train_{args.iteration}.log"
    run_cmd(cmd, log_file, dry_run=args.dry_run, stop_on_error=args.stop_on_error)


def render_one_scene(args, method_key: str, scene: int):
    method = METHODS[method_key]
    method_name = method["name"]

    source = Path(args.data_base_path) / f"scan{scene}"
    model_path = Path(args.output_root) / method_name / f"scan{scene}"

    n_cluster = NUM_CLUSTER_MAP[scene]
    depth_trunc = DEPTH_TRUNC_MAP[scene]

    mesh = mesh_path(model_path, args.iteration)

    if mesh.exists() and not args.force_render:
        print(f"[SKIP RENDER] {method_name} scan{scene}: mesh exists: {mesh}")
        return

    render_args = f"""
        --quiet
        --skip_train
        --depth_ratio 1.0
        --num_cluster {n_cluster}
        --voxel_size 0.004
        --sdf_trunc 0.016
        --depth_trunc {depth_trunc}
    """

    if not args.skip_train_render:
        render_args = render_args.replace("--skip_train", "")

    cmd = (
        f"OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES={args.gpu} "
        f"python render.py "
        f"--iteration {args.iteration} "
        f"-s {source} "
        f"-m {model_path} "
        f"{clean_args(render_args)}"
    )

    log_file = model_path / "logs" / f"render_{args.iteration}_cluster{n_cluster}_depth{depth_trunc}.log"
    run_cmd(cmd, log_file, dry_run=args.dry_run, stop_on_error=args.stop_on_error)

    if not args.dry_run and not mesh.exists():
        print(f"[WARNING] Expected mesh not found: {mesh}")
        print("如果这里没生成 mesh，可以重新运行时加 --no_skip_train_render。")


def eval_one_scene(args, method_key: str, scene: int):
    method = METHODS[method_key]
    method_name = method["name"]

    model_path = Path(args.output_root) / method_name / f"scan{scene}"
    mesh = mesh_path(model_path, args.iteration)

    n_cluster = NUM_CLUSTER_MAP[scene]
    depth_trunc = DEPTH_TRUNC_MAP[scene]

    if not mesh.exists():
        print(f"[SKIP EVAL] mesh not found: {mesh}")
        return

    eval_output_dir = (
        Path(args.eval_tmp_root)
        / method_name
        / f"scan{scene}_cluster{n_cluster}_depth{depth_trunc}"
    )
    eval_output_dir.mkdir(parents=True, exist_ok=True)

    cmd = (
        f"python {args.eval_script} "
        f"--input_mesh {mesh} "
        f"--scan_id {scene} "
        f"--output_dir {eval_output_dir} "
        f"--mask_dir {args.mask_dir} "
        f"--DTU {args.dtu_eval_dir}"
    )

    log_file = model_path / "logs" / f"eval_{args.iteration}_cluster{n_cluster}_depth{depth_trunc}.log"
    _, output = run_cmd(cmd, log_file, dry_run=args.dry_run, stop_on_error=args.stop_on_error)

    if args.dry_run:
        return

    acc, comp, overall = parse_eval_output(output)

    if acc is None:
        print(f"[WARNING] Could not parse eval result from log: {log_file}")
        return

    row = {
        "method_key": method_key,
        "method_name": method_name,
        "scene": scene,
        "iteration": args.iteration,
        "num_cluster": n_cluster,
        "depth_trunc": depth_trunc,
        "accuracy": acc,
        "completeness": comp,
        "overall": overall,
        "mesh_path": str(mesh),
    }

    append_result(Path(args.output_root) / "dtu_eval_results.csv", row)

    print("\n[RESULT]")
    print(f"{method_name} scan{scene}: Acc={acc:.6f}, Comp={comp:.6f}, Overall={overall:.6f}")
    print(f"CSV updated: {Path(args.output_root) / 'dtu_eval_results.csv'}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data_base_path", default="/root/autodl-tmp/sparse2dgs/dtu_input")
    parser.add_argument("--output_root", default="/root/autodl-tmp/sparse2dgs/dtu_output/reliability_dtu_7000")
    parser.add_argument("--mask_dir", default="/root/autodl-tmp/sparse2dgs/dtu_dataset/dtu")
    parser.add_argument("--dtu_eval_dir", default="/root/autodl-tmp/sparse2dgs/dtu_dataset/dtu_eval")
    parser.add_argument("--eval_script", default="scripts/eval_dtu/evaluate_single_scene.py")
    parser.add_argument("--eval_tmp_root", default="scripts/tmp/reliability_dtu_7000")

    parser.add_argument("--methods", nargs="+", default=["A0", "A1", "C1", "C2"], choices=list(METHODS.keys()))
    parser.add_argument("--scenes", nargs="+", type=int, default=DEFAULT_SCENES)
    parser.add_argument("--iteration", type=int, default=7000)
    parser.add_argument("--gpu", type=int, default=0)

    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_render", action="store_true")
    parser.add_argument("--skip_eval", action="store_true")

    parser.add_argument("--force_train", action="store_true")
    parser.add_argument("--force_render", action="store_true")
    parser.add_argument("--force_eval", action="store_true")

    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--stop_on_error", action="store_true")
    parser.add_argument("--quiet_train", action="store_true")

    parser.add_argument(
        "--no_skip_train_render",
        dest="skip_train_render",
        action="store_false",
        help="默认 render.py 使用 --skip_train；如果没有生成 train/ours_xxxx/fuse_post.ply，就加这个参数重跑。",
    )
    parser.set_defaults(skip_train_render=True)

    args = parser.parse_args()

    print("\n========== Pipeline Config ==========")
    print(f"Methods: {args.methods}")
    print(f"Scenes: {args.scenes}")
    print(f"Iteration: {args.iteration}")
    print(f"Output root: {args.output_root}")
    print("=====================================\n")

    for method_key in args.methods:
        method_name = METHODS[method_key]["name"]

        print("\n" + "#" * 120)
        print(f"# METHOD: {method_key} / {method_name}")
        print("#" * 120 + "\n")

        for scene in args.scenes:
            if scene not in NUM_CLUSTER_MAP or scene not in DEPTH_TRUNC_MAP:
                raise ValueError(f"Scene {scene} missing render params.")

            print("\n" + "-" * 100)
            print(f"Scene scan{scene} | method {method_key}")
            print("-" * 100 + "\n")

            if not args.skip_train:
                train_one_scene(args, method_key, scene)

            if not args.skip_render:
                render_one_scene(args, method_key, scene)

            if not args.skip_eval:
                eval_one_scene(args, method_key, scene)

            time.sleep(3)

    print("\nAll done.")
    print(f"Results CSV: {Path(args.output_root) / 'dtu_eval_results.csv'}")


if __name__ == "__main__":
    main()
