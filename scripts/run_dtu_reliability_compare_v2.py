import os
import re
import csv
import time
import argparse
import subprocess
from pathlib import Path


SCENES_DEFAULT = [24, 37, 40, 55, 63, 65, 69, 83, 97, 105, 106, 110, 114, 118, 122]

NUM_CLUSTER = {
    24: 1,
    37: 500,
    40: 500,
    55: 500,
    63: 500,
    65: 1,
    69: 1,
    83: 1,
    97: 1,
    105: 1,
    106: 1,
    110: 1,
    114: 1,
    118: 1,
    122: 1,
}

DEPTH_TRUNC = {
    24: 3,
    37: 6,
    40: 6,
    55: 6,
    63: 6,
    65: 3,
    69: 3,
    83: 3,
    97: 3,
    105: 3,
    106: 3,
    110: 3,
    114: 3,
    118: 3,
    122: 3,
}


BASE_COMMON = """
--quiet
--test_iterations -1
-r 2
--depth_ratio 1
--lambda_dist 1000
--sgu_mode on
--densify_mode base
--prune_mode base
"""


RELIABILITY_INIT_FEATURE = """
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


VISIBILITY_DGPR = """
--dgpr_mode visibility_multi
--dgpr_num_sources 2
--dgpr_depth_tau 0.03
--dgpr_angle_tau 0.5
--dgpr_weight_eps 1e-6
--dgpr_source_mode all
"""


DYNAMIC_RELIABILITY = """
--use_dynamic_reliability
--reliability_update_interval 100
--reliability_momentum 0.98
--reliability_tau_photo 0.2
--reliability_tau_feat 0.2
--reliability_tau_normal 0.2
"""


METHODS = {
    # 这个就是你原来的正常 baseline 目录名
    "A0": {
        "dirname": "a_sgu_mode",
        "desc": "baseline",
        "args": """
            --init_mode conf
            --feature_mode conf
            --dgpr_mode conf
            --dgpr_source_mode all
        """,
    },

    # reliability init + curriculum feature
    "A1": {
        "dirname": "a1_reliability_init_feature",
        "desc": "reliability_init_feature",
        "args": RELIABILITY_INIT_FEATURE + """
            --dgpr_mode conf
            --dgpr_source_mode all
        """,
    },

    # A1 + visibility-aware DGPR
    "C1": {
        "dirname": "c1_visibility_main",
        "desc": "visibility_main",
        "args": RELIABILITY_INIT_FEATURE + VISIBILITY_DGPR,
    },

    # C1 + dynamic reliability
    "C2": {
        "dirname": "c2_dynamic_full",
        "desc": "dynamic_reliability_full",
        "args": RELIABILITY_INIT_FEATURE + VISIBILITY_DGPR + DYNAMIC_RELIABILITY,
    },
}


def compact(s: str) -> str:
    return " ".join(s.split())


def run(cmd: str, log_path: Path, dry_run=False, stop_on_error=False):
    log_path.parent.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 120)
    print(cmd)
    print("=" * 120 + "\n")

    if dry_run:
        return ""

    output_lines = []

    with open(log_path, "w", encoding="utf-8") as f:
        f.write(cmd + "\n\n")
        f.flush()

        p = subprocess.Popen(
            cmd,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        for line in p.stdout:
            print(line, end="")
            f.write(line)
            output_lines.append(line)

        p.wait()

    output = "".join(output_lines)

    if p.returncode != 0:
        msg = f"[ERROR] command failed: {cmd}\nLog: {log_path}"
        print(msg)
        if stop_on_error:
            raise RuntimeError(msg)

    return output


def parse_eval(output: str):
    pat = re.compile(
        r"^\s*([-+]?\d*\.\d+|\d+)\s+([-+]?\d*\.\d+|\d+)\s+([-+]?\d*\.\d+|\d+)\s*$"
    )
    for line in reversed(output.strip().splitlines()):
        m = pat.match(line)
        if m:
            return float(m.group(1)), float(m.group(2)), float(m.group(3))
    return None


def model_dir(args, scene, method_key):
    return Path(args.output_base) / f"scan{scene}" / METHODS[method_key]["dirname"]


def source_dir(args, scene):
    return Path(args.data_base) / f"scan{scene}"


def checkpoint_file(args, scene, method_key):
    return model_dir(args, scene, method_key) / "point_cloud" / f"iteration_{args.iteration}" / "point_cloud.ply"


def mesh_file(args, scene, method_key):
    return model_dir(args, scene, method_key) / "train" / f"ours_{args.iteration}" / "fuse_post.ply"


def train_scene(args, scene, method_key):
    mdir = model_dir(args, scene, method_key)
    ckpt = checkpoint_file(args, scene, method_key)

    if ckpt.exists() and not args.force_train:
        print(f"[SKIP TRAIN] scan{scene} {method_key}: checkpoint exists")
        print(ckpt)
        return

    train_args = compact(BASE_COMMON + f" --iterations {args.iteration} " + METHODS[method_key]["args"])

    cmd = (
        f"OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES={args.gpu} "
        f"python train.py "
        f"-s {source_dir(args, scene)} "
        f"-m {mdir} "
        f"{train_args}"
    )

    log_path = mdir / "logs" / f"train_{args.iteration}.log"
    run(cmd, log_path, dry_run=args.dry_run, stop_on_error=args.stop_on_error)


def render_scene(args, scene, method_key):
    mdir = model_dir(args, scene, method_key)
    mesh = mesh_file(args, scene, method_key)

    n_cluster = NUM_CLUSTER[scene]
    depth_trunc = DEPTH_TRUNC[scene]

    if mesh.exists() and not args.force_render:
        print(f"[SKIP RENDER] scan{scene} {method_key}: mesh exists")
        print(mesh)
        return

    skip_train_flag = "--skip_train" if args.skip_train_render else ""

    render_args = compact(f"""
        --quiet
        {skip_train_flag}
        --depth_ratio 1.0
        --num_cluster {n_cluster}
        --voxel_size 0.004
        --sdf_trunc 0.016
        --depth_trunc {depth_trunc}
    """)

    cmd = (
        f"OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES={args.gpu} "
        f"python render.py "
        f"--iteration {args.iteration} "
        f"-s {source_dir(args, scene)} "
        f"-m {mdir} "
        f"{render_args}"
    )

    log_path = mdir / "logs" / f"render_{args.iteration}_cluster{n_cluster}_depth{depth_trunc}.log"
    run(cmd, log_path, dry_run=args.dry_run, stop_on_error=args.stop_on_error)

    if not args.dry_run and not mesh.exists():
        print(f"[WARN] mesh not found after rendering: {mesh}")
        print("如果这里没生成，重跑时加 --no_skip_train_render")


def eval_scene(args, scene, method_key):
    mdir = model_dir(args, scene, method_key)
    mesh = mesh_file(args, scene, method_key)

    if not mesh.exists():
        print(f"[SKIP EVAL] mesh not found: {mesh}")
        return

    n_cluster = NUM_CLUSTER[scene]
    depth_trunc = DEPTH_TRUNC[scene]

    eval_out = (
        Path(args.eval_tmp)
        / METHODS[method_key]["dirname"]
        / f"scan{scene}_cluster{n_cluster}_depth{depth_trunc}"
    )
    eval_out.mkdir(parents=True, exist_ok=True)

    cmd = (
        f"python {args.eval_script} "
        f"--input_mesh {mesh} "
        f"--scan_id {scene} "
        f"--output_dir {eval_out} "
        f"--mask_dir {args.mask_dir} "
        f"--DTU {args.dtu_eval}"
    )

    log_path = mdir / "logs" / f"eval_{args.iteration}_cluster{n_cluster}_depth{depth_trunc}.log"
    output = run(cmd, log_path, dry_run=args.dry_run, stop_on_error=args.stop_on_error)

    if args.dry_run:
        return

    parsed = parse_eval(output)
    if parsed is None:
        print(f"[WARN] could not parse eval result from {log_path}")
        return

    acc, comp, overall = parsed

    result_csv = Path(args.output_base) / f"dtu_results_{args.iteration}.csv"
    exists = result_csv.exists()

    with open(result_csv, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "method",
                "method_dir",
                "scene",
                "iteration",
                "num_cluster",
                "depth_trunc",
                "accuracy",
                "completeness",
                "overall",
                "mesh",
            ],
        )
        if not exists:
            writer.writeheader()

        writer.writerow({
            "method": method_key,
            "method_dir": METHODS[method_key]["dirname"],
            "scene": scene,
            "iteration": args.iteration,
            "num_cluster": n_cluster,
            "depth_trunc": depth_trunc,
            "accuracy": acc,
            "completeness": comp,
            "overall": overall,
            "mesh": str(mesh),
        })

    print("\n[RESULT]")
    print(f"{method_key} scan{scene}: Acc={acc:.6f}, Comp={comp:.6f}, Overall={overall:.6f}")
    print(f"CSV: {result_csv}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data_base", default="/root/autodl-tmp/sparse2dgs/dtu_input")
    parser.add_argument("--output_base", default="/root/autodl-tmp/sparse2dgs/dtu_output")
    parser.add_argument("--mask_dir", default="/root/autodl-tmp/sparse2dgs/dtu_dataset/dtu")
    parser.add_argument("--dtu_eval", default="/root/autodl-tmp/sparse2dgs/dtu_dataset/dtu_eval")
    parser.add_argument("--eval_script", default="scripts/eval_dtu/evaluate_single_scene.py")
    parser.add_argument("--eval_tmp", default="scripts/tmp/dtu_reliability_compare_v2")

    parser.add_argument("--methods", nargs="+", default=["A0", "C2"], choices=list(METHODS.keys()))
    parser.add_argument("--scenes", nargs="+", type=int, default=SCENES_DEFAULT)
    parser.add_argument("--iteration", type=int, default=7000)
    parser.add_argument("--gpu", type=int, default=0)

    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_render", action="store_true")
    parser.add_argument("--skip_eval", action="store_true")

    parser.add_argument("--force_train", action="store_true")
    parser.add_argument("--force_render", action="store_true")

    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--stop_on_error", action="store_true")

    parser.add_argument("--no_skip_train_render", dest="skip_train_render", action="store_false")
    parser.set_defaults(skip_train_render=True)

    args = parser.parse_args()

    print("\n========== DTU Reliability Compare V2 ==========")
    print(f"Scenes: {args.scenes}")
    print(f"Methods: {args.methods}")
    print(f"Iteration: {args.iteration}")
    print(f"Output base: {args.output_base}")
    print("================================================\n")

    for method_key in args.methods:
        print("\n" + "#" * 120)
        print(f"# METHOD {method_key}: {METHODS[method_key]['desc']} / dir={METHODS[method_key]['dirname']}")
        print("#" * 120)

        for scene in args.scenes:
            print("\n" + "-" * 120)
            print(f"Scene scan{scene} | Method {method_key}")
            print("-" * 120)

            if scene not in NUM_CLUSTER:
                raise ValueError(f"Missing render setting for scan{scene}")

            if not args.skip_train:
                train_scene(args, scene, method_key)

            if not args.skip_render:
                render_scene(args, scene, method_key)

            if not args.skip_eval:
                eval_scene(args, scene, method_key)

            time.sleep(3)

    print("\nAll finished.")


if __name__ == "__main__":
    main()
