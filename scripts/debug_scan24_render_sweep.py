import os
import re
import subprocess
from pathlib import Path

scene = 24
iteration = 7000
gpu = 0

source = "/root/autodl-tmp/sparse2dgs/dtu_input/scan24"
model = "/root/autodl-tmp/sparse2dgs/dtu_output/reliability_dtu_7000/A0_baseline/scan24"

mask_dir = "/root/autodl-tmp/sparse2dgs/dtu_dataset/dtu"
dtu_eval = "/root/autodl-tmp/sparse2dgs/dtu_dataset/dtu_eval"
eval_script = "scripts/eval_dtu/evaluate_single_scene.py"

settings = [
    ("official_c1_d3", 1, 3),
    ("c1_d4", 1, 4),
    ("c1_d6", 1, 6),
    ("c500_d3", 500, 3),
    ("c500_d6", 500, 6),
]

def run(cmd):
    print("\n" + "=" * 100)
    print(cmd)
    print("=" * 100)
    p = subprocess.run(cmd, shell=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(p.stdout)
    return p.stdout

def parse_eval(out):
    pat = re.compile(r"^\s*([-+]?\d*\.\d+|\d+)\s+([-+]?\d*\.\d+|\d+)\s+([-+]?\d*\.\d+|\d+)\s*$")
    for line in reversed(out.strip().splitlines()):
        m = pat.match(line)
        if m:
            return float(m.group(1)), float(m.group(2)), float(m.group(3))
    return None

results = []

for name, num_cluster, depth_trunc in settings:
    render_cmd = (
        f"OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES={gpu} "
        f"python render.py --iteration {iteration} "
        f"-s {source} "
        f"-m {model} "
        f"--quiet --skip_train "
        f"--depth_ratio 1.0 "
        f"--num_cluster {num_cluster} "
        f"--voxel_size 0.004 "
        f"--sdf_trunc 0.016 "
        f"--depth_trunc {depth_trunc}"
    )
    run(render_cmd)

    mesh = f"{model}/train/ours_{iteration}/fuse_post.ply"
    out_dir = f"scripts/tmp/debug_scan24_A0_{name}"

    eval_cmd = (
        f"python {eval_script} "
        f"--input_mesh {mesh} "
        f"--scan_id {scene} "
        f"--output_dir {out_dir} "
        f"--mask_dir {mask_dir} "
        f"--DTU {dtu_eval}"
    )
    out = run(eval_cmd)
    parsed = parse_eval(out)

    if parsed:
        acc, comp, overall = parsed
        results.append((name, num_cluster, depth_trunc, acc, comp, overall))
    else:
        results.append((name, num_cluster, depth_trunc, None, None, None))

print("\n\n===== Scan24 Render Sweep Results =====")
for r in results:
    print(r)
