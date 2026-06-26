import os
import time

scenes = [24, 37, 40, 55, 63, 65, 69, 83, 97, 105, 106, 110, 114, 118, 122]
#scenes = [ 37,40, 55, 63, 65, 69, 83, 97, 105, 106, 110, 114, 118, 122]
num_clusters = [1,500,500,500,500,1,1,1,1,1,1,1,1,1,1]
#num_clusters = [500,500,500,500,1,1,1,1,1,1,1,1,1,1]
depth_truncs = [3,6,6,6,6,3,3,3,3,3,3,3,3,3,3]
#depth_truncs = [6,6,6,6,3,3,3,3,3,3,3,3,3,3]

factors = [2] * len(scenes)

dtu_path = "/root/autodl-tmp/sparse2dgs/dtu_input"
output_path = "/root/autodl-tmp/sparse2dgs/dtu_output"

gpu_id = 0

dry_run = False


def run_scene(scene, factor, num_cluster, depth_trunc):

    scene_name = f"scan{scene}"
    source = f"{dtu_path}/{scene_name}"

    common_args = (
        f"--quiet --skip_train "
        f"--depth_ratio 1.0 "
        f"--num_cluster {num_cluster} "
        f"--voxel_size 0.004 "
        f"--sdf_trunc 0.016 "
        f"--depth_trunc {depth_trunc}"
    )

    cmd = (
        f"OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES={gpu_id} "
        f"python render.py --iteration 7000 "
        f"-s {source} "
        f"-m {output_path}/{scene_name}/a_sgu_mode "
        f"{common_args}"
    )

    print("\n==============================")
    print(f"Start scene {scene_name} ")
    print(cmd)
    print("==============================\n")

    if not dry_run:
        os.system(cmd)

    print(f"\nFinish scene {scene_name}\n")


for scene, factor, num_cluster, depth_trunc in zip(scenes, factors, num_clusters, depth_truncs):

    run_scene(scene, factor, num_cluster, depth_trunc)

    # 可选：每个任务之间暂停几秒
    time.sleep(5)


print("All scenes finished.")
