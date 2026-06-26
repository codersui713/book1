import os

scenes = [24, 37, 40, 55, 63, 65, 69, 83, 97, 105, 106, 110, 114, 118, 122]
#scenes = [37]
data_base_path = "/root/autodl-tmp/sparse2dgs/dtu_input"
out_base_path = "/root/autodl-tmp/sparse2dgs/dtu_output"



gpu_id = 0

for scene in scenes:

    print(f"\n===== Start Scene {scene} =====\n")


    common_args = "--depth_ratio 1 --lambda_dist 1000 --init_mode conf --feature_mode conf --dgpr_mode conf  --dgpr_source_mode all  --sgu_mode on "

    cmd = (
        f"CUDA_VISIBLE_DEVICES={gpu_id} "
        f"python train.py "
        f"-s {data_base_path}/scan{scene} "
        f"-m {out_base_path}/scan{scene}/a_sgu_mode "
        f"-r 2 "
        f"{common_args}"
    )

    print(cmd)
    os.system(cmd)

    print(f"\n===== Finish Scene {scene} =====\n")
