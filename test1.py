import os

cmd = (
    f"python train.py "
    f"-s  /root/autodl-tmp/sparse2dgs/bmvs/bear_3v_front "
    f"-m /root/autodl-tmp/sparse2dgs/bmvs_output/bear_3v_front "  
    f"-r 2 --depth_ratio 1 --lambda_dist 1000 --init_mode conf "
    f" --feature_mode conf  --dgpr_mode conf  --dgpr_source_mode single "  
)
print(cmd)
os.system(cmd)

cmd = (
    f"python render.py "
    f"-s  /root/autodl-tmp/sparse2dgs/bmvs/bear_3v_front "
    f"-m /root/autodl-tmp/sparse2dgs/bmvs_output/bear_3v_front "  
    f"--iteration 7000  --skip_train  --skip_test  --depth_ratio 1 "
    f"--voxel_size 0.004 --sdf_trunc 0.016  --depth_trunc 3.0 --num_cluster 50 "  
)
print(cmd)
os.system(cmd)



cmd = (
    f"python train.py "
    f"-s  /root/autodl-tmp/sparse2dgs/bmvs/dog_3v_front "
    f"-m /root/autodl-tmp/sparse2dgs/bmvs_output/dog_3v_front "  
    f"-r 2 --depth_ratio 1 --lambda_dist 1000 --init_mode conf "
    f" --feature_mode conf  --dgpr_mode conf  --dgpr_source_mode single "  
)
print(cmd)
os.system(cmd)

cmd = (
    f"python render.py "
    f"-s  /root/autodl-tmp/sparse2dgs/bmvs/dog_3v_front "
    f"-m /root/autodl-tmp/sparse2dgs/bmvs_output/dog_3v_front "  
    f"--iteration 7000  --skip_train  --skip_test  --depth_ratio 1 "
    f"--voxel_size 0.004 --sdf_trunc 0.016  --depth_trunc 3.0 --num_cluster 50 "  
)
print(cmd)
os.system(cmd)

cmd = (
    f"python train.py "
    f"-s  /root/autodl-tmp/sparse2dgs/bmvs/man_3v_front "
    f"-m /root/autodl-tmp/sparse2dgs/bmvs_output/man_3v_front "  
    f"-r 2 --depth_ratio 1 --lambda_dist 1000 --init_mode conf "
    f" --feature_mode conf  --dgpr_mode conf  --dgpr_source_mode single "  
)
print(cmd)
os.system(cmd)

cmd = (
    f"python render.py "
    f"-s  /root/autodl-tmp/sparse2dgs/bmvs/man_3v_front "
    f"-m /root/autodl-tmp/sparse2dgs/bmvs_output/man_3v_front "  
    f"--iteration 7000  --skip_train  --skip_test  --depth_ratio 1 "
    f"--voxel_size 0.004 --sdf_trunc 0.016  --depth_trunc 3.0 --num_cluster 50 "  
)
print(cmd)
os.system(cmd)