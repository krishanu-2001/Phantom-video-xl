import pandas as pd
import os
import argparse
import json


parser = argparse.ArgumentParser()

parser.add_argument(
    "--eval_file",
    type=str,
    default="eval_split_0.csv",
)
parser.add_argument(
    "--gpu",
    type=str,
    default="0",
)

args = parser.parse_args()


os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu


df = pd.read_csv(args.eval_file)
with open("/home/aj38253/vr/data2.json","r") as f:
    data = json.load(f)

video_ids = df["video_id"].tolist()

for video_id in video_ids:
    for ele in os.listdir(f"/hdd1/aj38253/vr/videos/{video_id}_slices"):
        os.makedirs("/hdd1/aj/baseline_videos/",exist_ok=True)
        if ele.startswith("slice"):
            slice_id = ele.strip().split("_")[-1]
            prompt = data[video_id]['steps'][int(slice_id)]['text']
            os.makedirs(f"/hdd1/aj38253/vr/baseline_videos/{video_id}",exist_ok=True)
            save_file = f"/hdd1/aj38253/vr/baseline_videos/{video_id}/slice_{slice_id}.mp4"
            command = f"""python generate.py --task s2v-1.3B --size 832*480 --ckpt_dir /hdd1/aj/Wan2.1-T2V-1.3B --phantom_ckpt /hdd1/aj/Phantom-Wan-Models/Phantom-Wan-1.3B.pth  --prompt \"{prompt}\" --base_seed 42 --ref_image \"kitchen_background.jpg\" --save_file \"{save_file}\""""
            os.system(command)



