from __future__ import absolute_import
from __future__ import division
from __future__ import unicode_literals
from __future__ import print_function

import torch
from torch.utils.data import Dataset
import pickle
import torch.nn.functional as F
import numpy as np
import re
import pandas as pd
from collections import defaultdict
from torch.utils.data.dataloader import default_collate
import random
import json
import os
from torchvision.io import read_image


class Howto100M_DataLoader(Dataset):
    
    def __init__(self, video_dir, captions_path, frame_num=81, size=(832, 480)):

        super().__init__()
        self.frame_num = frame_num
        self.size = size  # (width, height)
        self.video_dir = video_dir
        with open(captions_path, 'r') as f:
            self.captions_dict = json.load(f)
        self.images = []
        self.videos = []
        self.captions = []

        for ele in os.listdir(video_dir):
            if ele.endswith("slices"):
                new_path = os.path.join(video_dir, ele)
                video_name = ele[:-7]
                for ele2 in os.listdir(new_path):
                    if ele2.startswith("slice"):
                        images = []
                        for ele3 in os.listdir(os.path.join(new_path, ele2)):
                            if ele3.endswith("png"):
                                tensor_image = read_image(os.path.join(new_path, ele2, ele3))
                                tensor_image = tensor_image.float() / 255.0
                                images.append(tensor_image)
                        images = torch.stack(images)
                        
                        self.images.append(os.path.join(new_path, ele2))
                        self.videos.append(os.path.join(new_path, ele2))
                        self.captions.append(self.captions_dict[ele[:-7]])




        # Build sample list: (video_name, start, end, text)
        self.samples = []
        for video_name, vinfo in self.captions_dict.items():
            starts = vinfo.get('start', [])
            ends = vinfo.get('end', [])
            texts = vinfo.get('text', [])
            for s, e, t in zip(starts, ends, texts):
                self.samples.append({
                    'video_name': video_name,
                    'start': s,
                    'end': e,
                    'text': t
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        video_name = sample['video_name']
        start = sample['start']
        end = sample['end']
        text = sample['text']

        # Read video segment using decord if available, otherwise fallback
        video_path = f"{self.video_dir}/{video_name}.mp4"

        try:
            import decord
            decord.bridge.set_bridge('torch')
            vr = decord.VideoReader(video_path, width=self.size[0], height=self.size[1])
            fps = vr.get_avg_fps()
            start_idx = int(round(start * fps))
            end_idx = int(round(end * fps))
            total = len(vr)
            # Clamp indices
            start_idx = max(0, min(total-1, start_idx))
            end_idx = max(start_idx+1, min(total, end_idx))
            # Uniformly sample frame_num indices
            frame_indices = np.linspace(start_idx, end_idx-1, self.frame_num, dtype=np.int32)
            video_segment = vr.get_batch(frame_indices)  # (frame_num, H, W, C), in torch tensor
            video_segment = video_segment.permute(0, 3, 1, 2) / 255.0  # (N, C, H, W), float 
            ### need to check if this shape of video_segment is correct
            first_image = video_segment[0]
        except Exception as e:
            # Fallback: zeros
            video_segment = torch.zeros(self.frame_num, 3, self.size[1], self.size[0])
            first_image = torch.zeros(3, self.size[1], self.size[0])
        
        # print(f"video_segment shape: {video_segment.shape}")
        # print(f"first_image: {first_image.shape}")
        # print(f"text: {text}")
        # print(f"video_name: {video_name}")
        # print(f"start: {start}")
        # print(f"end: {end}")

        return {
            'caption': text,
            'video': video_segment,
            'first_image': first_image,
            'video_name': video_name,
            'start': start,
            'end': end
        }


    