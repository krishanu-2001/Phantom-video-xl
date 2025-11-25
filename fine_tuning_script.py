from __future__ import absolute_import
from __future__ import division
from __future__ import unicode_literals
from __future__ import print_function

import torch as th
from torch.utils.data import Dataset
import pickle
import torch.nn.functional as F
import numpy as np
import re
import pandas as pd
from collections import defaultdict
from torch.utils.data.dataloader import default_collate
import random

class Howto100M_DataLoader(Dataset):
    """Howto100M dataset loader."""
    """
    Input:
        data_dir: str, the path to the data directory
        batch_size: int, the batch size
        num_workers: int, the number of workers
        shuffle: bool, whether to shuffle the data
        drop_last: bool, whether to drop the last batch if it's not full
        prefetch_factor: int, the number of batches to prefetch
    Output:
        data_loader: torch.utils.data.DataLoader, the data loader
        -    captions: list, the captions of the videos
        -    videos: torch.Tensor, segment of the videos
        -    image: torch.Tensor, first frame of the videos
        -    metadata: video_id, start_time, end_time
        
    For local dataset:
        Expected structure:
            data_dir/
                videos/
                    video_001.mp4
                    video_002.mp4
                captions.json  # {"video_001.mp4": start: [], end: [], text: []}
                    where s is the start time, e is the end time, and text is the caption
                    {'start': [0.0, 5.31], 'end': [5.3, 9.08], 'text': ['sarah fridays', 'sarah fridays july 7th 7 44 p m']}
    """
    def __init__(self, data_dir, frame_num=81, size=(832, 480)):
        """
        Args:
            data_dir (str): Path to data directory.
            frame_num (int): Number of frames per segment to sample.
            size (tuple): Size (width, height) to resize frames.
        """
        super().__init__()
        self.data_dir = data_dir
        self.frame_num = frame_num
        self.size = size  # (width, height)
        self.video_dir = f"{data_dir}/videos"
        self.captions_file = f"{data_dir}/caption.json"

        # Load captions
        with open(self.captions_file, 'r') as f:
            self.captions_dict = pd.read_json(f)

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
            video_segment = th.zeros(self.frame_num, 3, self.size[1], self.size[0])
            first_image = th.zeros(3, self.size[1], self.size[0])
        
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


    