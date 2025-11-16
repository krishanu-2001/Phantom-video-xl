from __future__ import absolute_import
from __future__ import division
from __future__ import unicode_literals
from __future__ import print_function

import torch as th
from torch.utils.data import Dataset
import torch.nn.functional as F
import os
import numpy as np
import re
import random


class Youtube_DataLoader(Dataset):
    """Youtube dataset loader.
    For local dataset:
        Expected structure:
            data_dir/
                videos/
                    video_001.mp4
                    video_002.mp4
                captions.json  # {"video_001.mp4": {'start': [], 'end': [], 'text': []}}
                    where start is the start time, end is the end time, and text is the caption
                    Example: {"video_001.mp4": {'start': [0.0, 5.31], 'end': [5.3, 9.08], 'text': ['sarah fridays', 'sarah fridays july 7th 7 44 p m']}}
    """

    def __init__(
            self,
            caption,
            features_path,
            we=None,
            min_time=10.0,
            features_path_3D=None,
            feature_framerate=1.0,
            feature_framerate_3D=24.0 / 16.0,
            we_dim=300,
            max_words=30,
            min_words=0,
            n_pair=1,
    ):
        """
        Args:
            caption: Dictionary mapping video names to caption data
                    Format: {"video_001.mp4": {'start': [0.0, 5.31], 'end': [5.3, 9.08], 'text': ['caption1', 'caption2']}}
            features_path: Path to directory containing 2D video features (numpy files)
            we: Word embedding model (e.g., Word2Vec, GloVe). Optional - if None, text processing is skipped.
            min_time: Minimum duration for video segments (default: 10.0)
            features_path_3D: Optional path to directory containing 3D video features
            feature_framerate: Framerate for 2D features (default: 1.0)
            feature_framerate_3D: Framerate for 3D features (default: 24.0/16.0)
            we_dim: Word embedding dimension (default: 300)
            max_words: Maximum number of words per caption (default: 30)
            min_words: Minimum number of words per caption (default: 0)
            n_pair: Number of caption-video pairs per sample (default: 1)
        """
        self.caption = caption
        self.features_path_2D = features_path
        self.features_path_3D = features_path_3D
        self.min_time = min_time
        self.feature_framerate = feature_framerate
        self.feature_framerate_3D = feature_framerate_3D
        self.we_dim = we_dim
        self.max_words = max_words
        self.min_words = min_words
        self.we = we
        self.n_pair = n_pair
        self.fps = {'2d': feature_framerate, '3d': feature_framerate_3D}
        self.feature_path = {'2d': features_path}
        if features_path_3D and features_path_3D != '':
            self.feature_path['3d'] = features_path_3D
        
        # Build list of samples: each caption segment becomes one sample
        # Format: (video_name, caption_index, start_time, end_time, text)
        self.samples = []
        for video_name, caption_data in self.caption.items():
            if not isinstance(caption_data, dict):
                continue
            starts = caption_data.get('start', [])
            ends = caption_data.get('end', [])
            texts = caption_data.get('text', [])
            
            # Ensure all arrays have the same length
            n_captions = len(starts)
            if len(ends) != n_captions or len(texts) != n_captions:
                continue
            
            # Create one sample per caption segment
            for i in range(n_captions):
                self.samples.append({
                    'video_name': video_name,
                    'caption_idx': i,
                    'start': starts[i],
                    'end': ends[i],
                    'text': texts[i]
                })

    def __len__(self):
        return len(self.samples)

    def _zero_pad_tensor(self, tensor, size):
        if len(tensor) >= size:
            return tensor[:size]
        else:
            zero = np.zeros((size - len(tensor), self.we_dim), dtype=np.float32)
            return np.concatenate((tensor, zero), axis=0)

    def _tokenize_text(self, sentence):
        w = re.findall(r"[\w']+", str(sentence))
        return w

    def _words_to_we(self, words):
        # Return zero tensor since we don't use word embeddings (T5 handles text encoding)
        # This is only used internally by Youtube_DataLoader, but we get raw text from sample['text']
        return th.zeros(self.max_words, self.we_dim)

    def _get_text(self, text, start_time, end_time, caption_data, n_pair_max):
        """
        Process text caption for a single segment.
        If n_pair > 1, we can optionally expand to include adjacent segments.
        """
        k = n_pair_max
        starts = np.zeros(k)
        ends = np.zeros(k)
        text_tensor = th.zeros(k, self.max_words, self.we_dim)
        
        # For n_pair=1, use the provided segment directly
        if k == 1:
            words = self._tokenize_text(text)
            text_tensor[0] = self._words_to_we(words)
            starts[0] = start_time
            ends[0] = end_time
        else:
            # For n_pair > 1, use the current segment and optionally expand
            # Use the provided segment as the first pair
            words = self._tokenize_text(text)
            text_tensor[0] = self._words_to_we(words)
            starts[0] = start_time
            ends[0] = end_time
            
            # For additional pairs, randomly sample from the same video's captions
            n_caption = len(caption_data['start'])
            if n_caption > 1:
                # Sample additional caption segments
                available_indices = [i for i in range(n_caption) if i != caption_data.get('current_idx', -1)]
                if len(available_indices) > 0:
                    r_ind = np.random.choice(available_indices, min(k-1, len(available_indices)), replace=True)
                    for i in range(1, min(k, len(r_ind) + 1)):
                        ind = r_ind[i-1]
                        words = self._tokenize_text(caption_data['text'][ind])
                        text_tensor[i] = self._words_to_we(words)
                        starts[i] = caption_data['start'][ind]
                        ends[i] = caption_data['end'][ind]
                else:
                    # If no other segments, repeat the current one
                    for i in range(1, k):
                        text_tensor[i] = text_tensor[0]
                        starts[i] = start_time
                        ends[i] = end_time
            else:
                # If only one caption, repeat it
                for i in range(1, k):
                    text_tensor[i] = text_tensor[0]
                    starts[i] = start_time
                    ends[i] = end_time

        return text_tensor, starts, ends


    def _get_video(self, vid_path, s, e):
        feature_path = {}
        video = {}
        output = {}
        for k in self.feature_path:
            feature_path[k] = os.path.join(self.feature_path[k], vid_path)
            video[k] = th.from_numpy(np.load(feature_path[k])).float()
            output[k] = th.zeros(len(s), video[k].shape[-1])

            for i in range(len(s)):
                start = int(s[i] * self.fps[k])
                end = int(e[i] * self.fps[k]) + 1
                slice = video[k][start:end]
                if len(slice) < 1:
                    print("video_id: {}, start: {}, end: {}".format(
                        feature_path[k], start, end))
                else:
                    output[k][i] = F.normalize(th.max(slice, dim=0)[0], dim=0)

        return th.cat([output[k] for k in output], dim=1)


    def __getitem__(self, idx):
        sample = self.samples[idx]
        video_name = sample['video_name']
        start_time = sample['start']
        end_time = sample['end']
        text_caption = sample['text']
        
        # Get full caption data for this video (needed for n_pair > 1)
        caption_data = self.caption[video_name]
        
        # Process text: convert caption to word embeddings
        text, starts, ends = self._get_text(
            text_caption, start_time, end_time, caption_data, self.n_pair
        )
        
        # Construct video feature path from video name
        # Remove extension if present and use as feature file name
        video_base = os.path.splitext(video_name)[0]
        vid_path = video_base  # Feature files typically don't have .mp4 extension
        
        # Load video features
        video = self._get_video(vid_path, starts, ends)
        
        # Use video_base as video_id (without extension)
        return {'video': video, 'text': text, 'video_id': video_base}