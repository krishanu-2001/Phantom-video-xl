#!/usr/bin/env python3
"""
Dataset module for Phantom video training.

Supports:
1. HuggingFace dataset (Phantom-data-Koala36M): The official Phantom training dataset
2. Local dataset: Custom videos with captions
"""

import logging
import os
from pathlib import Path

import torch
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

# Try to import video reading backends
try:
    from torchvision import io as torchvision_io
    TORCHVISION_AVAILABLE = True
    # Check if PyAV is available (required for torchvision video reading)
    try:
        import av
        PYAV_AVAILABLE = True
    except ImportError:
        PYAV_AVAILABLE = False
except ImportError:
    TORCHVISION_AVAILABLE = False
    PYAV_AVAILABLE = False

try:
    import decord
    DECORD_AVAILABLE = True
except ImportError:
    DECORD_AVAILABLE = False

# Try to import HuggingFace datasets
try:
    from datasets import load_dataset
    DATASETS_AVAILABLE = True
except ImportError:
    DATASETS_AVAILABLE = False

logger = logging.getLogger(__name__)


class PhantomVideoDataset(Dataset):
    """
    Dataset for training on Phantom-data-Koala36M or local videos.
    
    Supports two modes:
    1. HuggingFace dataset: Loads from ZhuoweiChen/Phantom-data-Koala36M
    2. Local dataset: Loads from local directory with videos and captions
    
    For HuggingFace dataset:
        - Uses the training parquet file: koala36M_multi_ref_merged_filtered.parquet
        - Extracts vid and video_caption fields
        - Assumes videos are downloaded to data_dir/videos/{vid}.mp4
    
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
    
    def __init__(
        self,
        data_dir: str,
        vae,
        text_encoder,
        device: torch.device,
        frame_num: int = 81,
        size: tuple = (832, 480),
        use_huggingface: bool = False,
        huggingface_dataset: str = "ZhuoweiChen/Phantom-data-Koala36M",
        split: str = "train",
        max_samples: int = None
    ):
        self.data_dir = Path(data_dir)
        self.vae = vae
        self.text_encoder = text_encoder
        self.device = device
        self.frame_num = frame_num
        self.size = size
        self.use_huggingface = use_huggingface
        
        # Load video paths and captions
        self.video_paths = []
        self.captions = []
        self.vids = []  # Store vid identifiers for HuggingFace dataset
        
        # Check video backend availability
        if not DECORD_AVAILABLE and not (TORCHVISION_AVAILABLE and PYAV_AVAILABLE):
            logger.warning(
                "No video reading backend available!\n"
                "Please install one of:\n"
                "  - decord (recommended, faster): pip install decord\n"
                "  - PyAV (for torchvision): pip install av\n"
                "The script will fail when trying to load videos."
            )
        
        if use_huggingface and DATASETS_AVAILABLE:
            self._load_huggingface_dataset(huggingface_dataset, split, max_samples)
        else:
            if use_huggingface:
                logger.warning("HuggingFace datasets library not available. Falling back to local dataset.")
            self._load_local_dataset()
        
        logger.info(f"Loaded {len(self.video_paths)} videos")
    
    def _load_huggingface_dataset(self, dataset_name: str, split: str, max_samples: int = None):
        """Load dataset from HuggingFace."""
        logger.info(f"Loading dataset from HuggingFace: {dataset_name}")
        
        try:
            # Try to load the dataset
            # The dataset may have parquet files, try loading with data_files parameter
            try:
                # First, try loading the filtered parquet file directly
                dataset = load_dataset(
                    dataset_name,
                    data_files="koala36M_multi_ref_merged_filtered.parquet",
                    split=split
                )
            except:
                # If that fails, try loading without specifying data_files
                try:
                    dataset = load_dataset(dataset_name, split=split)
                except:
                    # If split doesn't exist, try loading without split
                    dataset_dict = load_dataset(dataset_name)
                    if split in dataset_dict:
                        dataset = dataset_dict[split]
                    else:
                        # Use the first available split
                        available_splits = list(dataset_dict.keys())
                        split = available_splits[0] if available_splits else None
                        if split:
                            dataset = dataset_dict[split]
                            logger.info(f"Using split: {split}")
                        else:
                            raise ValueError("No splits found in dataset")
            
            videos_dir = self.data_dir / "videos"
            videos_dir.mkdir(parents=True, exist_ok=True)
            
            logger.info(f"Dataset loaded. Processing samples...")
            
            # Extract vid and video_caption from each sample
            processed = 0
            skipped = 0
            for idx, sample in enumerate(dataset):
                if max_samples and processed >= max_samples:
                    break
                
                # Handle different possible field names
                vid = sample.get('vid', sample.get('video_id', sample.get('id', None)))
                video_caption = sample.get('video_caption', sample.get('caption', sample.get('text', '')))
                
                if vid is None or not video_caption:
                    skipped += 1
                    continue
                
                # Try to find video file
                # The vid might be a unique identifier, try common extensions
                video_path = None
                for ext in ['.mp4', '.avi', '.mov', '.mkv', '.webm']:
                    potential_path = videos_dir / f"{vid}{ext}"
                    if potential_path.exists():
                        video_path = str(potential_path)
                        break
                
                # If video not found, try using vid as filename directly
                if video_path is None:
                    potential_path = videos_dir / str(vid)
                    if potential_path.exists():
                        video_path = str(potential_path)
                
                if video_path and os.path.exists(video_path):
                    self.video_paths.append(video_path)
                    self.captions.append(video_caption)
                    self.vids.append(vid)
                    processed += 1
                else:
                    skipped += 1
                    if skipped <= 10:  # Only log first 10 missing videos
                        logger.debug(f"Video not found for vid: {vid}, skipping...")
            
            logger.info(f"Successfully loaded {len(self.video_paths)} videos from HuggingFace dataset")
            if skipped > 0:
                logger.warning(f"Skipped {skipped} samples (missing videos or invalid data)")
            
        except Exception as e:
            logger.error(f"Error loading HuggingFace dataset: {e}")
            import traceback
            logger.debug(traceback.format_exc())
            logger.info("Falling back to local dataset...")
            self._load_local_dataset()
    
    def _load_local_dataset(self):
        """Load dataset from local directory."""
        # Load from captions.json file
        captions_file = self.data_dir / "captions.json"
        if captions_file.exists():
            import json
            with open(captions_file) as f:
                captions_dict = json.load(f)
            
            videos_dir = self.data_dir / "videos"
            for video_name, caption in captions_dict.items():
                video_path = videos_dir / video_name
                if video_path.exists():
                    self.video_paths.append(str(video_path))
                    self.captions.append(caption)
        else:
            # Alternative: load all videos from videos directory
            videos_dir = self.data_dir / "videos"
            if videos_dir.exists():
                for video_path in sorted(videos_dir.glob("*.mp4")):
                    self.video_paths.append(str(video_path))
                    # Use filename as caption if no captions.json
                    self.captions.append(video_path.stem)
    
    def __len__(self):
        return len(self.video_paths)
    
    def _load_video(self, video_path: str) -> torch.Tensor:
        """
        Load and preprocess video from file.
        
        Returns:
            torch.Tensor: Video tensor with shape [C, T, H, W] normalized to [-1, 1]
        
        Raises:
            RuntimeError: If video cannot be loaded (corrupted or unsupported format)
        """
        # Choose video reader backend - prefer decord as it doesn't require PyAV
        if DECORD_AVAILABLE:
            # Use decord for faster video loading
            try:
                # Set retry limit for corrupted frames (can be overridden by env var)
                import os
                if 'DECORD_REWIND_RETRY_MAX' not in os.environ:
                    os.environ['DECORD_REWIND_RETRY_MAX'] = '32'  # Increase default retry limit
                
                vr = decord.VideoReader(video_path)
                total_frames = len(vr)
                
                if total_frames == 0:
                    raise RuntimeError(f"Video has no frames: {video_path}")
                
                # Sample frames uniformly to match frame_num
                if total_frames >= self.frame_num:
                    indices = torch.linspace(0, total_frames - 1, self.frame_num).round().long().tolist()
                else:
                    # If video has fewer frames, repeat last frame
                    indices = list(range(total_frames)) + [total_frames - 1] * (self.frame_num - total_frames)
                    indices = indices[:self.frame_num]
                
                video = vr.get_batch(indices).asnumpy()
                video = torch.tensor(video)  # Shape: [T, H, W, C]
                video = video.permute(3, 0, 1, 2)  # Convert to [C, T, H, W]
            except Exception as e:
                error_msg = str(e)
                if "corrupted" in error_msg.lower() or "DECORDError" in str(type(e)):
                    raise RuntimeError(
                        f"Corrupted or unreadable video: {video_path}\n"
                        f"Error: {error_msg}\n"
                        f"Tip: You can increase retry limit with: export DECORD_REWIND_RETRY_MAX=64"
                    ) from e
                raise
        elif TORCHVISION_AVAILABLE and PYAV_AVAILABLE:
            # Use torchvision as fallback (requires PyAV)
            video, audio, info = torchvision_io.read_video(
                video_path,
                output_format="TCHW"
            )
            total_frames = video.size(0)
            
            # Sample frames uniformly to match frame_num
            if total_frames >= self.frame_num:
                indices = torch.linspace(0, total_frames - 1, self.frame_num).round().long()
                video = video[indices]
            else:
                # If video has fewer frames, repeat last frame
                padding = torch.zeros(
                    self.frame_num - total_frames,
                    video.size(1),
                    video.size(2),
                    video.size(3),
                    dtype=video.dtype
                )
                padding[:] = video[-1:].expand_as(padding)
                video = torch.cat([video, padding], dim=0)
            
            # Convert from [T, C, H, W] to [C, T, H, W]
            video = video.permute(1, 0, 2, 3)
        else:
            # Provide clear error message
            if TORCHVISION_AVAILABLE and not PYAV_AVAILABLE:
                raise RuntimeError(
                    "PyAV is required for torchvision video reading but is not installed.\n"
                    "Please install one of:\n"
                    "  - decord (recommended, faster): pip install decord\n"
                    "  - PyAV (for torchvision): pip install av"
                )
            else:
                raise RuntimeError(
                    "No video reading backend available. Please install one of:\n"
                    "  - decord (recommended, faster): pip install decord\n"
                    "  - PyAV (for torchvision): pip install av"
                )
        
        # Resize video to target size
        # video shape: [C, T, H, W]
        C, T, H, W = video.shape
        target_h, target_w = self.size[1], self.size[0]
        
        # Resize all frames at once for efficiency
        # Reshape to [C*T, H, W] for batch processing
        video_reshaped = video.view(C * T, H, W)
        video_resized = transforms.functional.resize(
            video_reshaped,
            [target_h, target_w],
            interpolation=InterpolationMode.BICUBIC,
            antialias=True
        )
        # Reshape back to [C, T, H, W]
        video_resized = video_resized.view(C, T, target_h, target_w)
        
        # Normalize to [-1, 1] range
        # Convert from [0, 255] to [-1, 1]
        video_resized = video_resized.float()
        if video_resized.max() > 1.0:
            video_resized = video_resized / 255.0
        video_resized = (video_resized - 0.5) / 0.5  # Normalize to [-1, 1]
        
        return video_resized
    
    def __getitem__(self, idx):
        """
        Returns:
            dict with video_latents, text_embeddings, caption, video_path
            OR None if video is corrupted/unreadable
        
        Note: Returns None for corrupted videos so they can be filtered in collate_fn.
        """
        # Load and preprocess video
        video_path = self.video_paths[idx]
        
        try:
            video = self._load_video(video_path)  # Shape: [C, T, H, W], normalized to [-1, 1]
        except (RuntimeError, Exception) as e:
            # Log the error and return None so the collate function can filter it out
            logger.warning(f"Failed to load video at index {idx}: {video_path}")
            logger.debug(f"Error: {e}")
            return None
        
        # Encode video with VAE
        # VAE expects list of videos, each with shape [C, T, H, W]
        with torch.no_grad():
            video_latents = self.vae.encode([video.to(self.device)])[0]
            # video_latents shape: [C, F, H, W] where F is the temporal dimension after VAE encoding
        
        # Encode text
        caption = self.captions[idx]
        text_embeddings = self.text_encoder([caption], self.device)
        
        return {
            'video_latents': video_latents.cpu(),  # Move to CPU for DataLoader
            'text_embeddings': text_embeddings,
            'caption': caption,
            'video_path': video_path
        }

