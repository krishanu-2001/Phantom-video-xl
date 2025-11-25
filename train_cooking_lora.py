#!/usr/bin/env python3
"""
Training script for fine-tuning Phantom model using LoRA with Youtube_DataLoader.

Uses Youtube_DataLoader to load captions in the format:
    {"video_001.mp4": {'start': [0.0, 5.31], 'end': [5.3, 9.08], 'text': ['caption1', 'caption2']}}

Usage:
    python train_cooking_lora.py \
        --task s2v-1.3B \
        --ckpt_dir /hdd1/aj/Wan2.1-T2V-1.3B \
        --phantom_ckpt /hdd1/aj/Phantom-Wan-Models/Phantom-Wan-1.3B.pth \
        --data_dir /hdd1/aj/cooking_32/ \
        --captions_file caption.json \
        --output_dir ./checkpoints/cooking_lora \
        --lora_rank 16 \
        --batch_size 1 \
        --num_epochs 10 \
        --learning_rate 1e-4

Expected directory structure:
    data_dir/
        videos/
            video_001.mp4
            video_002.mp4
        captions.json  # {"video_001.mp4": {'start': [], 'end': [], 'text': []}}
"""

import argparse
import json
import logging
import os
import sys

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

import phantom_wan
from phantom_wan.configs import WAN_CONFIGS
from phantom_wan.modules.model import WanModel
from phantom_wan.modules.t5 import T5EncoderModel
from phantom_wan.modules.vae import WanVAE
from phantom_wan.modules.lora import apply_lora_to_model, save_lora_weights
from phantom_wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler

from youtube_dataloader import Youtube_DataLoader


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

os.environ['CUDA_VISIBLE_DEVICES'] = '3'

def flow_matching_loss(
    model: WanModel,
    video_latents: torch.Tensor,
    text_embeddings: list,
    timesteps: torch.Tensor,
    scheduler: FlowUniPCMultistepScheduler,
    seq_len: int,
    device: torch.device
) -> torch.Tensor:
    """
    Compute flow matching loss for training.
    
    Flow matching uses velocity prediction instead of noise prediction.
    """
    batch_size = video_latents.shape[0]
    
    # Sample random timesteps
    t = timesteps
    
    # Sample noise
    noise = torch.randn_like(video_latents)
    
    # Interpolate between clean video and noise (flow matching)
    # t is normalized [0, 1]
    t_expanded = t.view(-1, 1, 1, 1)
    noisy_latents = (1 - t_expanded) * video_latents + t_expanded * noise
    
    # Convert t to model timestep format (0-1000)
    model_timesteps = (t * scheduler.config.num_train_timesteps).long()
    model_timesteps = torch.clamp(model_timesteps, 0, scheduler.config.num_train_timesteps - 1)
    
    # Predict velocity/flow
    pred = model(
        [noisy_latents],
        t=model_timesteps,
        context=text_embeddings,
        seq_len=seq_len
    )[0]
    
    # Target velocity is the difference between noise and clean video
    target_velocity = noise - video_latents
    
    # MSE loss
    loss = nn.functional.mse_loss(pred, target_velocity)
    
    return loss


def train_epoch(
    model: WanModel,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: FlowUniPCMultistepScheduler,
    device: torch.device,
    seq_len: int,
    epoch: int
):
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    skipped_batches = 0
    processed_batches = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    for batch_idx, batch in enumerate(pbar):
        # Skip empty batches (all videos in batch were corrupted)
        if batch is None:
            skipped_batches += 1
            continue
        
        # Move to device
        video_latents = batch['video_latents'].to(device)
        text_embeddings = batch['text_embeddings']
        
        # Sample random timesteps [0, 1]
        timesteps = torch.rand(video_latents.shape[0], device=device)
        
        # Compute loss
        loss = flow_matching_loss(
            model, video_latents, text_embeddings, timesteps,
            scheduler, seq_len, device
        )
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        processed_batches += 1
        pbar.set_postfix({'loss': loss.item()})
    
    if processed_batches == 0:
        logger.warning(f"Epoch {epoch}: No batches processed (all videos may be corrupted)")
        return 0.0
    
    avg_loss = total_loss / processed_batches
    if skipped_batches > 0:
        logger.warning(f"Epoch {epoch}: Skipped {skipped_batches} batches due to corrupted videos")
    logger.info(f"Epoch {epoch} average loss: {avg_loss:.4f}")
    return avg_loss


def main():
    parser = argparse.ArgumentParser(description="Fine-tune Phantom with LoRA for cooking videos")
    
    # Model args
    parser.add_argument("--task", type=str, default="s2v-1.3B", choices=list(WAN_CONFIGS.keys()))
    parser.add_argument("--ckpt_dir", type=str, required=True, help="Wan2.1 checkpoint directory")
    parser.add_argument("--phantom_ckpt", type=str, required=True, help="Phantom checkpoint path")
    
    # Data args
    parser.add_argument("--data_dir", type=str, required=True, help="Dataset directory containing captions.json and video features")
    parser.add_argument("--captions_file", type=str, default="captions.json", help="Path to captions.json file (relative to data_dir or absolute)")
    parser.add_argument("--features_path", type=str, required=False, help="Path to directory containing 2D video features (numpy files)")
    parser.add_argument("--features_path_3D", type=str, default=None, help="Optional path to directory containing 3D video features")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size")
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader workers")
    
    # Training args
    parser.add_argument("--num_epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--lora_rank", type=int, default=16, help="LoRA rank")
    parser.add_argument("--lora_alpha", type=float, default=32.0, help="LoRA alpha")
    
    # Output args
    parser.add_argument("--output_dir", type=str, default="./checkpoints/cooking_lora")
    parser.add_argument("--save_every", type=int, default=5, help="Save checkpoint every N epochs")
    
    # Other args
    parser.add_argument("--frame_num", type=int, default=81, help="Number of frames")
    parser.add_argument("--size", type=str, default="832*480", help="Video size")
    
    # Youtube_DataLoader specific args
    parser.add_argument("--feature_framerate", type=float, default=1.0, help="Framerate for 2D features")
    parser.add_argument("--feature_framerate_3D", type=float, default=24.0/16.0, help="Framerate for 3D features")
    parser.add_argument("--we_dim", type=int, default=300, help="Word embedding dimension")
    parser.add_argument("--max_words", type=int, default=30, help="Maximum number of words per caption")
    parser.add_argument("--n_pair", type=int, default=1, help="Number of caption-video pairs per sample")
    
    args = parser.parse_args()
    
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # Load config
    cfg = WAN_CONFIGS[args.task]
    size = tuple(map(int, args.size.split('*')))
    
    # Load models
    logger.info("Loading models...")
    vae = WanVAE(
        vae_pth=os.path.join(args.ckpt_dir, cfg.vae_checkpoint),
        device=device
    )
    
    text_encoder = T5EncoderModel(
        text_len=cfg.text_len,
        dtype=cfg.t5_dtype,
        device=torch.device('cpu'),
        checkpoint_path=os.path.join(args.ckpt_dir, cfg.t5_checkpoint),
        tokenizer_path=os.path.join(args.ckpt_dir, cfg.t5_tokenizer),
        shard_fn=None
    )
    
    # Load Phantom model
    model = WanModel(
        dim=cfg.dim,
        ffn_dim=cfg.ffn_dim,
        freq_dim=cfg.freq_dim,
        num_heads=cfg.num_heads,
        num_layers=cfg.num_layers,
        window_size=cfg.window_size,
        qk_norm=cfg.qk_norm,
        cross_attn_norm=cfg.cross_attn_norm,
        eps=cfg.eps
    )
    
    if args.phantom_ckpt.endswith('.pth'):
        state = torch.load(args.phantom_ckpt, map_location=device)
        model.load_state_dict(state, strict=False)
    else:
        # Handle safetensors format (14B model)
        from safetensors.torch import load_file
        # Implementation for safetensors loading...
        pass
    
    model.eval().requires_grad_(False)
    
    # Apply LoRA
    logger.info(f"Applying LoRA (rank={args.lora_rank}, alpha={args.lora_alpha})...")
    model = apply_lora_to_model(
        model,
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        target_attention_types=['self', 'cross']  # Fine-tune both for cooking videos
    )
    model.to(device)
    
    # Load captions.json
    logger.info("Loading captions...")
    if os.path.isabs(args.captions_file):
        captions_path = args.captions_file
    else:
        captions_path = os.path.join(args.data_dir, args.captions_file)
    
    if not os.path.exists(captions_path):
        logger.error(f"Captions file not found: {captions_path}")
        sys.exit(1)
    
    with open(captions_path, 'r') as f:
        captions_dict = json.load(f)
    
    logger.info(f"Loaded captions for {len(captions_dict)} videos")
    
    # Create Youtube_DataLoader
    logger.info("Creating Youtube_DataLoader...")
    youtube_dataset = Youtube_DataLoader(
        caption=captions_dict,
        features_path=args.features_path or "./dummy_features",
        we=None,  # Not needed - we use T5 for text encoding
        features_path_3D=args.features_path_3D,
        feature_framerate=args.feature_framerate,
        feature_framerate_3D=args.feature_framerate_3D,
        we_dim=args.we_dim,
        max_words=args.max_words,
        n_pair=args.n_pair
    )
    
    if len(youtube_dataset) == 0:
        logger.error("No samples found in dataset! Please check your captions and features paths.")
        sys.exit(1)
    
    logger.info(f"Created dataset with {len(youtube_dataset)} samples")
    
    # Import video loading utilities from phantom_video_dataset
    from phantom_video_dataset import DECORD_AVAILABLE, TORCHVISION_AVAILABLE, PYAV_AVAILABLE
    from torchvision import transforms
    from torchvision.transforms import InterpolationMode
    
    # Create adapter dataset that uses Youtube_DataLoader for captions but loads videos for VAE encoding
    class YoutubeDatasetAdapter(torch.utils.data.Dataset):
        """Adapter that uses Youtube_DataLoader captions but loads videos and encodes with VAE."""
        def __init__(self, youtube_dataset, text_encoder, device, vae, data_dir, frame_num, size):
            self.youtube_dataset = youtube_dataset
            self.text_encoder = text_encoder
            self.device = device
            self.vae = vae
            self.data_dir = data_dir
            self.frame_num = frame_num
            self.size = size
        
        def __len__(self):
            return len(self.youtube_dataset)
        
        def _load_video(self, video_path: str) -> torch.Tensor:
            """Load and preprocess video from file (copied from PhantomVideoDataset)."""
            if DECORD_AVAILABLE:
                try:
                    import decord
                    if 'DECORD_REWIND_RETRY_MAX' not in os.environ:
                        os.environ['DECORD_REWIND_RETRY_MAX'] = '32'
                    
                    vr = decord.VideoReader(video_path)
                    total_frames = len(vr)
                    
                    if total_frames == 0:
                        raise RuntimeError(f"Video has no frames: {video_path}")
                    
                    if total_frames >= self.frame_num:
                        indices = torch.linspace(0, total_frames - 1, self.frame_num).round().long().tolist()
                    else:
                        indices = list(range(total_frames)) + [total_frames - 1] * (self.frame_num - total_frames)
                        indices = indices[:self.frame_num]
                    
                    video = vr.get_batch(indices).asnumpy()
                    video = torch.tensor(video)  # Shape: [T, H, W, C]
                    video = video.permute(3, 0, 1, 2)  # Convert to [C, T, H, W]
                except Exception as e:
                    raise RuntimeError(f"Failed to load video: {video_path}, Error: {e}")
            elif TORCHVISION_AVAILABLE and PYAV_AVAILABLE:
                from torchvision import io as torchvision_io
                video, audio, info = torchvision_io.read_video(video_path, output_format="TCHW")
                total_frames = video.size(0)
                
                if total_frames >= self.frame_num:
                    indices = torch.linspace(0, total_frames - 1, self.frame_num).round().long()
                    video = video[indices]
                else:
                    padding = torch.zeros(
                        self.frame_num - total_frames,
                        video.size(1), video.size(2), video.size(3),
                        dtype=video.dtype
                    )
                    padding[:] = video[-1:].expand_as(padding)
                    video = torch.cat([video, padding], dim=0)
                
                video = video.permute(1, 0, 2, 3)  # Convert to [C, T, H, W]
            else:
                raise RuntimeError("No video reading backend available. Install decord or PyAV.")
            
            # Resize video
            C, T, H, W = video.shape
            target_h, target_w = self.size[1], self.size[0]
            video_reshaped = video.view(C * T, H, W)
            video_resized = transforms.functional.resize(
                video_reshaped,
                [target_h, target_w],
                interpolation=InterpolationMode.BICUBIC,
                antialias=True
            )
            video_resized = video_resized.view(C, T, target_h, target_w)
            
            # Normalize to [-1, 1]
            video_resized = video_resized.float()
            if video_resized.max() > 1.0:
                video_resized = video_resized / 255.0
            video_resized = (video_resized - 0.5) / 0.5
            
            return video_resized
        
        def __getitem__(self, idx):
            # Get sample from Youtube_DataLoader
            youtube_sample = self.youtube_dataset[idx]
            sample = self.youtube_dataset.samples[idx]
            
            # Get caption text
            caption = sample['text']
            
            # Construct video path
            video_name = sample['video_name']
            video_path = os.path.join(self.data_dir, 'videos', video_name)
            
            # Load and encode video with VAE
            try:
                video = self._load_video(video_path)  # Shape: [C, T, H, W]
                with torch.no_grad():
                    video_latents = self.vae.encode([video.to(self.device)])[0]
            except Exception as e:
                logger.warning(f"Failed to load video at index {idx}: {video_path}, Error: {e}")
                return None
            
            # Encode caption with T5
            with torch.no_grad():
                text_embeddings = self.text_encoder([caption], self.device)
            
            return {
                'video_latents': video_latents.cpu(),
                'text_embeddings': text_embeddings,
                'caption': caption,
                'video_path': video_path,
                'video_id': youtube_sample['video_id']
            }
    
    # Create adapter dataset
    dataset = YoutubeDatasetAdapter(
        youtube_dataset,
        text_encoder,
        device,
        vae,
        args.data_dir,
        args.frame_num,
        size
    )
    
    # Custom collate function
    def collate_fn(batch):
        """Collate function that filters out None values (corrupted videos)."""
        batch = [b for b in batch if b is not None]
        if len(batch) == 0:
            return None
        
        # Stack video_latents
        video_latents = torch.stack([item['video_latents'] for item in batch])
        text_embeddings = [item['text_embeddings'] for item in batch]
        captions = [item['caption'] for item in batch]
        video_paths = [item['video_path'] for item in batch]
        
        return {
            'video_latents': video_latents,
            'text_embeddings': text_embeddings,
            'caption': captions,
            'video_path': video_paths
        }
    
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn
    )
    
    # Setup training
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.learning_rate,
        weight_decay=0.01
    )
    
    scheduler = FlowUniPCMultistepScheduler(
        num_train_timesteps=cfg.num_train_timesteps,
        shift=1,
        use_dynamic_shifting=False
    )
    
    # Calculate seq_len (same as in generate.py)
    vae_stride = cfg.vae_stride
    patch_size = cfg.patch_size
    F = args.frame_num
    target_shape = (
        vae.model.z_dim,
        (F - 1) // vae_stride[0] + 1,
        size[1] // vae_stride[1],
        size[0] // vae_stride[2]
    )
    seq_len = int(
        (target_shape[2] * target_shape[3]) /
        (patch_size[1] * patch_size[2]) *
        target_shape[1]
    )
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Training loop
    logger.info("Starting training...")
    for epoch in range(1, args.num_epochs + 1):
        avg_loss = train_epoch(
            model, dataloader, optimizer, scheduler, device, seq_len, epoch
        )
        
        # Save checkpoint
        if epoch % args.save_every == 0 or epoch == args.num_epochs:
            checkpoint_path = os.path.join(
                args.output_dir,
                f"cooking_lora_epoch_{epoch}.pth"
            )
            save_lora_weights(model, checkpoint_path)
            logger.info(f"Saved checkpoint to {checkpoint_path}")
    
    logger.info("Training complete!")


if __name__ == "__main__":
    main()

