#!/usr/bin/env python3
"""
Training script for fine-tuning Phantom model on cooking instructional videos using LoRA.

Usage:
    python train_cooking_lora.py \
        --task s2v-1.3B \
        --ckpt_dir ./Wan2.1-T2V-1.3B \
        --phantom_ckpt ./Phantom-Wan-Models/Phantom-Wan-1.3B.pth \
        --data_dir ./cooking_dataset \
        --output_dir ./checkpoints/cooking_lora \
        --lora_rank 16 \
        --batch_size 1 \
        --num_epochs 10 \
        --learning_rate 1e-4
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

import phantom_wan
from phantom_wan.configs import WAN_CONFIGS
from phantom_wan.modules.model import WanModel
from phantom_wan.modules.t5 import T5EncoderModel
from phantom_wan.modules.vae import WanVAE
from phantom_wan.modules.lora import apply_lora_to_model, save_lora_weights
from phantom_wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CookingVideoDataset(Dataset):
    """
    Dataset for cooking instructional videos with step-by-step captions.
    
    Expected structure:
        data_dir/
            videos/
                video_001.mp4
                video_002.mp4
            captions.json  # {"video_001.mp4": "Step 1: ... Step 2: ..."}
    """
    
    def __init__(
        self,
        data_dir: str,
        vae: WanVAE,
        text_encoder: T5EncoderModel,
        device: torch.device,
        frame_num: int = 81,
        size: tuple = (832, 480)
    ):
        self.data_dir = Path(data_dir)
        self.vae = vae
        self.text_encoder = text_encoder
        self.device = device
        self.frame_num = frame_num
        self.size = size
        
        # Load video paths and captions
        # TODO: Implement actual loading from your dataset
        self.video_paths = []
        self.captions = []
        
        # Example structure - replace with your actual data loading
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
        
        logger.info(f"Loaded {len(self.video_paths)} cooking videos")
    
    def __len__(self):
        return len(self.video_paths)
    
    def __getitem__(self, idx):
        """
        Returns:
            video_latents: Encoded video [C, F, H, W]
            text_embeddings: T5 text embeddings [L, C]
            video_path: Path to original video (for debugging)
        """
        # TODO: Implement video loading and preprocessing
        # This is a placeholder - you need to:
        # 1. Load video from self.video_paths[idx]
        # 2. Preprocess (resize, normalize, extract frames)
        # 3. Encode with VAE
        
        # Placeholder video latents (replace with actual encoding)
        video_latents = torch.randn(
            16,  # VAE latent channels
            self.frame_num // 4,  # Temporal dimension
            self.size[1] // 8,  # Height
            self.size[0] // 8   # Width
        )
        
        # Encode text
        caption = self.captions[idx]
        text_embeddings = self.text_encoder([caption], self.device)
        
        return {
            'video_latents': video_latents,
            'text_embeddings': text_embeddings,
            'caption': caption,
            'video_path': self.video_paths[idx]
        }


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
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    for batch_idx, batch in enumerate(pbar):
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
        pbar.set_postfix({'loss': loss.item()})
    
    avg_loss = total_loss / len(dataloader)
    logger.info(f"Epoch {epoch} average loss: {avg_loss:.4f}")
    return avg_loss


def main():
    parser = argparse.ArgumentParser(description="Fine-tune Phantom with LoRA for cooking videos")
    
    # Model args
    parser.add_argument("--task", type=str, default="s2v-1.3B", choices=list(WAN_CONFIGS.keys()))
    parser.add_argument("--ckpt_dir", type=str, required=True, help="Wan2.1 checkpoint directory")
    parser.add_argument("--phantom_ckpt", type=str, required=True, help="Phantom checkpoint path")
    
    # Data args
    parser.add_argument("--data_dir", type=str, required=True, help="Cooking dataset directory")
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
        import json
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
    
    # Create dataset
    logger.info("Loading dataset...")
    dataset = CookingVideoDataset(
        args.data_dir,
        vae,
        text_encoder,
        device,
        frame_num=args.frame_num,
        size=size
    )
    
    if len(dataset) == 0:
        logger.error("No videos found in dataset! Please check your data_dir.")
        sys.exit(1)
    
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers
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

