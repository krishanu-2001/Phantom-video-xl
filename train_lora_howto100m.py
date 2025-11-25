#!/usr/bin/env python3
"""
LoRA training script for Phantom model using Howto100M_DataLoader from fine_tuning_script.py.

This script:
1. Loads data using Howto100M_DataLoader from fine_tuning_script.py
2. Encodes videos with VAE and text with T5 encoder
3. Trains LoRA adapters using flow matching loss
4. Saves LoRA checkpoints periodically

Usage (Single GPU):
    python train_lora_howto100m.py \
        --task s2v-1.3B \
        --ckpt_dir /hdd1/aj/Wan2.1-T2V-1.3B \
        --phantom_ckpt /hdd1/aj/Phantom-Wan-Models/Phantom-Wan-1.3B.pth \
        --data_dir /hdd1/aj/cooking_32 \
        --output_dir ./checkpoints/howto100m_lora_2 \
        --lora_rank 16 \
        --batch_size 2 \
        --gradient_accumulation_steps 4 \
        --num_epochs 10 \
        --learning_rate 1e-4 \
        --train_size 30 \
        --val_size 2 \
        --wandb_project "my-phantom-training" \
        --wandb_run_name "initial-training" \
        --val_steps 50 \
        --gpu 1

"""
import os
os.environ['WANDB_API_KEY'] = 'b0c4c8c7af922ff083decc367dd38addbcf9fdc0'

os.environ['CUDA_VISIBLE_DEVICES'] = "1"

import argparse
import json
import logging
import sys

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split, Subset

from tqdm import tqdm
import wandb

import phantom_wan
from phantom_wan.configs import WAN_CONFIGS
from phantom_wan.modules.model import WanModel
from phantom_wan.modules.t5 import T5EncoderModel
from phantom_wan.modules.vae import WanVAE
from phantom_wan.modules.lora import apply_lora_to_model, save_lora_weights
from phantom_wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler

# Import Howto100M_DataLoader from fine_tuning_script.py
from fine_tuning_script import Howto100M_DataLoader

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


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
    
    Note: The model expects a list of unbatched video latents (each without batch dimension).
    We split the batch and process each sample individually, then combine the results.
    """
    batch_size = video_latents.shape[0]
    
    # Sample noise
    noise = torch.randn_like(video_latents)
    
    # Convert t to model timestep format (0-1000)
    model_timesteps = (timesteps * scheduler.config.num_train_timesteps).long()
    model_timesteps = torch.clamp(model_timesteps, 0, scheduler.config.num_train_timesteps - 1)
    
    # Process each sample in the batch separately
    # The model expects a list where each element is a single video (without batch dim)
    preds = []
    targets = []
    
    for i in range(batch_size):
        # Get single video latent: [C, F, H, W]
        video_latent = video_latents[i]  # Remove batch dimension
        noise_sample = noise[i]
        t = timesteps[i].item()  # Scalar
        
        # Interpolate between clean video and noise (flow matching)
        noisy_latent = (1 - t) * video_latent + t * noise_sample
        
        # Move text embeddings to device (they come from dataset on CPU)
        text_emb = [emb.to(device) for emb in text_embeddings[i]]
        
        # Model expects list of unbatched videos
        # text_embeddings[i] is already a list of tensors (one per caption)
        pred = model(
            [noisy_latent],  # List with single unbatched video
            t=model_timesteps[i:i+1],  # Keep as tensor for model
            context=text_emb,  # List of tensors moved to device
            seq_len=seq_len
        )[0]
        
        # Target velocity is the difference between noise and clean video
        target_velocity = noise_sample - video_latent
        
        preds.append(pred)
        targets.append(target_velocity)
    
    # Stack predictions and targets for loss computation
    preds = torch.stack(preds)
    targets = torch.stack(targets)
    
    # MSE loss
    loss = nn.functional.mse_loss(preds, targets)
    
    return loss


def train_epoch(
    model: WanModel,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: FlowUniPCMultistepScheduler,
    device: torch.device,
    seq_len: int,
    epoch: int,
    gradient_accumulation_steps: int = 1,
    use_wandb: bool = True,
    is_main_process: bool = True,
    global_step: int = 0,
    val_dataloader: DataLoader = None,
    val_steps: int = None,
    best_models: list = None,
    model_for_saving = None,
    output_dir: str = None,
    save_top_k: int = 3
):
    """Train for one epoch with gradient accumulation and step-based validation."""
    model.train()
    total_loss = 0.0
    skipped_batches = 0
    processed_batches = 0
    accumulation_loss = 0.0
    update_step = 0  # Track actual optimizer update steps
    current_global_step = global_step
    
    # Initialize gradients at the start of the epoch
    optimizer.zero_grad()
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    for batch_idx, batch in enumerate(pbar):
        # if batch_idx > 10:
        #     break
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
        
        # Normalize loss by accumulation steps (so gradients are averaged)
        loss = loss / gradient_accumulation_steps
        
        # Backward pass (accumulate gradients)
        loss.backward()
        
        loss_value = loss.item() * gradient_accumulation_steps  # Scale back for logging
        accumulation_loss += loss_value
        processed_batches += 1
        
        # Update weights after accumulating gradients
        if (batch_idx + 1) % gradient_accumulation_steps == 0:
            # Gradient clipping (optional, but good practice)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            optimizer.zero_grad()
            
            update_step += 1
            current_global_step += 1
            avg_accumulation_loss = accumulation_loss / gradient_accumulation_steps
            total_loss += accumulation_loss
            accumulation_loss = 0.0

            print(current_global_step, val_steps, update_step)
            
            pbar.set_postfix({
                'loss': avg_accumulation_loss,
                'update': update_step,
                'step': current_global_step,
                'batch': batch_idx + 1
            })
            
            # Log to wandb per update step (not per batch) - only on main process
            if use_wandb and is_main_process:
                wandb.log({
                    'train/loss': avg_accumulation_loss,
                    'train/update_step': update_step,
                    'train/global_step': current_global_step,
                    'train/batch': batch_idx + 1,
                    'epoch': epoch
                })
            
            # Run validation every val_steps
            if val_steps is not None and val_dataloader is not None and current_global_step % val_steps == 0:
                if is_main_process:
                    logger.info(f"Running validation at step {current_global_step}...")
                
                avg_val_loss = validate_epoch(
                    model, val_dataloader, scheduler, device, seq_len, epoch,
                    use_wandb, is_main_process, current_global_step
                )
                
                # Save top K best models
                if is_main_process and best_models is not None and model_for_saving is not None:
                    save_top_k_models(
                        avg_val_loss, current_global_step, best_models,
                        model_for_saving, output_dir, save_top_k=save_top_k
                    )
                
                # Set model back to training mode
                model.train()
    
    # Handle remaining gradients if batch count is not divisible by accumulation steps
    if processed_batches > 0 and processed_batches % gradient_accumulation_steps != 0:
        remaining_steps = processed_batches % gradient_accumulation_steps
        # Scale gradients back up for remaining steps
        for param in model.parameters():
            if param.grad is not None:
                param.grad *= (gradient_accumulation_steps / remaining_steps)
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        optimizer.zero_grad()
        
        update_step += 1
        current_global_step += 1
        if accumulation_loss > 0:
            avg_remaining_loss = accumulation_loss / remaining_steps
            total_loss += accumulation_loss
            accumulation_loss = 0.0
            
            if use_wandb and is_main_process:
                wandb.log({
                    'train/loss': avg_remaining_loss,
                    'train/update_step': update_step,
                    'train/global_step': current_global_step,
                    'train/batch': processed_batches,
                    'epoch': epoch
                })
            
            # Check if validation needed after remaining step
            if val_steps is not None and val_dataloader is not None and current_global_step % val_steps == 0:
                if is_main_process:
                    logger.info(f"Running validation at step {current_global_step}...")
                
                avg_val_loss = validate_epoch(
                    model, val_dataloader, scheduler, device, seq_len, epoch,
                    use_wandb, is_main_process, current_global_step
                )
                
                # Save top K best models
                if is_main_process and best_models is not None and model_for_saving is not None:
                    save_top_k_models(
                        avg_val_loss, current_global_step, best_models,
                        model_for_saving, output_dir, save_top_k=save_top_k
                    )
                
                # Set model back to training mode
                model.train()
    
    if processed_batches == 0:
        logger.warning(f"Epoch {epoch}: No batches processed (all videos may be corrupted)")
        return 0.0, current_global_step
    
    avg_loss = total_loss / processed_batches
    if skipped_batches > 0:
        logger.warning(f"Epoch {epoch}: Skipped {skipped_batches} batches due to corrupted videos")
    logger.info(f"Epoch {epoch} average loss: {avg_loss:.4f} (processed {processed_batches} batches, {update_step} updates)")
    
    # Log average loss per epoch to wandb (only on main process)
    if use_wandb and is_main_process:
        wandb.log({
            'train/epoch_loss': avg_loss,
            'train/skipped_batches': skipped_batches,
            'train/processed_batches': processed_batches,
            'train/update_steps': update_step,
            'epoch': epoch
        })
    
    return avg_loss, current_global_step


def validate_epoch(
    model: WanModel,
    dataloader: DataLoader,
    scheduler: FlowUniPCMultistepScheduler,
    device: torch.device,
    seq_len: int,
    epoch: int,
    use_wandb: bool = True,
    is_main_process: bool = True,
    global_step: int = None
):
    """Validate for one epoch."""
    model.eval()
    total_loss = 0.0
    processed_batches = 0
    
    step_label = f"Step {global_step}" if global_step is not None else f"Epoch {epoch}"
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc=f"Validation {step_label}")
        for batch_idx, batch in enumerate(pbar):
            # Skip empty batches
            if batch is None:
                continue
            
            # Move to device
            video_latents = batch['video_latents'].to(device)
            text_embeddings = batch['text_embeddings']
            
            # Sample random timesteps [0, 1]
            timesteps = torch.rand(video_latents.shape[0], device=device)
            
            # Compute loss (no gradient accumulation for validation)
            loss = flow_matching_loss(
                model, video_latents, text_embeddings, timesteps,
                scheduler, seq_len, device
            )
            
            loss_value = loss.item()
            total_loss += loss_value
            processed_batches += 1
            pbar.set_postfix({'val_loss': loss_value})
    
    if processed_batches == 0:
        logger.warning(f"Validation {step_label}: No batches processed")
        return 0.0
    
    avg_loss = total_loss / processed_batches
    logger.info(f"Validation {step_label} average loss: {avg_loss:.4f}")
    
    # Log validation loss to wandb (only on main process)
    if use_wandb and is_main_process:
        log_dict = {
            'val/loss': avg_loss,
            'val/epoch_loss': avg_loss,
            'val/processed_batches': processed_batches,
            'epoch': epoch
        }
        if global_step is not None:
            log_dict['val/global_step'] = global_step
        wandb.log(log_dict)
    
    return avg_loss


def save_top_k_models(
    val_loss: float,
    step: int,
    best_models: list,
    model_for_saving,
    output_dir: str,
    save_top_k: int = 3
):
    """
    Save top K best models based on validation loss.
    
    Args:
        val_loss: Current validation loss
        step: Current global step
        best_models: List of tuples (val_loss, step, checkpoint_path) sorted by val_loss (best first)
        model_for_saving: Model to save
        output_dir: Output directory
        save_top_k: Number of best models to keep
    """
    import os
    
    # Add current model to the list
    checkpoint_path = os.path.join(output_dir, f"howto100m_lora_step_{step}_val_{val_loss:.4f}.pth")
    best_models.append((val_loss, step, checkpoint_path))
    
    # Sort by validation loss (lower is better)
    best_models.sort(key=lambda x: x[0])
    
    # Keep only top K
    if len(best_models) > save_top_k:
        # Remove the worst model (last in sorted list)
        worst_loss, worst_step, worst_path = best_models.pop()
        if os.path.exists(worst_path):
            os.remove(worst_path)
            logger.info(f"Removed worst model checkpoint: {worst_path} (val_loss={worst_loss:.4f})")
    
    # Save current model
    save_lora_weights(model_for_saving, checkpoint_path)
    logger.info(f"Saved model checkpoint: {checkpoint_path} (val_loss={val_loss:.4f}, step={step})")
    
    # Log top K models to wandb
    if len(best_models) > 0:
        top_k_info = {
            f'checkpoint/top_{i+1}_val_loss': loss for i, (loss, step, path) in enumerate(best_models[:save_top_k])
        }
        top_k_info['checkpoint/top_k_count'] = len(best_models)
        wandb.log(top_k_info)


class Howto100MDatasetAdapter(torch.utils.data.Dataset):
    """
    Adapter that wraps Howto100M_DataLoader and encodes videos/text for training.
    
    The Howto100M_DataLoader returns:
    {
        'caption': str,
        'video': tensor of shape (81, 3, 480, 832),  # (num_frames, C, H, W), float32, [0,1]
        'first_image': tensor of shape (3, 480, 832),
        'video_name': str,
        'start': float,
        'end': float
    }
    
    This adapter converts it to:
    {
        'video_latents': tensor,  # VAE encoded latents
        'text_embeddings': list,  # T5 encoded text
        'caption': str
    }
    """
    
    def __init__(self, howto100m_dataset, vae, text_encoder, device, size):
        self.howto100m_dataset = howto100m_dataset
        self.vae = vae
        self.text_encoder = text_encoder
        self.device = device
        self.size = size  # (width, height)
    
    def __len__(self):
        return len(self.howto100m_dataset)
    
    def __getitem__(self, idx):
        # Get sample from Howto100M_DataLoader
        sample = self.howto100m_dataset[idx]
        
        caption = sample['caption']
        video = sample['video']  # Shape: (num_frames, C, H, W), float32, [0,1]
        
        # Convert video from (num_frames, C, H, W) to (C, num_frames, H, W) for VAE
        # Video is currently (81, 3, 480, 832)
        num_frames, C, H, W = video.shape
        video = video.permute(1, 0, 2, 3)  # (C, num_frames, H, W)
        
        # Normalize video from [0, 1] to [-1, 1] for VAE
        video = (video - 0.5) / 0.5
        
        # Encode video with VAE
        try:
            with torch.no_grad():
                video_latents = self.vae.encode([video.to(self.device)])[0]
        except Exception as e:
            logger.warning(f"Failed to encode video at index {idx}: {e}")
            return None
        
        # Encode caption with T5
        # Move text encoder model to device before encoding (fixes device mismatch)
        try:
            with torch.no_grad():
                self.text_encoder.model.to(self.device)
                text_embeddings = self.text_encoder([caption], self.device)
                # Convert to float32 (model expects float32, T5 may return bfloat16)
                # Move to CPU to ensure all tensors are on CPU for dataloader
                text_embeddings = [emb.float().cpu() for emb in text_embeddings]
                # Move back to CPU to save memory (optional, but helps with memory)
                self.text_encoder.model.cpu()
        except Exception as e:
            logger.warning(f"Failed to encode caption at index {idx}: {e}")
            return None
        
        # Ensure video_latents are on CPU (explicitly detach and move to CPU)
        video_latents_cpu = video_latents.detach().cpu()
        
        return {
            'video_latents': video_latents_cpu,
            'text_embeddings': text_embeddings,
            'caption': caption
        }


def collate_fn(batch):
    """Collate function that filters out None values (corrupted videos)."""
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        return None
    
    # Stack video_latents
    video_latents = torch.stack([item['video_latents'] for item in batch])
    text_embeddings = [item['text_embeddings'] for item in batch]
    captions = [item['caption'] for item in batch]
    
    return {
        'video_latents': video_latents,
        'text_embeddings': text_embeddings,
        'caption': captions
    }


def main():
    parser = argparse.ArgumentParser(description="Fine-tune Phantom with LoRA using Howto100M_DataLoader")
    
    # Model args
    parser.add_argument("--task", type=str, default="s2v-1.3B", choices=list(WAN_CONFIGS.keys()))
    parser.add_argument("--ckpt_dir", type=str, required=True, help="Wan2.1 checkpoint directory")
    parser.add_argument("--phantom_ckpt", type=str, required=True, help="Phantom checkpoint path")
    
    # Data args
    parser.add_argument("--data_dir", type=str, required=True, help="Dataset directory containing videos/ and captions.json")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size")
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader workers")
    parser.add_argument("--frame_num", type=int, default=81, help="Number of frames per video segment")
    parser.add_argument("--size", type=str, default="416*240", help="Video size (width*height)")
    parser.add_argument("--val_split", type=float, default=0.0625, help="Validation split ratio (0.0 to 1.0). For 32 samples, 0.0625 = 2 validation samples")
    parser.add_argument("--train_size", type=int, default=None, help="Exact number of training samples (overrides val_split if set)")
    parser.add_argument("--val_size", type=int, default=None, help="Exact number of validation samples (overrides val_split if set)")
    
    # Training args
    parser.add_argument("--num_epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--lora_rank", type=int, default=16, help="LoRA rank")
    parser.add_argument("--lora_alpha", type=float, default=32.0, help="LoRA alpha")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8, help="Number of gradient accumulation steps (effective batch size = batch_size * gradient_accumulation_steps)")
    parser.add_argument("--val_steps", type=int, default=500, help="Run validation every N steps")
    parser.add_argument("--save_top_k", type=int, default=3, help="Save top K best models based on validation loss")
    
    # Output args
    parser.add_argument("--output_dir", type=str, default="./checkpoints/howto100m_lora")
    parser.add_argument("--save_every", type=int, default=5, help="Save checkpoint every N epochs")
    
    # Device args
    parser.add_argument("--gpu", type=int, default=0, help="GPU device ID")
    
    # Wandb args
    parser.add_argument("--wandb_project", type=str, default="phantom-lora-training", help="Wandb project name")
    parser.add_argument("--wandb_run_name", type=str, default=None, help="Wandb run name (default: auto-generated)")
    parser.add_argument("--wandb_entity", type=str, default=None, help="Wandb entity/team name")
    parser.add_argument("--no_wandb", action="store_true", help="Disable wandb logging")
    
    args = parser.parse_args()
    
    # Setup single GPU training


    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    logger.info(f"Using device: {device}")
    
    # Load config
    cfg = WAN_CONFIGS[args.task]
    size = tuple(map(int, args.size.split('*')))  # (width, height)
    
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
    logger.info("Loading Phantom model...")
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
        logger.info(f"Loaded Phantom checkpoint from {args.phantom_ckpt}")
    else:
        # Handle safetensors format (14B model)
        try:
            from safetensors.torch import load_file
            state = load_file(args.phantom_ckpt)
            model.load_state_dict(state, strict=False)
            logger.info(f"Loaded Phantom checkpoint from {args.phantom_ckpt} (safetensors)")
        except ImportError:
            logger.error("safetensors not installed. Please install it: pip install safetensors")
            sys.exit(1)
    
    model.eval().requires_grad_(False)
    
    # Apply LoRA
    logger.info(f"Applying LoRA (rank={args.lora_rank}, alpha={args.lora_alpha})...")
    model = apply_lora_to_model(
        model,
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        target_attention_types=['self', 'cross']
    )
    model.to(device)
    
    model_for_saving = model
    
    # Create Howto100M_DataLoader
    logger.info("Creating Howto100M_DataLoader...")
    howto100m_dataset = Howto100M_DataLoader(
        data_dir=args.data_dir,
        frame_num=args.frame_num,
        size=size
    )
    
    if len(howto100m_dataset) == 0:
        logger.error("No samples found in dataset! Please check your data_dir and captions.json.")
        sys.exit(1)
    
    logger.info(f"Created Howto100M_DataLoader with {len(howto100m_dataset)} samples")
    logger.info(f"Note: Dataset size is based on captions.json entries (may differ from number of video files)")
    
    # Create adapter dataset
    full_dataset = Howto100MDatasetAdapter(
        howto100m_dataset,
        vae,
        text_encoder,
        device,
        size
    )
    
    logger.info(f"Created adapter dataset with {len(full_dataset)} samples")
    
    # Split dataset into train and validation
    total_size = len(full_dataset)
    
    logger.info(f"Total dataset size: {total_size} samples")
    logger.info(f"Requested: train_size={args.train_size}, val_size={args.val_size}")
    
    if args.train_size is not None and args.val_size is not None:
        # Use exact sizes if provided
        train_size = args.train_size
        val_size = args.val_size
        
        # Ensure sum matches total_size exactly
        if train_size + val_size != total_size:
            if train_size + val_size > total_size:
                logger.warning(f"Requested train_size ({train_size}) + val_size ({val_size}) = {train_size + val_size} > total ({total_size}). Adjusting...")
                # Prioritize val_size if specified
                if val_size <= total_size:
                    train_size = total_size - val_size
                else:
                    # If val_size is too large, use all for validation and rest for training
                    val_size = total_size
                    train_size = 0
            else:
                logger.warning(f"Requested train_size ({train_size}) + val_size ({val_size}) = {train_size + val_size} < total ({total_size}). Adjusting train_size to match...")
                train_size = total_size - val_size
        
        # Final check
        if train_size + val_size != total_size:
            logger.error(f"Cannot create valid split: train_size={train_size}, val_size={val_size}, sum={train_size + val_size}, total={total_size}")
            sys.exit(1)
    else:
        # Use ratio-based split
        if args.val_size is not None:
            val_size = args.val_size
            train_size = total_size - val_size
            if train_size < 0:
                logger.error(f"val_size ({val_size}) > total_size ({total_size})")
                sys.exit(1)
        elif args.train_size is not None:
            train_size = args.train_size
            val_size = total_size - train_size
            if val_size < 0:
                logger.error(f"train_size ({train_size}) > total_size ({total_size})")
                sys.exit(1)
        else:
            # Use val_split ratio
            val_size = int(total_size * args.val_split)
            train_size = total_size - val_size
    
    if train_size <= 0 or val_size <= 0:
        logger.error(f"Invalid split: train_size={train_size}, val_size={val_size}, total={total_size}")
        sys.exit(1)
    
    # Final validation: ensure sum equals total
    if train_size + val_size != total_size:
        logger.error(f"Split sizes don't match dataset size: train_size={train_size}, val_size={val_size}, sum={train_size + val_size}, total={total_size}")
        logger.error(f"Adjusting train_size to {total_size - val_size} to match total")
        train_size = total_size - val_size
    
    logger.info(f"Splitting dataset: {train_size} training samples, {val_size} validation samples (total: {train_size + val_size})")
    
    # Split dataset (use fixed seed for reproducibility)
    generator = torch.Generator().manual_seed(42)
    train_dataset, val_dataset = random_split(
        full_dataset,
        [train_size, val_size],
        generator=generator
    )

    # Limit datasets to 10 samples each for testing (optional)
    # Use Subset to properly slice the datasets
    # if len(train_dataset) > 10:
    #     train_dataset = Subset(train_dataset.dataset, train_dataset.indices[:10])
    # if len(val_dataset) > 10:
    #     val_dataset = Subset(val_dataset.dataset, val_dataset.indices[:10])
    
    # logger.info(f"Limited datasets for testing: train={len(train_dataset)}, val={len(val_dataset)}")
    
    # Create train dataloader
    train_sampler = None
    train_shuffle = True
    
    # Disable pin_memory to avoid CUDA tensor pinning issues
    use_pin_memory = False
    
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=train_shuffle,
        sampler=train_sampler,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=use_pin_memory
    )
    
    # Create validation dataloader (no shuffling)
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=use_pin_memory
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
    logger.info(f"Sequence length: {seq_len}")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Save training config
    config_path = os.path.join(args.output_dir, "training_config.json")
    with open(config_path, 'w') as f:
        json.dump(vars(args), f, indent=2)
    logger.info(f"Saved training config to {config_path}")
    
    # Initialize wandb
    use_wandb = not args.no_wandb
    if use_wandb:
        effective_batch_size = args.batch_size * args.gradient_accumulation_steps
        wandb_config = {
            'task': args.task,
            'batch_size': args.batch_size,
            'gradient_accumulation_steps': args.gradient_accumulation_steps,
            'effective_batch_size': effective_batch_size,
            'num_epochs': args.num_epochs,
            'learning_rate': args.learning_rate,
            'lora_rank': args.lora_rank,
            'lora_alpha': args.lora_alpha,
            'frame_num': args.frame_num,
            'size': args.size,
            'num_workers': args.num_workers,
            'save_every': args.save_every,
            'gpu': args.gpu,
            'data_dir': args.data_dir,
            'output_dir': args.output_dir,
            'seq_len': seq_len,
            'dataset_size': len(howto100m_dataset),
            'train_size': train_size,
            'val_size': val_size,
            'val_split': args.val_split,
        }
        
        wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name,
            entity=args.wandb_entity,
            config=wandb_config,
            dir=args.output_dir
        )
        logger.info(f"Initialized wandb run: {wandb.run.name}")
    
    # Training loop
    effective_batch_size = args.batch_size * args.gradient_accumulation_steps
    logger.info(f"Starting training... (effective batch size: {effective_batch_size})")
    logger.info(f"Validation will run every {args.val_steps} steps")
    logger.info(f"Saving top {args.save_top_k} best models based on validation loss")
    
    # Track top K best models: list of (val_loss, step, checkpoint_path) tuples
    best_models = []  # Will be sorted by val_loss (lower is better)
    global_step = 0
    
    for epoch in range(1, args.num_epochs + 1):
        # Training (validation happens inside train_epoch every val_steps)
        avg_train_loss, global_step = train_epoch(
            model, train_dataloader, optimizer, scheduler, device, seq_len, epoch,
            args.gradient_accumulation_steps, use_wandb, is_main_process=True,
            global_step=global_step,
            val_dataloader=val_dataloader if args.val_steps > 0 else None,
            val_steps=args.val_steps if args.val_steps > 0 else None,
            best_models=best_models,
            model_for_saving=model_for_saving,
            output_dir=args.output_dir,
            save_top_k=args.save_top_k
        )
        
        # Save periodic checkpoint
        if epoch % args.save_every == 0 or epoch == args.num_epochs:
            checkpoint_path = os.path.join(
                args.output_dir,
                f"howto100m_lora_epoch_{epoch}.pth"
            )
            save_lora_weights(model_for_saving, checkpoint_path)
            logger.info(f"Saved periodic checkpoint to {checkpoint_path}")
            
            # Log checkpoint save to wandb
            if use_wandb:
                wandb.log({'checkpoint/periodic_saved': epoch})
    
    if use_wandb:
        wandb.finish()
    
    logger.info("Training complete!")


if __name__ == "__main__":
    main()

