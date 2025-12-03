import argparse
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Any, Optional

os.environ['CUDA_VISIBLE_DEVICES'] = '3'
args_device = 0

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from phantom_wan.configs import WAN_CONFIGS, SIZE_CONFIGS
from phantom_wan.subject2video import Phantom_Wan_S2V
from phantom_wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
from phantom_wan.modules.lora import apply_lora_to_model, save_lora_weights

logger = logging.getLogger(__name__)

import os
os.environ['WANDB_API_KEY'] = 'b0c4c8c7af922ff083decc367dd38addbcf9fdc0'

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


try:
    import decord
    DECORD_AVAILABLE = True
except ImportError:
    DECORD_AVAILABLE = False

try:
    from torchvision import io as torchvision_io
    TORCHVISION_AVAILABLE = True
    try:
        import av  # noqa: F401
        PYAV_AVAILABLE = True
    except ImportError:
        PYAV_AVAILABLE = False
except ImportError:
    TORCHVISION_AVAILABLE = False
    PYAV_AVAILABLE = False


@dataclass
class SampleItem:
    prompt: str
    video_path: str
    ref_images: List[str]


class Subject2VideoDataset(Dataset):
    """
    Dataset for subject-to-video finetuning.

    Each item:
        - text prompt
        - ground truth video
        - up to 4 reference images (paths)

    The dataset returns:
        {
            "prompt": str,
            "video": FloatTensor [C, T, H, W] in [-1, 1],
            "ref_images": List[str]
        }

    Video preprocessing follows `phantom_video_dataset.PhanTomVideoDataset._load_video`
    to stay consistent with inference (resize + normalize).
    """

    def __init__(
        self,
        video_dir: str,
        annotation_file: str,
        frame_num: int = 5,
        size: str = "832*480",
        vae=None,
        text_encoder=None,
        device=None,
        precompute_embeddings: bool = True,
    ):
        super().__init__()
        self.items: List[SampleItem] = []
        self.frame_num = frame_num
        self.size = SIZE_CONFIGS[size]  # (W, H)
        self.vae = vae
        self.text_encoder = text_encoder
        self.device = device
        self.precompute_embeddings = precompute_embeddings
        self.size_config = size  # Store size string for load_ref_images

        with open(annotation_file, 'r') as f:
            self.captions_dict = json.load(f)
        
        # print(len(self.captions_dict))
        for video_name in self.captions_dict.keys():
            # print(video_name)
            if os.path.exists(os.path.join(video_dir, f"{video_name}_slices")):
                new_path = os.path.join(video_dir, f"{video_name}_slices")
                for ele2 in os.listdir(new_path):
                    print(ele2)
                    if ele2.startswith("slice"):
                        # print(ele2)
                        entry = {"prompt": None, "video_path": None, "ref_images": []}
                        slice_id = int(ele2.split("_")[1])
                        entry["prompt"]= self.captions_dict[video_name]["steps"][slice_id]["text"]
                        for ele3 in os.listdir(os.path.join(new_path, ele2)):
                            if ele3.endswith("png"):
                                entry["ref_images"].append(os.path.join(new_path, ele2, ele3))
                            elif ele3.endswith("mp4"):
                                entry["video_path"] = os.path.join(new_path, ele2, ele3)
                        self._add_entry(entry)

    
    def _add_entry(self, entry: Dict[str, Any]):
        prompt = entry.get("prompt")
        video_path = entry.get("video") or entry.get("video_path")
        ref_image_paths = entry.get("ref_images") or []
        
        # Require prompt, video_path, and at least one reference image
        if prompt is None or video_path is None or len(ref_image_paths) == 0:
            return

        self.items.append(
            SampleItem(
                prompt=prompt,
                video_path=video_path,
                ref_images=ref_image_paths
            )
        )

    def __len__(self) -> int:
        return len(self.items)

    def _load_video(self, video_path: str) -> torch.Tensor:
        """
        Load and preprocess video from file.
        Returns a tensor [C, T, H, W] in [-1, 1].
        """
        if DECORD_AVAILABLE:
            try:
                # Make decord more robust
                if "DECORD_REWIND_RETRY_MAX" not in os.environ:
                    os.environ["DECORD_REWIND_RETRY_MAX"] = "32"

                vr = decord.VideoReader(video_path)
                total_frames = len(vr)
                if total_frames == 0:
                    raise RuntimeError(f"Video has no frames: {video_path}")

                if total_frames >= self.frame_num:
                    indices = (
                        torch.linspace(0, total_frames - 1, self.frame_num)
                        .round()
                        .long()
                        .tolist()
                    )
                else:
                    indices = list(range(total_frames)) + [total_frames - 1] * (
                        self.frame_num - total_frames
                    )
                    indices = indices[: self.frame_num]

                video = vr.get_batch(indices).asnumpy()  # [T, H, W, C]
                video = torch.tensor(video)
                video = video.permute(3, 0, 1, 2)  # [C, T, H, W]
            except Exception as e:
                raise RuntimeError(f"Failed to load video {video_path}: {e}") from e
        elif TORCHVISION_AVAILABLE and PYAV_AVAILABLE:
            video, _, info = torchvision_io.read_video(
                video_path,
                output_format="TCHW",
            )  # [T, C, H, W]
            total_frames = video.size(0)
            if total_frames >= self.frame_num:
                indices = (
                    torch.linspace(0, total_frames - 1, self.frame_num)
                    .round()
                    .long()
                )
                video = video[indices]
            else:
                padding = video[-1:].expand(
                    self.frame_num - total_frames,
                    -1,
                    -1,
                    -1,
                )
                video = torch.cat([video, padding], dim=0)
            video = video.permute(1, 0, 2, 3)  # [C, T, H, W]
        else:
            raise RuntimeError(
                "No video backend available. Install `decord` or `av` for video loading."
            )

        C, T, H, W = video.shape
        target_w, target_h = self.size  # SIZE_CONFIGS gives (W, H)

        # Resize all frames at once: [C*T, H, W] -> [C*T, target_h, target_w]
        video_reshaped = video.contiguous().view(C * T, H, W)
        video_resized = transforms.functional.resize(
            video_reshaped,
            [target_h, target_w],
            interpolation=InterpolationMode.BICUBIC,
            antialias=True,
        )
        video_resized = video_resized.contiguous().view(C, T, target_h, target_w)

        # Normalize to [-1, 1]
        video_resized = video_resized.float()
        if video_resized.max() > 1.0:
            video_resized = video_resized / 255.0
        video_resized = (video_resized - 0.5) / 0.5
        return video_resized

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.items[idx]
        video = self._load_video(item.video_path)
        
        # Verify video has expected dimensions
        expected_shape = (3, self.frame_num, self.size[1], self.size[0])  # (C, T, H, W)
        if video.shape != expected_shape:
            logger.warning(
                f"Video {item.video_path} has shape {video.shape}, "
                f"expected {expected_shape}. This may cause batching issues."
            )
        
        result = {
            "prompt": item.prompt,
            "video": video,
            "ref_images": item.ref_images,
            "video_path": item.video_path,
        }
        
        # Pre-compute video latents, text embeddings, and reference image latents if requested
        if self.precompute_embeddings and self.vae is not None and self.text_encoder is not None:
            # Detect if we're in a worker process (multiprocessing)
            # In worker processes, encode on CPU to avoid CUDA context/file descriptor issues
            import multiprocessing
            is_worker_process = multiprocessing.current_process().name != "MainProcess"
            use_gpu_for_encoding = (
                not is_worker_process and 
                self.device and 
                self.device.type == "cuda"
            )
            
            # Encode on GPU for speed (main process) or CPU (worker processes), then move results to CPU
            with torch.no_grad():
                if use_gpu_for_encoding:
                    # Main process: use GPU for faster encoding
                    # Move VAE to GPU for encoding
                    vae_device = next(self.vae.model.parameters()).device
                    if vae_device.type != "cuda":
                        self.vae.model.to(self.device)
                    
                    # VAE encoding on GPU - video
                    video_gpu = video.to(self.device)
                    video_latent = self.vae.encode([video_gpu])[0]  # On GPU
                    video_latent = video_latent.cpu()  # Move result to CPU for storage
                    
                    # VAE encoding on GPU - reference images
                    ref_image_latents = None
                    if item.ref_images and len(item.ref_images) > 0:
                        # Load and preprocess reference images
                        from torchvision.transforms.functional import to_tensor
                        ref_images = load_ref_images(item.ref_images, size=self.size)  # self.size is (W, H) tuple
                        ref_vae_latents_list = []
                        for ref_image in ref_images:
                            # Normalize image: PIL -> tensor [0,1] -> [-1,1]
                            ref_tensor = to_tensor(ref_image).sub_(0.5).div_(0.5)  # [C, H, W] in [-1, 1]
                            ref_tensor = ref_tensor.to(self.device)
                            # Encode on GPU
                            img_vae_latent = self.vae.encode([ref_tensor.unsqueeze(1)])[0]  # [C_z, 1, H', W']
                            img_vae_latent = img_vae_latent.cpu()  # Move to CPU for storage
                            ref_vae_latents_list.append(img_vae_latent)
                        # Concatenate along temporal dimension
                        if ref_vae_latents_list:
                            ref_image_latents = torch.cat(ref_vae_latents_list, dim=1)  # [C_z, T_ref, H', W'] on CPU
                    
                    # Move VAE back to CPU
                    self.vae.model.cpu()
                    
                    # Move T5 to GPU for encoding
                    t5_device = next(self.text_encoder.model.parameters()).device
                    if t5_device.type != "cuda":
                        self.text_encoder.model.to(self.device)
                    
                    # Text encoding on GPU
                    text_embedding = self.text_encoder([item.prompt], self.device)[0]  # On GPU
                    text_embedding = text_embedding.cpu()  # Move result to CPU for storage
                    
                    # Move T5 back to CPU
                    self.text_encoder.model.cpu()
                else:
                    # Worker process: use CPU to avoid CUDA context issues
                    # Ensure models are on CPU
                    vae_device = next(self.vae.model.parameters()).device
                    if vae_device.type == "cuda":
                        self.vae.model.cpu()
                    
                    # VAE encoding on CPU - video
                    video_cpu = video.cpu() if video.device.type == "cuda" else video
                    video_latent = self.vae.encode([video_cpu])[0]  # On CPU
                    
                    # VAE encoding on CPU - reference images
                    ref_image_latents = None
                    if item.ref_images and len(item.ref_images) > 0:
                        # Load and preprocess reference images
                        from torchvision.transforms.functional import to_tensor
                        ref_images = load_ref_images(item.ref_images, size=self.size)  # self.size is (W, H) tuple
                        ref_vae_latents_list = []
                        for ref_image in ref_images:
                            # Normalize image: PIL -> tensor [0,1] -> [-1,1]
                            ref_tensor = to_tensor(ref_image).sub_(0.5).div_(0.5)  # [C, H, W] in [-1, 1]
                            # Encode on CPU
                            img_vae_latent = self.vae.encode([ref_tensor.unsqueeze(1)])[0]  # [C_z, 1, H', W']
                            ref_vae_latents_list.append(img_vae_latent)
                        # Concatenate along temporal dimension
                        if ref_vae_latents_list:
                            ref_image_latents = torch.cat(ref_vae_latents_list, dim=1)  # [C_z, T_ref, H', W'] on CPU
                    
                    # Ensure T5 is on CPU
                    t5_device = next(self.text_encoder.model.parameters()).device
                    if t5_device.type == "cuda":
                        self.text_encoder.model.cpu()
                    
                    # Text encoding on CPU
                    text_embedding = self.text_encoder([item.prompt], torch.device("cpu"))[0]  # On CPU
            
            result["video_latent"] = video_latent  # On CPU
            result["text_embedding"] = text_embedding  # On CPU
            if ref_image_latents is not None:
                result["ref_image_latents"] = ref_image_latents  # On CPU
        
        return result


def collate_fn(batch):
    """
    Custom collate function to handle variable-sized videos and lists.
    Videos should already be the same size from the dataset, but this handles edge cases.
    Also handles pre-computed video_latent and text_embedding if available.
    """
    # Separate the fields
    prompts = [item["prompt"] for item in batch]
    videos = [item["video"] for item in batch]
    ref_images_list = [item["ref_images"] for item in batch]
    video_paths = [item["video_path"] for item in batch]
    
    # Handle pre-computed embeddings if available
    video_latents = None
    text_embeddings = None
    ref_image_latents_list = None
    if "video_latent" in batch[0] and batch[0]["video_latent"] is not None:
        video_latents = [item["video_latent"] for item in batch]
    if "text_embedding" in batch[0] and batch[0]["text_embedding"] is not None:
        text_embeddings = [item["text_embedding"] for item in batch]
    if "ref_image_latents" in batch[0] and batch[0]["ref_image_latents"] is not None:
        ref_image_latents_list = [item["ref_image_latents"] for item in batch]
    
    # Get target dimensions from first video (all should be the same, but handle edge cases)
    target_shape = videos[0].shape  # [C, T, H, W]
    
    # Stack videos, ensuring they're all the same size
    video_tensors = []
    for video in videos:
        if video.shape != target_shape:
            # This shouldn't happen if dataset is working correctly, but handle it anyway
            C, T, H, W = video.shape
            tC, tT, tH, tW = target_shape
            
            # Ensure same dtype and device
            if video.dtype != videos[0].dtype:
                video = video.to(dtype=videos[0].dtype)
            
            # Pad or crop temporal dimension if needed
            if T < tT:
                padding = torch.zeros((C, tT - T, H, W), dtype=video.dtype)
                video = torch.cat([video, padding], dim=1)
            elif T > tT:
                video = video[:, :tT, :, :]
            
            # Pad or crop spatial dimensions if needed
            if H != tH or W != tW:
                if H < tH or W < tW:
                    # Pad
                    pad_h = max(0, tH - H)
                    pad_w = max(0, tW - W)
                    video = torch.nn.functional.pad(
                        video, (0, pad_w, 0, pad_h), mode='constant', value=0
                    )
                else:
                    # Crop
                    video = video[:, :, :tH, :tW]
        
        video_tensors.append(video)
    
    # Stack all videos into a batch tensor
    try:
        video_batch = torch.stack(video_tensors, dim=0)  # [B, C, T, H, W]
    except RuntimeError as e:
        # If stacking fails, print shapes for debugging
        shapes = [v.shape for v in video_tensors]
        raise RuntimeError(
            f"Failed to stack videos into batch. Video shapes: {shapes}, "
            f"Target shape: {target_shape}. Error: {e}"
        ) from e
    
    result = {
        "prompt": prompts,
        "video": video_batch,
        "ref_images": ref_images_list,
        "video_path": video_paths,
    }
    
    # Add pre-computed embeddings if available
    if video_latents is not None:
        result["video_latent"] = video_latents
    if text_embeddings is not None:
        result["text_embedding"] = text_embeddings
    if ref_image_latents_list is not None:
        result["ref_image_latents"] = ref_image_latents_list
    
    return result


def load_ref_images(path_list: List[str], size: tuple):
    """
    Load and resize reference images, following the same logic as
    `load_ref_images` in `generate.py`.
    """
    from PIL import Image, ImageOps

    w, h = size[0], size[1]
    ref_images = []

    for image_path in path_list:
        with Image.open(image_path) as img:
            img = img.convert("RGB")

            img_ratio = img.width / img.height
            target_ratio = w / h

            if img_ratio > target_ratio:
                new_width = w
                new_height = int(new_width / img_ratio)
            else:
                new_height = h
                new_width = int(new_height * img_ratio)

            img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)

            delta_w = w - img.size[0]
            delta_h = h - img.size[1]
            padding = (
                delta_w // 2,
                delta_h // 2,
                delta_w - (delta_w // 2),
                delta_h - (delta_h // 2),
            )
            new_img = ImageOps.expand(img, padding, fill=(255, 255, 255))
            ref_images.append(new_img)

    return ref_images


def encode_ref_images_cpu(vae, ref_images, target_device):
    """
    Encode reference images using VAE on GPU for speed, then move VAE and results back to CPU.
    Results are moved to target_device for use in training.
    """
    from torchvision.transforms.functional import to_tensor
    
    ref_vae_latents = []
    vae_device = next(vae.model.parameters()).device
    use_gpu = target_device.type == "cuda"
    
    # Move VAE to GPU for faster encoding if target is GPU
    if use_gpu and vae_device.type != "cuda":
        vae.model.to(target_device)
    
    for ref_image in ref_images:
        # Normalize image: PIL -> tensor [0,1] -> [-1,1] (same as get_vae_latents)
        ref_tensor = to_tensor(ref_image).sub_(0.5).div_(0.5)  # [C, H, W] in [-1, 1]
        # Move to device for encoding
        if use_gpu:
            ref_tensor = ref_tensor.to(target_device)
        # Encode (on GPU if available, faster)
        with torch.no_grad():
            img_vae_latent = vae.encode([ref_tensor.unsqueeze(1)])[0]  # [C_z, 1, H', W']
        # Move to target device (if not already there)
        if img_vae_latent.device != target_device:
            img_vae_latent = img_vae_latent.to(target_device)
        ref_vae_latents.append(img_vae_latent)
    
    # Move VAE back to CPU after encoding
    if use_gpu and vae_device.type != "cuda":
        vae.model.cpu()
    
    return torch.cat(ref_vae_latents, dim=1)  # [C_z, T_ref, H', W']


def build_scheduler(num_train_timesteps: int) -> FlowUniPCMultistepScheduler:
    # Match the construction used in inference (subject2video.WanS2V/WanT2V)
    scheduler = FlowUniPCMultistepScheduler(
        num_train_timesteps=num_train_timesteps,
        shift=1,
        use_dynamic_shifting=False,
    )
    return scheduler


def rectified_flow_step_s2v_batch(
    pipeline: Phantom_Wan_S2V,
    batch: Dict[str, Any],
    scheduler: FlowUniPCMultistepScheduler,
    device: torch.device,
    is_training: bool = True,
) -> torch.Tensor:
    """
    Batched rectified-flow training/eval step for subject-to-video.
    
    Processes a batch of samples in parallel:
      - Encode videos with VAE (batched)
      - Encode reference images with VAE per sample
      - Encode text with T5 (batched)
      - Sample timestep and noise per sample
      - Add noise using FlowUniPCMultistepScheduler.add_noise
      - Model predicts flow in a single batched forward pass; loss is MSE to (noise - clean)
    
    Args:
        batch: Dict with keys:
            - "prompt": List[str] of length batch_size
            - "video": Tensor [B, C, T, H, W]
            - "ref_images": List[List[str]] of length batch_size
        is_training: If False, use deterministic timestep sampling for eval
    
    Returns:
        Average loss across batch
    """
    batch_size = len(batch["prompt"])
    prompts = batch["prompt"]  # List[str]
    ref_images_list = batch["ref_images"]  # List[List[str]]
    n_prompt = pipeline.sample_neg_prompt
    
    # === Use pre-computed video latents if available, otherwise encode ===
    if "video_latent" in batch and batch["video_latent"][0] is not None:
        # Use pre-computed latents (on CPU, move to device)
        video_latents = [lat.to(device) for lat in batch["video_latent"]]  # List of [C_z, T_v, H', W']
        logger.debug("Using pre-computed video latents from dataset")
    else:
        # Fallback: encode videos on the fly (not recommended for memory)
        # Move VAE to device temporarily for encoding
        vae_device_before = next(pipeline.vae.model.parameters()).device
        vae_was_on_cpu = vae_device_before.type != "cuda"
        
        if vae_device_before != device:
            pipeline.vae.model.to(device)
        
        videos = batch["video"].to(device)  # [B, C, T, H, W]
        with torch.no_grad():
            video_list = [videos[i] for i in range(batch_size)]
            video_latents = pipeline.vae.encode(video_list)  # List of [C_z, T_v, H', W']
            del video_list
            if device.type == "cuda":
                torch.cuda.empty_cache()
        
        # Move VAE back to CPU to save GPU memory (if it was originally on CPU)
        if vae_was_on_cpu and device.type == "cuda":
            pipeline.vae.model.cpu()
    
    # === Prepare all samples for batched processing ===
    # Process ref images and prepare latents for each sample
    all_clean_latents = []
    all_noisy_latents = []
    all_t_video = []
    all_noise_video = []
    all_ref_vae_latents = []
    all_seq_lens = []
    
    num_train_steps = len(scheduler.timesteps)
    
    # Prepare timesteps for all samples
    if is_training:
        t_indices = torch.randint(0, num_train_steps, (batch_size,), dtype=torch.long)
    else:
        # For eval, use fixed timesteps (mid-range)
        t_indices = torch.full((batch_size,), num_train_steps // 2, dtype=torch.long)
    
    # scheduler.timesteps is on CPU, so index with CPU indices then move to device
    timesteps = scheduler.timesteps[t_indices].to(device=device, dtype=torch.int64)  # [B]
    
    for i in range(batch_size):
        video_latent = video_latents[i]  # [C_z, T_v, H', W']
        ref_paths = ref_images_list[i]
        
        if len(ref_paths) == 0:
            raise ValueError(
                f"Sample {i} in batch has no reference images for S2V training. "
                f"Video path: {batch['video_path'][i] if 'video_path' in batch else 'unknown'}. "
                f"This should have been filtered out during dataset loading. "
                f"Please check that all samples have at least one reference image."
            )
        
        # Use pre-computed reference image latents if available, otherwise encode on-the-fly
        if "ref_image_latents" in batch and batch["ref_image_latents"][i] is not None:
            # Use pre-computed latents (on CPU, move to device)
            ref_vae_latents = batch["ref_image_latents"][i].to(device)  # [C_z, T_ref, H', W']
            logger.debug(f"Using pre-computed reference image latents for sample {i}")
        else:
            # Fallback: encode reference images on-the-fly (not recommended for memory)
            ref_images = load_ref_images(ref_paths, size=pipeline.config.size)
            # Use CPU encoding to keep VAE off GPU
            ref_vae_latents = encode_ref_images_cpu(pipeline.vae, ref_images, device)  # [C_z, T_ref, H', W']
        all_ref_vae_latents.append(ref_vae_latents)
        
        # Build latent tensor
        clean_latents = torch.cat([video_latent, ref_vae_latents], dim=1)  # [C_z, T_v+T_ref, H', W']
        t_video = video_latent.shape[1]
        all_t_video.append(t_video)
        
        # Sample noise
        noise = torch.randn_like(clean_latents)
        noise_video = noise[:, :t_video, :, :]
        all_noise_video.append(noise_video)
        
        # Add noise (per sample since timesteps can differ)
        noisy_latents = scheduler.add_noise(
            clean_latents.unsqueeze(0),  # [1, C, T, H, W]
            noise.unsqueeze(0),
            timesteps[i:i+1],  # [1]
        )
        print(noisy_latents.shape)
        # .squeeze(0)
        
        # Compose noisy latents with ref (for model input)
        noisy_with_ref = torch.cat(
            [
                noisy_latents[:, :t_video, :, :],
                ref_vae_latents,
            ],
            dim=1,
        )
        
        all_clean_latents.append(clean_latents)
        all_noisy_latents.append(noisy_with_ref)
        
        # Compute seq_len for this sample
        # Recover original frame number from video_latent shape: T_vae = (F - 1) // stride[0] + 1
        # So F ≈ (T_vae - 1) * stride[0] + 1, but we can use T_vae directly for seq_len calculation
        T_vae = video_latent.shape[1]  # Temporal dimension after VAE encoding
        target_shape = (
            pipeline.vae.model.z_dim,
            T_vae + ref_vae_latents.shape[1],  # Total temporal dims (video + ref)
            video_latent.shape[2],
            video_latent.shape[3],
        )
        
        seq_len = (
            (target_shape[2] * target_shape[3])
            // (pipeline.patch_size[1] * pipeline.patch_size[2])
            * target_shape[1]
        )
        all_seq_lens.append(seq_len)
    
    # Use max seq_len for model forward (model will pad internally)
    max_seq_len = max(all_seq_lens)
    
    # === Text encoding (batched) ===
    # Use pre-computed text embeddings if available, otherwise encode
    if "text_embedding" in batch and batch["text_embedding"][0] is not None:
        # Use pre-computed embeddings (on CPU, move to device)
        contexts = [emb.to(device) for emb in batch["text_embedding"]]  # List of [L, C]
        logger.debug("Using pre-computed text embeddings from dataset")
        # Encode null prompt (only need to do this once, can cache if needed)
        if not pipeline.t5_cpu:
            pipeline.text_encoder.model.to(device)
            context_null_list = pipeline.text_encoder([n_prompt], device)
            context_null = context_null_list[0]
            pipeline.text_encoder.model.cpu()  # Move back to CPU
        else:
            context_null_list = pipeline.text_encoder([n_prompt], torch.device("cpu"))
            context_null = context_null_list[0].to(device)
        contexts_null = [context_null] * batch_size
    else:
        # Fallback: encode text on the fly (not recommended for memory)
        if not pipeline.t5_cpu:
            pipeline.text_encoder.model.to(device)
            contexts = pipeline.text_encoder(prompts, device)  # List of tensors [L, C] in float32
            context_null_list = pipeline.text_encoder([n_prompt], device)
            context_null = context_null_list[0]
            pipeline.text_encoder.model.cpu()  # Move back to CPU after encoding
            contexts_null = [context_null] * batch_size
        else:
            contexts = pipeline.text_encoder(prompts, torch.device("cpu"))
            context_null_list = pipeline.text_encoder([n_prompt], torch.device("cpu"))
            context_null = context_null_list[0]
            contexts = [t.to(device) for t in contexts]
            context_null = context_null.to(device)
            contexts_null = [context_null] * batch_size
    
    # === Batched forward pass ===
    pipeline.model.to(device)
    
    # Get model's param_dtype for autocast
    param_dtype = pipeline.param_dtype
    
    # Prepare model inputs: list of latents (one per sample)
    model_inputs = all_noisy_latents  # List of [C_z, T_total, H', W']
    
    # Conditional prediction (batched) - use autocast like in inference
    with torch.cuda.amp.autocast(enabled=True, dtype=param_dtype):
        preds_cond = pipeline.model(
            model_inputs,
            t=timesteps,  # [B]
            context=contexts,  # List of [L, C] in float32, autocast will convert
            seq_len=max_seq_len,
        )  # Returns List of [C_out, T_total, H', W']
    
    # Clear cache between forward passes to free memory
    if device.type == "cuda":
        torch.cuda.empty_cache()
    
    # Unconditional prediction (batched) - use autocast like in inference
    with torch.cuda.amp.autocast(enabled=True, dtype=param_dtype):
        preds_uncond = pipeline.model(
            model_inputs,
            t=timesteps,  # [B]
            context=contexts_null,  # List of [L, C] in float32, autocast will convert
            seq_len=max_seq_len,
        )  # Returns List of [C_out, T_total, H', W']
    
    # === Compute losses per sample ===
    losses = []
    loss_fn = nn.MSELoss()
    
    for i in range(batch_size):
        t_video = all_t_video[i]
        
        # Extract video portion from predictions
        pred_cond_video = preds_cond[i][:, :t_video, :, :]
        pred_uncond_video = preds_uncond[i][:, :t_video, :, :]
        
        # Get clean video and noise
        clean_video = all_clean_latents[i][:, :t_video, :, :]
        noise_video = all_noise_video[i]
        target_flow = noise_video - clean_video
        
        # Rectified flow loss
        loss_cond = loss_fn(pred_cond_video, target_flow)
        loss_uncond = loss_fn(pred_uncond_video, target_flow)
        loss = 0.5 * (loss_cond + loss_uncond)
        
        losses.append(loss)
    
    # Average loss across batch
    avg_loss = torch.stack(losses).mean()
    
    # Clean up intermediate tensors to free memory
    del preds_cond, preds_uncond, model_inputs
    if device.type == "cuda":
        torch.cuda.empty_cache()
    
    return avg_loss


def train(
    args: argparse.Namespace,
):
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s: %(message)s",
    )

    device = torch.device(f"cuda:{args_device}") if torch.cuda.is_available() else torch.device("cpu")
    logger.info(f"Using device: {device}")

    # === Config & pipeline (S2V) ===
    cfg = WAN_CONFIGS["s2v-1.3B"]
    cfg.size = SIZE_CONFIGS[args.size]

    pipeline = Phantom_Wan_S2V(
        config=cfg,
        checkpoint_dir=args.ckpt_dir,
        phantom_ckpt=args.phantom_ckpt,
        device_id=args_device,
        rank=0,
        t5_fsdp=False,
        dit_fsdp=False,
        use_usp=False,
        t5_cpu=args.t5_cpu,
    )

    # Enable training on DiT backbone
    if args.use_lora:
        logger.info(
            f"Applying LoRA: rank={args.lora_rank}, alpha={args.lora_alpha}, "
            f"target_blocks={args.lora_target_blocks}, "
            f"target_attention_types={args.lora_target_attention_types}"
        )
        apply_lora_to_model(
            pipeline.model,
            rank=args.lora_rank,
            alpha=args.lora_alpha,
            target_blocks=args.lora_target_blocks,
            target_attention_types=args.lora_target_attention_types,
        )
    else:
        for p in pipeline.model.parameters():
            p.requires_grad = True

    pipeline.model.train()
    pipeline.vae.model.eval().requires_grad_(False)
    pipeline.text_encoder.model.eval().requires_grad_(False)
    
    # Move VAE and T5 to CPU to save GPU memory during training
    # They will only be moved to GPU temporarily during data loading for encoding
    pipeline.vae.model.cpu()
    pipeline.text_encoder.model.cpu()
    logger.info("Moved VAE and T5 to CPU to save GPU memory. They will be used on CPU during data loading.")

    # === Dataset & DataLoader ===
    # Only pre-compute embeddings when num_workers=0 to avoid multiprocessing issues
    # When num_workers > 0, models would be pickled and sent to workers, causing CUDA context issues
    precompute_embeddings = (args.num_workers == 0)
    if args.num_workers > 0:
        logger.info(
            f"num_workers={args.num_workers} > 0. Pre-computation disabled to avoid multiprocessing issues. "
            f"Embeddings will be computed on-the-fly during training. "
            f"Set --num_workers 0 if you want to pre-compute embeddings (slower data loading but faster training)."
        )
    
    train_dataset = Subject2VideoDataset(
        video_dir=args.train_video_dir,
        annotation_file=args.train_annotations,
        frame_num=args.frame_num,
        size=args.size,
        vae=pipeline.vae if precompute_embeddings else None,
        text_encoder=pipeline.text_encoder if precompute_embeddings else None,
        device=device if precompute_embeddings else None,
        precompute_embeddings=precompute_embeddings,
    )
    print(len(train_dataset))
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_fn,  # Custom collate to handle variable-sized videos
    )
    
    # Validation dataset (if provided)
    val_dataloader = None
    if args.val_annotations:
        val_dataset = Subject2VideoDataset(
            video_dir=args.val_video_dir,
            annotation_file=args.val_annotations,
            frame_num=args.frame_num,
            size=args.size,
            vae=pipeline.vae if precompute_embeddings else None,
            text_encoder=pipeline.text_encoder if precompute_embeddings else None,
            device=device if precompute_embeddings else None,
            precompute_embeddings=precompute_embeddings,
        )
        val_dataloader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            collate_fn=collate_fn,  # Custom collate to handle variable-sized videos
        )
        logger.info(f"Validation set: {len(val_dataset)} samples")

    # === Scheduler for rectified-flow noise ===
    scheduler = build_scheduler(num_train_timesteps=cfg.num_train_timesteps)

    # === Optimizer & AMP ===
    trainable_params = [p for p in pipeline.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    scaler = GradScaler(enabled=args.mixed_precision)

    os.makedirs(args.output_dir, exist_ok=True)
    
    # === Initialize wandb ===
    if args.use_wandb:
        if not WANDB_AVAILABLE:
            logger.warning("wandb requested but not available. Install with: pip install wandb")
            args.use_wandb = False
        else:
            wandb.init(
                project=args.wandb_project,
                name=args.wandb_run_name,
                config={
                    "lr": args.lr,
                    "weight_decay": args.weight_decay,
                    "batch_size": args.batch_size,
                    "epochs": args.epochs,
                    "frame_num": args.frame_num,
                    "size": args.size,
                    "mixed_precision": args.mixed_precision,
                    "use_lora": args.use_lora,
                    "lora_rank": args.lora_rank if args.use_lora else None,
                    "lora_alpha": args.lora_alpha if args.use_lora else None,
                    "num_train_samples": len(train_dataset),
                    "num_val_samples": len(val_dataset) if val_dataloader else 0,
                    "t5_cpu": args.t5_cpu,
                    "device": args_device,
                },
                dir=args.output_dir,
            )
            logger.info(f"Initialized wandb run: {wandb.run.name}")

    def validate(pipeline, dataloader, scheduler, device, epoch, step, args):
        """Run validation and return metrics."""
        pipeline.model.eval()
        total_loss = 0.0
        num_samples = 0
        
        with torch.no_grad():
            for batch in dataloader:
                with autocast(enabled=args.mixed_precision and device.type == "cuda"):
                    loss = rectified_flow_step_s2v_batch(
                        pipeline=pipeline,
                        batch=batch,
                        scheduler=scheduler,
                        device=device,
                        is_training=False,
                    )
                
                batch_size = len(batch["prompt"])
                total_loss += loss.item() * batch_size
                num_samples += batch_size
        
        avg_loss = total_loss / num_samples if num_samples > 0 else 0.0
        logger.info(
            f"Validation - Epoch {epoch+1} Step {step} - "
            f"Loss: {avg_loss:.6f} (n={num_samples})"
        )
        
        val_metrics = {
            "val_loss": avg_loss,
            "val/num_samples": num_samples,
        }
        
        if args.use_wandb:
            wandb.log({
                "val/loss": avg_loss,
                "val/num_samples": num_samples,
                "val/epoch": epoch + 1,
                "val/step": step,
            }, step=step)
        
        pipeline.model.train()
        return val_metrics
    
    global_step = 0
    best_val_loss = float("inf")
    
    for epoch in range(args.epochs):
        for it, batch in enumerate(train_dataloader):
            global_step += 1

            optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=args.mixed_precision and device.type == "cuda"):
                loss = rectified_flow_step_s2v_batch(
                    pipeline=pipeline,
                    batch=batch,
                    scheduler=scheduler,
                    device=device,
                    is_training=True,
                )

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            # Clear cache after backward pass to free memory
            if device.type == "cuda":
                torch.cuda.empty_cache()
            
            # Get current learning rate
            current_lr = optimizer.param_groups[0]["lr"]

            if global_step % args.log_interval == 0:
                log_dict = {
                    "train/loss": loss.item(),
                    "train/learning_rate": current_lr,
                    "train/epoch": epoch + 1,
                    "train/step": global_step,
                    "train/iter": it + 1,
                }
                logger.info(
                    f"Epoch {epoch+1}/{args.epochs} "
                    f"Iter {it+1}/{len(train_dataloader)} "
                    f"Step {global_step} "
                    f"Loss {loss.item():.6f} "
                    f"LR {current_lr:.2e}"
                )
                
                if args.use_wandb:
                    wandb.log(log_dict, step=global_step)

            # Validation
            if val_dataloader and args.val_interval > 0 and global_step % args.val_interval == 0:
                val_metrics = validate(pipeline, val_dataloader, scheduler, device, epoch, global_step, args)
                val_loss = val_metrics["val_loss"]
                
                # Save best model
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_ckpt_path = os.path.join(args.output_dir, "pipeline_best.pt")
                    logger.info(f"New best validation loss: {best_val_loss:.6f}. Saving to {best_ckpt_path}")
                    torch.save(
                        {
                            "model": pipeline.model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "step": global_step,
                            "epoch": epoch,
                            "val_loss": val_loss,
                            "config": vars(args),
                        },
                        best_ckpt_path,
                    )
                    if args.use_lora:
                        best_lora_path = os.path.join(args.output_dir, "lora_best.pt")
                        save_lora_weights(pipeline.model, best_lora_path)
                    
                    if args.use_wandb:
                        wandb.log({
                            "val/best_loss": best_val_loss,
                            "val/best_step": global_step,
                        }, step=global_step)

            # if args.save_interval > 0 and global_step % args.save_interval == 0:
            #     ckpt_path = os.path.join(args.output_dir, f"pipeline_step_{global_step}.pt")
            #     logger.info(f"Saving checkpoint to {ckpt_path}")
            #     torch.save(
            #         {
            #             "model": pipeline.model.state_dict(),
            #             "optimizer": optimizer.state_dict(),
            #             "step": global_step,
            #             "epoch": epoch,
            #             "config": vars(args),
            #         },
            #         ckpt_path,
            #     )
            #     if args.use_lora:
            #         lora_path = os.path.join(args.output_dir, f"lora_step_{global_step}.pt")
            #         logger.info(f"Saving LoRA weights to {lora_path}")
            #         save_lora_weights(pipeline.model, lora_path)
        
        # Validation at end of epoch
        if val_dataloader:
            val_metrics = validate(pipeline, val_dataloader, scheduler, device, epoch, global_step, args)
            val_loss = val_metrics["val_loss"]
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_ckpt_path = os.path.join(args.output_dir, "pipeline_best.pt")
                logger.info(f"New best validation loss: {best_val_loss:.6f}. Saving to {best_ckpt_path}")
                torch.save(
                    {
                        "model": pipeline.model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "step": global_step,
                        "epoch": epoch,
                        "val_loss": val_loss,
                        "config": vars(args),
                    },
                    best_ckpt_path,
                )
                if args.use_lora:
                    best_lora_path = os.path.join(args.output_dir, "lora_best.pt")
                    save_lora_weights(pipeline.model, best_lora_path)
                
                if args.use_wandb:
                    wandb.log({
                        "val/best_loss": best_val_loss,
                        "val/best_step": global_step,
                    }, step=global_step)

    # Final save
    final_ckpt = os.path.join(args.output_dir, "pipeline_final.pt")
    logger.info(f"Saving final model checkpoint to {final_ckpt}")
    torch.save(
        {
            "model": pipeline.model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": global_step,
            "config": vars(args),
        },
        final_ckpt,
    )
    if args.use_lora:
        final_lora = os.path.join(args.output_dir, "lora_final.pt")
        logger.info(f"Saving final LoRA weights to {final_lora}")
        save_lora_weights(pipeline.model, final_lora)
    
    # Finalize wandb
    if args.use_wandb:
        wandb.log({
            "train/final_step": global_step,
            "val/final_best_loss": best_val_loss if val_dataloader else None,
        }, step=global_step)
        wandb.finish()
        logger.info("wandb run finished")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rectified-flow finetuning for Phantom-Wan subject-to-video (S2V) with optional LoRA."
    )

    parser.add_argument(
        "--train_video_dir",
        type=str,
        default="/hdd1/aj38253/vr/videos",
    )

    parser.add_argument(
        "--val_video_dir",
        type=str,
        default="/hdd1/aj38253/vr/videos",
    )

    # Data / IO
    parser.add_argument(
        "--train_annotations",
        type=str,
        default="/home/aj38253/vr/Phantom-video-xl/train_data.json",
        help=(
            "Path to JSON/JSONL annotation file. "
            'Each entry: {"prompt": str, "video": str, "ref_images": [str, ...]}'
        ),
    )
    parser.add_argument(
        "--val_annotations",
        type=str,
        default="/home/aj38253/vr/Phantom-video-xl/val_data.json",
        help=(
            "Optional path to validation JSON/JSONL annotation file. "
            "If provided, validation will run periodically during training."
        ),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./s2v_finetune_outputs_rank32_alpha32_lr1e-4_wd1e-2",
        help="Directory to save checkpoints and logs.",
    )

    # Model / checkpoints
    parser.add_argument(
        "--ckpt_dir",
        type=str,
        default="/hdd1/aj/Wan2.1-T2V-1.3B",
        help="Path to base Wan checkpoints (T5, VAE, etc.).",
    )
    parser.add_argument(
        "--phantom_ckpt",
        type=str,
        default='/hdd1/aj/Phantom-Wan-Models/Phantom-Wan-1.3B.pth',
        help="Path to Phantom-Wan DiT checkpoint for S2V (e.g., safetensors directory).",
    )
    parser.add_argument(
        "--size",
        type=str,
        default="832*480",
        choices=list(SIZE_CONFIGS.keys()),
        help="Output video size key (width*height), consistent with inference.",
    )
    parser.add_argument(
        "--frame_num",
        type=int,
        default=5,
        help="Number of frames sampled per video (should match inference, 4n+1).",
    )
    # parser.add_argument(
    #     "--device",
    #     type=int,
    #     default=0,
    #     help="CUDA device index.",
    # )
    parser.add_argument(
        "--t5_cpu",
        action="store_true",
        help="Place T5 encoder on CPU to save GPU memory.",
    )

    # Optimization
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument(
        "--batch_size", 
        type=int, 
        default=1, 
        help="Batch size for training and validation. Reduce to 1 if you encounter OOM errors."
    )
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--mixed_precision", action="store_true", help="Use AMP mixed precision on CUDA.")
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--save_interval", type=int, default=150)
    parser.add_argument(
        "--val_interval",
        type=int,
        default=150,
        help="Run validation every N training steps. Set to 0 to disable validation during training.",
    )

    # LoRA
    parser.add_argument(
        "--use_lora",
        action="store_true",
        help="Enable LoRA finetuning on the Wan DiT backbone.",
    )
    parser.add_argument(
        "--lora_rank",
        type=int,
        default=32,
        help="LoRA rank.",
    )
    parser.add_argument(
        "--lora_alpha",
        type=float,
        default=32,
        help="LoRA scaling factor alpha.",
    )
    parser.add_argument(
        "--lora_target_blocks",
        type=lambda s: [int(x) for x in s.split(",")] if s else None,
        default=None,
        help="Optional comma-separated list of block indices to apply LoRA to (e.g., '0,1,2'). None = all blocks.",
    )
    parser.add_argument(
        "--lora_target_attention_types",
        type=lambda s: s.split(",") if s else None,
        default=None,
        help="Attention types to apply LoRA to, comma-separated subset of ['self','cross']. None = both.",
    )

    # Wandb logging
    parser.add_argument(
        "--use_wandb",
        action="store_true",
        help="Enable Weights & Biases logging for experiment tracking.",
    )
    parser.add_argument(
        "--wandb_project",
        type=str,
        default="phantom-wan-s2v-finetune",
        help="Wandb project name.",
    )
    parser.add_argument(
        "--wandb_run_name",
        type=str,
        default="rank32_alpha32_lr1e-4_wd1e-2",
        help="Wandb run name. If not provided, will be auto-generated.",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)


