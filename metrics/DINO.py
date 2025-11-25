"""
DINO-based Video Consistency Metric

This implementation uses DINO (self-DIstillation with NO labels) architecture
to measure temporal consistency in video generation models.

References:
- DINO: "Emerging Properties in Self-Supervised Vision Transformers" (Caron et al., 2021)
- DINOv2: "DINOv2: Learning Robust Visual Features without Supervision" (Oquab et al., 2023)
- Video consistency metrics using DINO embeddings have been used in:
  - DIVE: Subject-driven video editing with temporal consistency
  - Various video generation evaluation frameworks

The metric works by:
1. Sampling frames at intervals (to avoid redundancy from consecutive frames)
2. Extracting DINO embeddings for each sampled frame
3. Computing L2 distances between consecutive frame embeddings
4. Lower distances indicate higher temporal consistency
"""

import torch
import torch.nn.functional as F
from typing import List, Optional, Dict, Union
import numpy as np
from torchvision import transforms
import warnings
import json

# Video loading libraries
try:
    import decord
    decord.bridge.set_bridge('torch')
    DECORD_AVAILABLE = True
except ImportError:
    DECORD_AVAILABLE = False
    try:
        import cv2
        CV2_AVAILABLE = True
    except ImportError:
        CV2_AVAILABLE = False
        warnings.warn("Neither decord nor cv2 available. Install decord: pip install decord")

try:
    import dinov2
    from dinov2.models import build_model_from_cfg
    from dinov2.utils.config import setup
    DINO_AVAILABLE = True
except ImportError:
    try:
        # Alternative: Use torch.hub to load DINO
        DINO_AVAILABLE = True
        DINO_TORCHHUB = True
    except:
        DINO_AVAILABLE = False
        warnings.warn("DINO not available. Install with: pip install dinov2 or use torch.hub")

def load_video_frames(video_path: str, start_time: float, end_time: float, fps: Optional[float] = None):
    """
    Load video frames between start_time and end_time.
    
    Args:
        video_path: Path to video file
        start_time: Start time in seconds
        end_time: End time in seconds
        fps: Optional FPS (will be detected from video if not provided)
    
    Returns:
        Tensor of frames [T, H, W, C] or [T, C, H, W] depending on library
    """
    if DECORD_AVAILABLE:
        vr = decord.VideoReader(video_path)
        if fps is None:
            fps = vr.get_avg_fps()
        
        start_frame = int(start_time * fps)
        end_frame = int(end_time * fps)
        end_frame = min(end_frame, len(vr))
        
        if start_frame >= end_frame:
            return torch.zeros((0, 3, 224, 224))
        
        frames = vr.get_batch(list(range(start_frame, end_frame)))
        # decord returns [T, H, W, C] with values in [0, 255]
        frames = frames.float() / 255.0
        # Convert to [T, C, H, W]
        frames = frames.permute(0, 3, 1, 2)
        return frames
    
    elif CV2_AVAILABLE:
        cap = cv2.VideoCapture(video_path)
        if fps is None:
            fps = cap.get(cv2.CAP_PROP_FPS)
        
        start_frame = int(start_time * fps)
        end_frame = int(end_time * fps)
        
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        frames = []
        
        frame_idx = start_frame
        while frame_idx < end_frame:
            ret, frame = cap.read()
            if not ret:
                break
            # Convert BGR to RGB and normalize
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = torch.from_numpy(frame).float() / 255.0
            # [H, W, C] -> [C, H, W]
            frame = frame.permute(2, 0, 1)
            frames.append(frame)
            frame_idx += 1
        
        cap.release()
        if len(frames) == 0:
            return torch.zeros((0, 3, 224, 224))
        return torch.stack(frames)  # [T, C, H, W]
    
    else:
        raise RuntimeError("No video loading library available. Install decord: pip install decord")

def get_step_faithfulness(
    model,
    tokenizer,
    video_data: Union[str, Dict, List[Dict]],
    num_negatives: int = 4,
    frame_step: int = 5,
    device: Optional[torch.device] = None,
    return_per_frame: bool = False
) -> Dict:
    """
    Compute temporal consistency metric for video generation using DINO embeddings.
    
    This function measures how consistent frames are over time by:
    - Loading video segments based on start/end times from JSON data
    - Sampling frames at regular intervals (frame_step) within each segment
    - Extracting DINO embeddings for each sampled frame
    - Computing L2 distances between consecutive frame embeddings
    
    Args:
        model: Pre-trained DINO model (can be None if using torch.hub)
        tokenizer: Tokenizer (kept for API compatibility, not used for visual consistency)
        video_data: Can be:
                   - Path to JSON file containing video metadata
                   - Dictionary with keys: 'filename', 'text' (list), 'start' (list), 'end' (list)
                   - List of dictionaries (one per video)
        num_negatives: Number of negative samples (for future contrastive learning)
        frame_step: Interval for sampling frames (e.g., 5 means every 5th frame)
                   Higher values reduce redundancy from consecutive frames
        device: Device to run computation on (default: cuda if available)
        return_per_frame: If True, return per-frame distances in addition to average
        
    Returns:
        Dictionary containing:
            - 'avg_l2_distance': Average L2 distance between consecutive sampled frames
            - 'std_l2_distance': Standard deviation of L2 distances
            - 'min_l2_distance': Minimum L2 distance
            - 'max_l2_distance': Maximum L2 distance
            - 'per_segment_results': List of results for each text segment
            - 'per_frame_distances': List of distances (if return_per_frame=True)
            - 'num_frames_sampled': Number of frames actually sampled
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load DINO model if not provided
    if model is None:
        # Use DINOv2 from torch.hub (more reliable)
        model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')
        model = model.to(device)
        model.eval()
    else:
        model = model.to(device)
        model.eval()
    
    # DINO preprocessing (ImageNet normalization)
    transform = transforms.Compose([
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    # Parse video_data input
    if isinstance(video_data, str):
        # Assume it's a JSON file path
        with open(video_data, 'r') as f:
            video_data = json.load(f)
    
    if isinstance(video_data, dict):
        # Single video entry
        video_data = [video_data]
    
    all_results = []
    
    # Process each video entry
    for video_idx, video_entry in enumerate(video_data):
        video_path = video_entry['filename']
        texts = video_entry['text']  # List of text descriptions
        start_times = video_entry['start']  # List of start times
        end_times = video_entry['end']  # List of end times
        
        # Process each text segment
        segment_results = []
        for segment_idx, (text, start, end) in enumerate(zip(texts, start_times, end_times)):
            # Load frames for this segment
            try:
                frames = load_video_frames(video_path, start, end)
            except Exception as e:
                warnings.warn(f"Error loading segment {segment_idx} from {video_path}: {e}")
                continue
            
            if frames.shape[0] == 0:
                warnings.warn(f"No frames loaded for segment {segment_idx} ({start}s-{end}s)")
                continue
            
            # Process this segment
            clip = frames  # frames is already [T, C, H, W]
            # Frames are already in [T, C, H, W] format and normalized to [0, 1]
            num_frames = clip.shape[0]
            frames = clip
            
            # Sample frames at intervals
            # Ensure we get at least 2 frames for distance computation
            if num_frames < 2:
                # Not enough frames for distance computation
                warnings.warn(f"Segment {segment_idx} has only {num_frames} frame(s), skipping distance computation")
                segment_result = {
                    'segment_idx': segment_idx,
                    'text': text,
                    'start_time': start,
                    'end_time': end,
                    'avg_l2_distance': 0.0,
                    'std_l2_distance': 0.0,
                    'min_l2_distance': 0.0,
                    'max_l2_distance': 0.0,
                    'num_frames_sampled': num_frames,
                    'per_frame_distances': [],
                    'warning': f'Only {num_frames} frame(s) available'
                }
                segment_results.append(segment_result)
                continue
            
            sampled_indices = list(range(0, num_frames, frame_step))
            if len(sampled_indices) < 2:
                # If we have too few sampled frames, reduce frame_step or use all frames
                # Try to get at least 2 frames
                if num_frames >= 2:
                    # Use first and last frame, plus some in between
                    sampled_indices = [0, num_frames - 1]
                    if num_frames > 2:
                        # Add middle frame if available
                        mid = num_frames // 2
                        if mid not in sampled_indices:
                            sampled_indices.append(mid)
                    sampled_indices.sort()
                else:
                    sampled_indices = list(range(num_frames))
            
            sampled_frames = frames[sampled_indices]
            
            # Extract embeddings for sampled frames
            frame_embeddings = []
            with torch.no_grad():
                for frame in sampled_frames:
                    # Ensure frame is [C, H, W] and move to device
                    if frame.dim() == 3:
                        frame = frame.unsqueeze(0)  # Add batch dimension
                    
                    # Move frame to device
                    frame = frame.to(device)
                    
                    # Resize to 224x224 if needed (DINO standard input size)
                    if frame.shape[-1] != 224 or frame.shape[-2] != 224:
                        frame = F.interpolate(frame, size=(224, 224), mode='bilinear', align_corners=False)
                    
                    # Apply normalization
                    frame = transform(frame)
                    
                    # Extract features using DINO
                    # DINOv2 models return a dict with different keys depending on the model
                    features = model(frame)
                    
                    # Handle different output formats
                    if isinstance(features, dict):
                        # DINOv2 typically returns dict with keys like:
                        # 'x_norm_clstoken', 'x_norm_patchtokens', 'x_prenorm', etc.
                        if 'x_norm_clstoken' in features:
                            # Use normalized CLS token (recommended for DINOv2)
                            embedding = features['x_norm_clstoken']
                        elif 'cls_token' in features:
                            embedding = features['cls_token']
                        elif 'x_prenorm' in features:
                            # Use pre-normalized features, take CLS token
                            embedding = features['x_prenorm'][:, 0, :]
                        else:
                            # Fallback: use first value
                            embedding = list(features.values())[0]
                            if embedding.dim() == 3:
                                embedding = embedding[:, 0, :]  # Take CLS token
                    elif features.dim() == 3:
                        # [B, N, D] - take CLS token (first token)
                        embedding = features[:, 0, :]
                    elif features.dim() == 2:
                        # [B, D] - already pooled
                        embedding = features
                    else:
                        # Flatten if needed
                        embedding = features.view(features.shape[0], -1)
                    
                    # Normalize embeddings (L2 normalization)
                    embedding = F.normalize(embedding, p=2, dim=1)
                    frame_embeddings.append(embedding.squeeze(0))  # Remove batch dim
            
            # Compute L2 distances between consecutive frame embeddings
            l2_distances = []
            for i in range(len(frame_embeddings) - 1):
                # L2 distance between normalized embeddings
                # Using cosine distance: 1 - cosine_similarity, or direct L2
                dist = torch.norm(frame_embeddings[i] - frame_embeddings[i + 1], p=2).item()
                l2_distances.append(dist)
        
            if len(l2_distances) == 0:
                # Single frame case
                segment_result = {
                    'segment_idx': segment_idx,
                    'text': text,
                    'start_time': start,
                    'end_time': end,
                    'avg_l2_distance': 0.0,
                    'std_l2_distance': 0.0,
                    'min_l2_distance': 0.0,
                    'max_l2_distance': 0.0,
                    'num_frames_sampled': len(sampled_indices),
                    'per_frame_distances': []
                }
            else:
                l2_distances = np.array(l2_distances)
                segment_result = {
                    'segment_idx': segment_idx,
                    'text': text,
                    'start_time': start,
                    'end_time': end,
                    'avg_l2_distance': float(np.mean(l2_distances)),
                    'std_l2_distance': float(np.std(l2_distances)),
                    'min_l2_distance': float(np.min(l2_distances)),
                    'max_l2_distance': float(np.max(l2_distances)),
                    'num_frames_sampled': len(sampled_indices),
                }
                if return_per_frame:
                    segment_result['per_frame_distances'] = l2_distances.tolist()
            
            segment_results.append(segment_result)
        
        # Aggregate results for this video
        if len(segment_results) > 0:
            video_result = {
                'video_idx': video_idx,
                'video_path': video_path,
                'per_segment_results': segment_results,
                'num_segments': len(segment_results),
            }
            
            # Compute overall statistics for this video
            all_segment_avg_distances = [s['avg_l2_distance'] for s in segment_results if s['avg_l2_distance'] > 0]
            if len(all_segment_avg_distances) > 0:
                video_result['avg_l2_distance'] = float(np.mean(all_segment_avg_distances))
                video_result['std_l2_distance'] = float(np.std(all_segment_avg_distances))
                video_result['min_l2_distance'] = float(np.min(all_segment_avg_distances))
                video_result['max_l2_distance'] = float(np.max(all_segment_avg_distances))
            else:
                video_result['avg_l2_distance'] = 0.0
                video_result['std_l2_distance'] = 0.0
                video_result['min_l2_distance'] = 0.0
                video_result['max_l2_distance'] = 0.0
            
            all_results.append(video_result)
    
    # Aggregate results across all videos
    if len(all_results) == 1:
        return all_results[0]
    elif len(all_results) == 0:
        return {
            'avg_l2_distance': 0.0,
            'std_l2_distance': 0.0,
            'min_l2_distance': 0.0,
            'max_l2_distance': 0.0,
            'num_videos': 0
        }
    else:
        # Return aggregated statistics across all videos
        all_video_avg_distances = [r['avg_l2_distance'] for r in all_results if r['avg_l2_distance'] > 0]
        if len(all_video_avg_distances) > 0:
            return {
                'avg_l2_distance': float(np.mean(all_video_avg_distances)),
                'std_l2_distance': float(np.std(all_video_avg_distances)),
                'min_l2_distance': float(np.min([r['min_l2_distance'] for r in all_results])),
                'max_l2_distance': float(np.max([r['max_l2_distance'] for r in all_results])),
                'per_video_results': all_results,
                'num_videos': len(all_results)
            }
        else:
            return {
                'avg_l2_distance': 0.0,
                'std_l2_distance': 0.0,
                'min_l2_distance': 0.0,
                'max_l2_distance': 0.0,
                'per_video_results': all_results,
                'num_videos': len(all_results)
            }

# Example usage:
print("DINO-based consistency metric function defined.")
print("\nTo use:")
print("1. Load DINO model: model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')")
print("2. Prepare video data as JSON or dict with 'filename', 'text', 'start', 'end' keys")
print("3. Call: results = get_step_faithfulness(model, None, video_data, frame_step=5)")
print("\nExample video_data format:")
print("""
video_data = {
    'filename': '/path/to/video.mp4',
    'text': ['text1', 'text2', ...],
    'start': [0.0, 5.0, ...],
    'end': [5.0, 10.0, ...]
}
""")

# Load DINO model for consistency metric
print("Loading DINOv2 model...")
model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')
print("Model loaded successfully!")

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Prepare video data - UPDATE THESE PATHS
video_path = "sample/video5.mp4"  # Update this path to your MP4 file
json_path = "sample/combined_output_5.json"  # If you have a JSON file, set this path. Otherwise, define data below.

# Option 1: Load from JSON file (if you have one)
if json_path is not None:
    with open(json_path, 'r') as f:
        video_data = json.load(f)
    print(f"Loaded video data from: {json_path}")
else:
    # Option 2: Define data directly (update paths and data as needed)
    video_data = [{
        
        "filename": video_path,  # Update this to your actual video path
        "text": [
            "Place one slice of bread on a paper plate.",
            "Unwrap one slice of American cheese (or any cheese you like) and place it on top of the bread.",
            "Put the bread with cheese into a toaster oven. If the toaster handle is broken, use the oven only.",
            "Set a short timer and watch closely so the bread doesn't burn.",
            "When the cheese is melted, remove the toast carefully with utensils and place it back onto the plate."
        ],
        "start": [0.0, 5.0, 10.0, 15.0, 20.0],
        "end": [5.0, 10.0, 15.0, 20.0, 25.0]
    }]
    print("Using directly defined video data")

print(f"\nVideo data prepared:")
print(f"  - Number of videos: {len(video_data)}")
print(f"  - First video: {video_data[0]['filename']}")
print(f"  - Number of segments: {len(video_data[0]['text'])}")

# Compute consistency metric
print("Computing temporal consistency metric...")
print("This may take a while depending on video length and number of segments...\n")

results = get_step_faithfulness(
    model=model,
    tokenizer=None,
    video_data=video_data,
    num_negatives=4,
    frame_step=5,  # Sample every 5th frame to avoid redundancy
    device=device,
    return_per_frame=False  # Set to True if you want per-frame distances
)

print("\n" + "="*60)
print("CONSISTENCY METRIC RESULTS")
print("="*60)
print(f"\nOverall Statistics:")
print(f"  Average L2 Distance: {results.get('avg_l2_distance', 0):.4f}")
print(f"  Std L2 Distance: {results.get('std_l2_distance', 0):.4f}")
print(f"  Min L2 Distance: {results.get('min_l2_distance', 0):.4f}")
print(f"  Max L2 Distance: {results.get('max_l2_distance', 0):.4f}")
print(f"  Number of videos processed: {results.get('num_videos', 0)}")

# Display per-segment results if available
if 'per_video_results' in results:
    print(f"\nPer-Video Results:")
    for video_result in results['per_video_results']:
        print(f"\n  Video: {video_result.get('video_path', 'N/A')}")
        print(f"  Number of segments: {video_result.get('num_segments', 0)}")
        print(f"  Video avg L2 distance: {video_result.get('avg_l2_distance', 0):.4f}")
        
        if 'per_segment_results' in video_result:
            print(f"\n  Per-Segment Details:")
            for seg in video_result['per_segment_results']:
                print(f"    Segment {seg.get('segment_idx', 'N/A')}:")
                print(f"      Text: {seg.get('text', 'N/A')[:60]}...")
                print(f"      Time: {seg.get('start_time', 0):.1f}s - {seg.get('end_time', 0):.1f}s")
                print(f"      Avg L2 Distance: {seg.get('avg_l2_distance', 0):.4f}")
                print(f"      Frames sampled: {seg.get('num_frames_sampled', 0)}")
elif 'per_segment_results' in results:
    # Single video case
    print(f"\nPer-Segment Results:")
    for seg in results['per_segment_results']:
        print(f"  Segment {seg.get('segment_idx', 'N/A')}:")
        print(f"    Text: {seg.get('text', 'N/A')[:60]}...")
        print(f"    Time: {seg.get('start_time', 0):.1f}s - {seg.get('end_time', 0):.1f}s")
        print(f"    Avg L2 Distance: {seg.get('avg_l2_distance', 0):.4f}")
        print(f"    Frames sampled: {seg.get('num_frames_sampled', 0)}")

print("\n" + "="*60)
print("Note: Lower L2 distances indicate higher temporal consistency")
print("="*60)
