#!/usr/bin/env python3
"""
Batch generation script for generating videos from data2.json prompts.
Loads models once and generates videos for all prompts in the dataset.
"""

import json
import os
import sys
import argparse
import glob
from pathlib import Path

# Add the current directory to path to import generate
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from generate import _parse_args, generate

def main():
    parser = argparse.ArgumentParser(description="Batch generate videos from data2.json")
    parser.add_argument(
        "--data_file",
        type=str,
        default="/home/aj38253/vr/data2.json",
        help="Path to the JSON file containing prompts"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/hdd1/aj/baseline_videos",
        help="Output directory for generated videos"
    )
    parser.add_argument(
        "--videos_dir",
        type=str,
        default="/hdd1/aj38253/vr/videos",
        help="Directory containing source video files (MP4) to check against"
    )
    parser.add_argument(
        "--slices_base_dir",
        type=str,
        default="/hdd1/aj38253/vr/videos",
        help="Base directory for video slices containing reference images"
    )
    parser.add_argument(
        "--use_summary",
        action="store_true",
        default=False,
        help="Use summary instead of step captions for generation"
    )
    parser.add_argument(
        "--max_videos_per_id",
        type=int,
        default=None,
        help="Maximum number of videos to generate per video ID (for testing)"
    )
    # Add all arguments from generate.py
    parser.add_argument("--task", type=str, default="s2v-1.3B", help="Task type")
    parser.add_argument("--size", type=str, default="832*480", help="Video size")
    parser.add_argument("--frame_num", type=int, default=None, help="Number of frames")
    parser.add_argument("--sample_fps", type=int, default=None, help="FPS")
    parser.add_argument("--ckpt_dir", type=str, default="/hdd1/aj/Wan2.1-T2V-1.3B", help="Checkpoint directory")
    parser.add_argument("--phantom_ckpt", type=str, default="/hdd1/aj/Phantom-Wan-Models/Phantom-Wan-1.3B.pth", help="Phantom checkpoint (for s2v)")
    parser.add_argument("--offload_model", type=str, default=None, help="Offload model")
    parser.add_argument("--ulysses_size", type=int, default=1, help="Ulysses size")
    parser.add_argument("--ring_size", type=int, default=1, help="Ring size")
    parser.add_argument("--t5_fsdp", action="store_true", default=False, help="T5 FSDP")
    parser.add_argument("--t5_cpu", action="store_true", default=False, help="T5 CPU")
    parser.add_argument("--dit_fsdp", action="store_true", default=False, help="DiT FSDP")
    parser.add_argument("--sample_solver", type=str, default='unipc', help="Sample solver")
    parser.add_argument("--sample_steps", type=int, default=None, help="Sampling steps")
    parser.add_argument("--sample_shift", type=float, default=None, help="Sample shift")
    parser.add_argument("--sample_guide_scale", type=float, default=5.0, help="Guide scale")
    parser.add_argument("--sample_guide_scale_img", type=float, default=5.0, help="Guide scale for images")
    parser.add_argument("--sample_guide_scale_text", type=float, default=7.5, help="Guide scale for text")
    parser.add_argument("--base_seed", type=int, default=-42, help="Base seed")
    parser.add_argument("--use_prompt_extend", action="store_true", default=False, help="Use prompt extend")
    parser.add_argument("--prompt_extend_method", type=str, default="local_qwen", help="Prompt extend method")
    parser.add_argument("--prompt_extend_model", type=str, default=None, help="Prompt extend model")
    parser.add_argument("--prompt_extend_target_lang", type=str, default="ch", help="Prompt extend target lang")
    parser.add_argument("--ref_image", type=str, default=None, help="Reference image(s) for s2v tasks (comma-separated paths)")
    
    args = parser.parse_args()
    
    # Load the JSON data
    print(f"Loading data from {args.data_file}...")
    with open(args.data_file, 'r') as f:
        data = json.load(f)
    
    print(f"Found {len(data)} video IDs")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}")
    
    # Create a namespace object for generate() function
    class Args:
        pass
    
    generate_args = Args()
    # Copy all generate.py arguments
    for key in ['task', 'size', 'frame_num', 'sample_fps', 'ckpt_dir', 'phantom_ckpt',
                'offload_model', 'ulysses_size', 'ring_size', 't5_fsdp', 't5_cpu', 'dit_fsdp',
                'sample_solver', 'sample_steps', 'sample_shift', 'sample_guide_scale',
                'sample_guide_scale_img', 'sample_guide_scale_text',
                'base_seed', 'use_prompt_extend', 'prompt_extend_method', 
                'prompt_extend_model', 'prompt_extend_target_lang', 'ref_image', 'image']:
        setattr(generate_args, key, getattr(args, key, None))
    
    # Set defaults for missing required fields
    if not hasattr(generate_args, 'sample_guide_scale_img'):
        generate_args.sample_guide_scale_img = 5.0
    if not hasattr(generate_args, 'sample_guide_scale_text'):
        generate_args.sample_guide_scale_text = 7.5
    
    # Validate args (we'll use _parse_args validation logic)
    from generate import _validate_args, WAN_CONFIGS
    # Set a dummy phantom_ckpt for non-s2v tasks if not provided (validation requires it)
    if "s2v" not in generate_args.task and generate_args.phantom_ckpt is None:
        generate_args.phantom_ckpt = "dummy"  # Won't be used for non-s2v tasks
    
    # For s2v tasks, ref_image will be found automatically from slice directories
    # No need to check here - we'll find it per video_id
    
    try:
        _validate_args(generate_args)
    except AssertionError as e:
        print(f"Error validating args: {e}")
        print("Please provide required arguments (--ckpt_dir, etc.)")
        sys.exit(1)
    
    # Load models once
    print("\n" + "="*50)
    print("Loading models (this may take a while)...")
    print("="*50)
    
    # For s2v tasks, we need ref_image even for initial pipeline loading
    # Find a sample ref_image from the first video_id to use for pipeline loading
    if "s2v" in generate_args.task:
        # Try to find a sample ref_image from the data
        sample_ref_image = None
        slices_base_dir = Path(args.slices_base_dir)
        
        if not slices_base_dir.exists():
            print(f"WARNING: Slices base directory does not exist: {slices_base_dir}")
            print("Will try to find reference images per video_id during processing.")
            print("If no reference images are found, those video_ids will be skipped.")
            # For pipeline loading, we can use a dummy ref_image if provided via command line
            if generate_args.ref_image is None:
                print("\nERROR: For s2v tasks, you need to either:")
                print(f"  1. Ensure slice directories exist in: {slices_base_dir}")
                print(f"     Format: {slices_base_dir}/{{video_id}}_slices/slice_*/*.png")
                print("  2. Or provide a sample --ref_image for pipeline loading")
                print("     (Reference images will still be found per video_id during processing)")
                sys.exit(1)
            else:
                sample_ref_image = generate_args.ref_image
                print(f"Using provided ref_image for pipeline loading: {sample_ref_image}")
        else:
            # Find the first video_id that has reference images
            print(f"Searching for reference images in: {slices_base_dir}")
            checked = 0
            max_check = min(100, len(data))  # Check up to 100 video_ids
            
            for video_id in list(data.keys())[:max_check]:
                checked += 1
                slices_dir = slices_base_dir / f"{video_id}_slices"
                if slices_dir.exists():
                    slice_dirs = sorted(slices_dir.glob("slice_*"))
                    for slice_dir in slice_dirs:
                        if slice_dir.is_dir():
                            png_files = sorted(slice_dir.glob("*.png"))
                            if png_files:
                                sample_ref_image = str(png_files[0])
                                print(f"Found sample ref_image from {video_id} for pipeline loading: {sample_ref_image}")
                                break
                    if sample_ref_image:
                        break
            
            if sample_ref_image is None:
                print(f"WARNING: Could not find reference images in first {checked} video_ids")
                print(f"Checked directory structure: {slices_base_dir}/{{video_id}}_slices/slice_*/*.png")
                # Try to use provided ref_image or sample_ref_image if available
                if args.sample_ref_image is not None:
                    sample_ref_image = args.sample_ref_image
                    print(f"Using provided --sample_ref_image for pipeline loading: {sample_ref_image}")
                elif generate_args.ref_image is not None:
                    sample_ref_image = generate_args.ref_image
                    print(f"Using provided --ref_image for pipeline loading: {sample_ref_image}")
                else:
                    print("\nERROR: Could not find any reference images for pipeline loading")
                    print(f"Please ensure slice directories exist in: {slices_base_dir}")
                    print("Format: {slices_base_dir}/{video_id}_slices/slice_*/*.png")
                    print("Or provide a sample reference image using --sample_ref_image")
                    sys.exit(1)
        
        # Set a dummy prompt and save_file for pipeline loading
        # The video will be generated but we'll ignore it
        original_prompt = getattr(generate_args, 'prompt', None)
        original_save_file = getattr(generate_args, 'save_file', None)
        original_ref_image = getattr(generate_args, 'ref_image', None)
        generate_args.prompt = "dummy prompt for pipeline loading"
        generate_args.save_file = "/tmp/dummy_pipeline_load.mp4"  # Temporary file, will be overwritten
        generate_args.ref_image = sample_ref_image
    
    pipeline = generate(generate_args)
    
    # Restore original values
    if "s2v" in generate_args.task:
        if original_prompt is not None:
            generate_args.prompt = original_prompt
        if original_save_file is not None:
            generate_args.save_file = original_save_file
        if original_ref_image is not None:
            generate_args.ref_image = original_ref_image
        # ref_image will be set per video_id in the loop
    
    if pipeline is None:
        print("ERROR: Failed to load pipeline. Exiting.")
        sys.exit(1)
    
    print("\n" + "="*50)
    print("Models loaded successfully! Starting batch generation...")
    print("="*50 + "\n")
    
    # Check videos directory
    videos_dir = Path(args.videos_dir)
    if not videos_dir.exists():
        print(f"WARNING: Videos directory does not exist: {videos_dir}")
        print("Will skip video ID existence check.")
        check_videos = False
    else:
        print(f"Checking for source videos in: {videos_dir}")
        check_videos = True
    
    # Check slices base directory
    slices_base_dir = Path(args.slices_base_dir)
    if not slices_base_dir.exists():
        print(f"WARNING: Slices base directory does not exist: {slices_base_dir}")
        print("Will skip reference image lookup for s2v tasks.")
        check_slices = False
    else:
        print(f"Looking for reference images in: {slices_base_dir}")
        check_slices = True
    
    # Process each video ID
    total_generated = 0
    total_skipped = 0
    total_no_source_video = 0
    total_no_ref_images = 0
    
    for video_id, video_data in data.items():
        # Check if source video exists
        if check_videos:
            source_video = videos_dir / f"{video_id}.mp4"
            if not source_video.exists():
                print(f"Skipping {video_id}: Source video not found ({source_video})")
                total_no_source_video += 1
                continue
        
        # For s2v tasks, find reference images from slice directories
        if "s2v" in generate_args.task and check_slices:
            slices_dir = slices_base_dir / f"{video_id}_slices"
            if not slices_dir.exists():
                print(f"Skipping {video_id}: Slices directory not found ({slices_dir})")
                total_no_ref_images += 1
                continue
            
            # Find all slice_* subdirectories
            slice_dirs = sorted(slices_dir.glob("slice_*"))
            if not slice_dirs:
                print(f"Skipping {video_id}: No slice_* directories found in {slices_dir}")
                total_no_ref_images += 1
                continue
            
            # Collect all .png files from all slice directories
            ref_image_paths = []
            for slice_dir in slice_dirs:
                if slice_dir.is_dir():
                    png_files = sorted(slice_dir.glob("*.png"))
                    ref_image_paths.extend([str(p) for p in png_files])
            
            if not ref_image_paths:
                print(f"Skipping {video_id}: No .png reference images found in slice directories")
                total_no_ref_images += 1
                continue
            
            # Set ref_image as comma-separated paths
            generate_args.ref_image = ",".join(ref_image_paths)
            print(f"Found {len(ref_image_paths)} reference images for {video_id}")
        
        video_dir = output_dir / video_id
        video_dir.mkdir(parents=True, exist_ok=True)
        
        # Determine what prompts to use
        if args.use_summary:
            prompts = [video_data.get('summary', '')] if video_data.get('summary') else []
        else:
            # Use step captions
            steps = video_data.get('steps', [])
            prompts = [step.get('text', '').strip() for step in steps if step.get('text', '').strip()]
        
        if not prompts:
            print(f"Skipping {video_id}: No prompts found")
            total_skipped += 1
            continue
        
        # Limit number of videos if specified
        if args.max_videos_per_id:
            prompts = prompts[:args.max_videos_per_id]
        
        print(f"\nProcessing {video_id}: {len(prompts)} prompts")
        
        # Generate video for each prompt
        for idx, prompt in enumerate(prompts):
            if not prompt:
                continue
            
            output_file = video_dir / f"video_{idx}.mp4"
            
            # Skip if already exists
            if output_file.exists():
                print(f"  Skipping video_{idx}.mp4 (already exists)")
                total_skipped += 1
                continue
            
            print(f"  Generating video_{idx}.mp4: {prompt[:60]}...")
            
            # Set up args for this generation
            generate_args.prompt = prompt
            generate_args.save_file = str(output_file)
            generate_args.base_seed = args.base_seed if args.base_seed >= 0 else -1
            
            try:
                # Generate using the pre-loaded pipeline
                generate(generate_args, pipeline=pipeline)
                total_generated += 1
                print(f"  ✓ Saved: {output_file}")
            except Exception as e:
                print(f"  ✗ Error generating video_{idx}.mp4: {e}")
                import traceback
                traceback.print_exc()
                continue
    
    print("\n" + "="*50)
    print(f"Batch generation complete!")
    print(f"  Total generated: {total_generated}")
    print(f"  Total skipped (already exists): {total_skipped}")
    if check_videos:
        print(f"  Total skipped (no source video): {total_no_source_video}")
    if "s2v" in generate_args.task and check_slices:
        print(f"  Total skipped (no reference images): {total_no_ref_images}")
    print("="*50)

if __name__ == "__main__":
    main()

# Example usage:
# python generate_batch.py --ckpt_dir /path/to/checkpoints --task t2v-1.3B
#
# For testing with limited videos:
# python generate_batch.py --ckpt_dir /path/to/checkpoints --task t2v-1.3B --max_videos_per_id 5
#
# To use summary instead of step captions:
# python generate_batch.py --ckpt_dir /path/to/checkpoints --task t2v-1.3B --use_summary


