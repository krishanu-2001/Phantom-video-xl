# Training Guide for Phantom LoRA Fine-tuning

## Prerequisites

1. **Install dependencies:**
   ```bash
   # Install video reading backend (choose one):
   pip install decord    # Recommended: faster and doesn't require PyAV
   # OR
   pip install av        # Alternative: PyAV for torchvision video reading
   
   # For HuggingFace dataset support:
   pip install datasets
   ```
   
   **Important**: You need at least one video reading backend:
   - **decord** (recommended): Faster and easier to install
   - **PyAV** (av package): Required if using torchvision for video reading

2. **Download required checkpoints:**
   - Wan2.1 checkpoint directory (e.g., `./Wan2.1-T2V-1.3B`)
   - Phantom checkpoint file (e.g., `./Phantom-Wan-Models/Phantom-Wan-1.3B.pth`)

## Option 1: Using HuggingFace Dataset (Phantom-data-Koala36M)

### Step 1: Download Videos
First, you need to download the actual video files. The dataset metadata will be loaded automatically from HuggingFace, but videos must be downloaded locally.

```bash
# Create directory for videos
mkdir -p ./phantom_data_cache/videos

# Download videos (you'll need to implement this based on the dataset documentation)
# Videos should be named as {vid}.mp4 where {vid} is the identifier from the dataset
```

### Step 2: Run Training
```bash
python train_cooking_lora.py \
    --task s2v-1.3B \
    --ckpt_dir ./Wan2.1-T2V-1.3B \
    --phantom_ckpt ./Phantom-Wan-Models/Phantom-Wan-1.3B.pth \
    --data_dir ./phantom_data_cache \
    --use_huggingface \
    --output_dir ./checkpoints/cooking_lora \
    --lora_rank 16 \
    --batch_size 1 \
    --num_epochs 10 \
    --learning_rate 1e-4
```

### Optional: Test with limited samples
```bash
python train_cooking_lora.py \
    --task s2v-1.3B \
    --ckpt_dir ./Wan2.1-T2V-1.3B \
    --phantom_ckpt ./Phantom-Wan-Models/Phantom-Wan-1.3B.pth \
    --data_dir ./phantom_data_cache \
    --use_huggingface \
    --max_samples 10 \
    --output_dir ./checkpoints/cooking_lora_test \
    --num_epochs 2
```

## Option 2: Using Local Dataset

### Step 1: Prepare Your Dataset
Create the following directory structure:
```
cooking_dataset/
├── videos/
│   ├── video_001.mp4
│   ├── video_002.mp4
│   └── ...
└── captions.json  # Optional: {"video_001.mp4": "Step 1: ... Step 2: ..."}
```

If you don't have `captions.json`, the script will use filenames as captions.

### Step 2: Run Training
```bash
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
```

## Command-Line Arguments

### Required Arguments:
- `--ckpt_dir`: Path to Wan2.1 checkpoint directory
- `--phantom_ckpt`: Path to Phantom checkpoint file (.pth)
- `--data_dir`: Dataset directory (local) or video cache directory (HuggingFace)

### Optional Arguments:

**Model:**
- `--task`: Task type (default: `s2v-1.3B`)
  - Options: `s2v-1.3B`, `t2v-1.3B`, `t2v-14B`, `t2i-14B`, `i2v-14B`

**Data:**
- `--use_huggingface`: Enable HuggingFace dataset loading
- `--huggingface_dataset`: HuggingFace dataset name (default: `ZhuoweiChen/Phantom-data-Koala36M`)
- `--split`: Dataset split (default: `train`)
- `--max_samples`: Limit number of samples for testing
- `--batch_size`: Batch size (default: 1)
- `--num_workers`: DataLoader workers (default: 0)
- `--frame_num`: Number of frames (default: 81)
- `--size`: Video size as WIDTH*HEIGHT (default: `832*480`)

**Training:**
- `--num_epochs`: Number of epochs (default: 10)
- `--learning_rate`: Learning rate (default: 1e-4)
- `--lora_rank`: LoRA rank (default: 16)
- `--lora_alpha`: LoRA alpha (default: 32.0)

**Output:**
- `--output_dir`: Output directory for checkpoints (default: `./checkpoints/cooking_lora`)
- `--save_every`: Save checkpoint every N epochs (default: 5)

## Example: Full Command with All Options

```bash
python train_cooking_lora.py \
    --task s2v-1.3B \
    --ckpt_dir ./Wan2.1-T2V-1.3B \
    --phantom_ckpt ./Phantom-Wan-Models/Phantom-Wan-1.3B.pth \
    --data_dir ./phantom_data_cache \
    --use_huggingface \
    --huggingface_dataset ZhuoweiChen/Phantom-data-Koala36M \
    --split train \
    --max_samples 100 \
    --batch_size 1 \
    --num_workers 4 \
    --frame_num 81 \
    --size 832*480 \
    --num_epochs 10 \
    --learning_rate 1e-4 \
    --lora_rank 16 \
    --lora_alpha 32.0 \
    --output_dir ./checkpoints/cooking_lora \
    --save_every 5
```

## Output

Checkpoints will be saved to `--output_dir` as:
- `cooking_lora_epoch_5.pth`
- `cooking_lora_epoch_10.pth`
- etc.

## Troubleshooting

1. **"No videos found in dataset"**: 
   - Check that videos exist in `data_dir/videos/`
   - For HuggingFace: Ensure videos are named correctly (using `vid` from dataset)

2. **"HuggingFace datasets library not available"**:
   ```bash
   pip install datasets
   ```

3. **"PyAV is required for torchvision video reading"** or **"No video reading backend available"**:
   ```bash
   # Install decord (recommended):
   pip install decord
   
   # OR install PyAV for torchvision:
   pip install av
   ```
   
   **Note**: If you see "PyAV is not installed" error, it means torchvision is available but PyAV is missing. Install either decord or PyAV.

4. **CUDA out of memory**:
   - Reduce `--batch_size` to 1
   - Reduce `--frame_num` if possible
   - Use smaller video size with `--size`

