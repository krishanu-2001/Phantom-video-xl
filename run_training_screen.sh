#!/bin/bash
# Run training in a screen session (can detach/reattach)
# Usage: bash run_training_screen.sh

cd /home/aj38253/vr/Phantom-video-xl

# Create a new screen session named "training"
screen -dmS training bash -c "
python train_lora_howto100m.py \
    --task s2v-1.3B \
    --ckpt_dir /hdd1/aj/Wan2.1-T2V-1.3B \
    --phantom_ckpt /hdd1/aj/Phantom-Wan-Models/Phantom-Wan-1.3B.pth \
    --data_dir /hdd1/aj/cooking_32 \
    --output_dir ./checkpoints/howto100m_lora \
    --lora_rank 16 \
    --batch_size 2 \
    --gradient_accumulation_steps 8 \
    --num_epochs 10 \
    --learning_rate 1e-4 \
    --train_size 30 \
    --val_size 2 \
    --val_steps 500 \
    --save_top_k 3 \
    --wandb_project \"my-phantom-training\" \
    --wandb_run_name \"initial-training\"
"

echo "Training started in screen session 'training'"
echo "To attach: screen -r training"
echo "To detach: Press Ctrl+A then D"
echo "To list sessions: screen -ls"
echo "To kill session: screen -X -S training quit"

