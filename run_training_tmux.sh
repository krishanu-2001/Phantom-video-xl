#!/bin/bash
# Run training in a tmux session (can detach/reattach)
# Usage: bash run_training_tmux.sh

cd /home/aj38253/vr/Phantom-video-xl

# Create a new tmux session named "training"
tmux new-session -d -s training "
python train_lora_howto100m.py \
        --task s2v-1.3B \
        --ckpt_dir /hdd1/aj/Wan2.1-T2V-1.3B \
        --phantom_ckpt /hdd1/aj/Phantom-Wan-Models/Phantom-Wan-1.3B.pth \
        --data_dir /hdd1/aj/cooking_32 \
        --output_dir ./checkpoints/howto100m_lora_2 \
        --lora_rank 128 \
        --lora_alpha 128 \
        --batch_size 2 \
        --gradient_accumulation_steps 4 \
        --num_epochs 10 \
        --learning_rate 1e-5 \
        --train_size 30 \
        --val_size 2 \
        --wandb_project "my-phantom-training" \
        --wandb_run_name "training_2" \
        --val_steps 50 \
        --gpu 1
"

echo "Training started in tmux session 'training'"
echo "To attach: tmux attach -t training"
echo "To detach: Press Ctrl+B then D"
echo "To list sessions: tmux ls"
echo "To kill session: tmux kill-session -t training"

