#!/bin/bash
# Run training with nohup (survives logout)
# Usage: bash run_training_nohup.sh

cd /home/aj38253/vr/Phantom-video-xl

# Single GPU
nohup python train_lora_howto100m.py \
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
        --wandb_run_name "training_2" \
        --val_steps 50 \
        --gpu 1
    > training.log 2>&1 &

echo "Training started in background. PID: $!"
echo "Logs are being written to: training.log"
echo "To monitor: tail -f training.log"
echo "To check if running: ps aux | grep train_lora_howto100m"

