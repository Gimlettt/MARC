

export DEBUG_MODE="true" # Enable Debug if you want to see the rollout of model during RL
export LOG_PATH="/mnt/nas/zhuorui/Video-R1/src/r1-v/debuglog/debug_log_SFT.txt"

# 1 set log path
# 2 set output dir
# 3 set run name for wandb
# 4 change visible GPU and change nproc_per_node

# I have also remove flash attention





CUDA_VISIBLE_DEVICES=5,6 torchrun --nproc_per_node="2" \
    --nnodes="1" \
    --node_rank="0" \
    --master_addr="127.0.0.1" \
    --master_port="12349" \
    /mnt/nas/zhuorui/Video-R1/sft_video.py \
    --output_dir "/mnt/nas/zhuorui/Video-R1/src/r1-v/traininglog/Qwen2.5-VL-3B-cot-sft" \
    --model_name_or_path "Qwen/Qwen2.5-VL-3B-Instruct" \
    --dataset_name "/mnt/nas/zhuorui/Video-R1/src/r1-v/Video-R1-data/Video-R1-SFT-10k_test.json" \
    --deepspeed "/mnt/nas/zhuorui/Video-R1/src/r1-v/local_scripts/zero2.json" \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 2 \
    --learning_rate 1e-6 \
    --logging_steps 1 \
    --bf16 \
    --report_to wandb \
    --gradient_checkpointing true \
    --num_train_epochs 1 \
    --run_name Qwen2.5-VL-7B-Video-cot-sft \
    --save_steps 1000 \
    --max_grad_norm 5 \
    --save_only_model true 