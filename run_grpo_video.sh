set -x
export DEBUG_MODE="true" # Enable Debug if you want to see the rollout of model during RL
export LOG_PATH="./src/r1-v/debuglog/debug_log_GRPO.txt"

# For resume training:  --resume_from_checkpoint Model_Path \

# save_only_model is true saves only the weights, but we cannot resume

#with --gradient_accumulation_steps 4,  model sees 4× as many samples per weight update compared to gradient_accumulation_steps=1(effective batch),so we still get the effect of an 4-sample batch without needing the memory for all 4 at once.

#per_device_train_batch_size 设计成1， 不然可能会有问题，因为一个video进modeling就要重复G 遍



CUDA_VISIBLE_DEVICES=1,2,3,4 torchrun --nproc_per_node="4" \
    --nnodes="1" \
    --node_rank="0" \
    --master_addr="127.0.0.1" \
    --master_port="12365" \
    grpo.py \
    --output_dir "./src/r1-v/traininglog/Qwen2.5-VL-3B-GRPO-test" \
    --model_name_or_path 'Qwen/Qwen2.5-VL-3B-Instruct' \
    --dataset_name "./src/r1-v/Video-R1-data/Video-R1-RL-5k.json" \
    --deepspeed ./src/r1-v/local_scripts/zero3.json \
    --max_prompt_length 16384 \
    --max_completion_length 768 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 4 \
    --learning_rate 1e-6 \
    --lr_scheduler_type "cosine" \
    --weight_decay 0.01 \
    --bf16 \
    --logging_steps 1 \
    --gradient_checkpointing true \
    --temporal false \
    --len_control true \
    --attn_implementation flash_attention_2 \
    --num_train_epochs 1 \
    --run_name Qwen2.5-VL-3B-Video-GRPO-test \
    --save_steps 100 \
    --beta 0.04 \
    --max_grad_norm 5 \
    --save_only_model false \
    --num_generations 4





