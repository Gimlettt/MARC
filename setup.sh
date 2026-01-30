cd src/r1-v
pip install -e ".[dev]"

pip install wandb==0.18.3
pip install tensorboardx
pip install qwen_vl_utils torchvision
pip install flash-attn --no-build-isolation

pip install vllm==0.7.2

pip install nltk
pip install rouge_score
pip install deepspeed
