
model_paths=(
    "src/marc/traininglog/Qwen2.5-VL-3B-GRPO-ratio8"
)

file_names=(
    "compress_3b_8"
)

export DECORD_EOF_RETRY_MAX=40960
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

for i in "${!model_paths[@]}"; do
    model="${model_paths[$i]}"
    file_name="${file_names[$i]}"
    CUDA_VISIBLE_DEVICES=2 python eval_bench.py --model_path "$model" --file_name "$file_name"
done

#notion
#make sure the COMPRESSION flag in eval_bench.py is set to "True" or "False" based on your need

#Some useful path for other models, note that the modeling_qwen and processing file also need to change correspondingly
#OpenGVLab/InternVL3_5-4B-instruct
#Qwen/Qwen2.5-VL-3B-Instruct           
#google/gemma-3-4b-it              
#eval_internvl.py      
#eval_videocommander.py       
#eval_gemma.py