import os
import torch
from vllm import LLM, SamplingParams
from qwen_vl_utils import process_vision_info
from transformers import Qwen2_5_VLForConditionalGeneration, AutoTokenizer, AutoProcessor # 安装后进入到源码transformer里改
import re
import time

def cuda_sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()

COMPRESSION = True

# Set model path
model_path = "Qwen/Qwen2.5-VL-3B-Instruct"

# Set video path and question
video_path = "src/r1-v/Evaluation/VideoMME/-c8eATXUui8/-c8eATXUui8.mp4"
question = "Assume that 2.24 liters of gas fully participates in the reaction shown in the video under the standard temperature and pressure condition, how many grams of precipitate are produced approximately?"
options = [
            "A. 10.0",
            "B. 5.0",
            "C. 12.0",
            "D. 15.0",
            "E. 20.0"
        ]


question = question + "Options:\n"
for op in options:
    question += op + "\n"

# Initialize the LLM with transformers
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    attn_implementation="flash_attention_2",
    device_map="auto",
)


# Load processor and tokenizer
processor = AutoProcessor.from_pretrained(model_path)
tokenizer = AutoTokenizer.from_pretrained(model_path)
tokenizer.padding_side = "left"
processor.tokenizer = tokenizer
# Prompt template for output to full max output token

# Prompt template for COT
QUESTION_TEMPLATE = (
    "{Question}\n"
    "Please think about this question as if you were a human pondering deeply."
    "It's encouraged to include self-reflection or verification in the reasoning process."
    "Engage in an internal dialogue using expressions such as 'let me think', 'wait', 'Hmm', 'oh, I see', 'let's break it down', etc, or other natural language thought expressions "
    "It's encouraged to include self-reflection or verification in the reasoning process. "
    "Only Generate the answer"
    )

    
messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "video",
                "video": video_path,
            },
            {
                "type": "text",
                "text": QUESTION_TEMPLATE.format(Question=question)
            },
        ],
    }
]

prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)# turn the above message to the format of ChatML, which is 
#recognizable for later tokenization, with symbol for inserting images and videos
t_total_start = time.perf_counter()
# Process video input to tensor
image_inputs, video_inputs, video_kwargs = process_vision_info(messages, return_video_kwargs=True)


inputs = processor(
    text=[prompt],
    images=image_inputs,
    videos=video_inputs,
    compress = COMPRESSION,
    padding=True,
    return_tensors="pt",
    **video_kwargs,
).to("cuda")

# --- model generate ---
cuda_sync()
t_model_start = time.perf_counter()


gen_kwargs = dict(
    do_sample=True,
    temperature=0.01,
    top_p=0.001,
    max_new_tokens=512,
)

# Inference
generated_ids = model.generate(compress = COMPRESSION,**inputs, **gen_kwargs)

cuda_sync()
t_model = time.perf_counter() - t_model_start   # Model Generation Latency


generated_ids_trimmed = [
    out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
]
outputs = processor.batch_decode(
    generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
)
cuda_sync()
t_total = time.perf_counter() - t_total_start   # Total Latency

peak_mem_gb = torch.cuda.max_memory_allocated() / (1024**3)

output_text = outputs[0]  

# pull out only what's between <answer>...</answer>
m = re.search(r"<answer>(.*?)</answer>", output_text, re.S)
final_answer = m.group(1).strip() if m else output_text.strip()
print(final_answer)
print(f"Total Latency: {t_total:.2f} s")
print(f"Model Generation Latency: {t_model:.2f} s")
print(f"Peak Memory: {peak_mem_gb:.2f} GB")

