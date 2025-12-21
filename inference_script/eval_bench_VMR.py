import os
import json
import re
from tqdm import tqdm
import subprocess
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
import torch

from transformers import Qwen2_5_VLForConditionalGeneration, AutoTokenizer, AutoProcessor # 安装后进入到源码transformer里改
import re
from vllm import LLM, SamplingParams
from qwen_vl_utils import process_vision_info
import argparse
import shutil, subprocess

#set the batch size
BSZ = 1
#Set whether to compress or not
COMPRESSION = True


parser = argparse.ArgumentParser(description="Evaluation benchmark")
parser.add_argument('--model_path', type=str, required=True, help="Path to the model")
parser.add_argument('--file_name', type=str, required=True, help="Name of the file")
args = parser.parse_args()

MODEL_PATH = args.model_path
file_name = args.file_name


# Initialize the LLM with transformers
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    attn_implementation="flash_attention_2",
    device_map="auto",
)

processor = AutoProcessor.from_pretrained(MODEL_PATH)
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
tokenizer.padding_side = "left"
processor.tokenizer = tokenizer
# if apply VMR to video
PIPELINE_SH   = "VMR/run_pe_pipeline.sh"


# 1, to run topK change here to reconstruct_video_weighted.py or new.py 
RECONSTR_SH   = "VMR/reconstruct_video.py"

# 1.5 change the dataset name
#for dataset_name in ['mvbench','tempcompass','videomme','videommmu','vsibench','mmvu']:
for dataset_name in ['mvbench']:

    OUTPUT_PATH = f"./src/r1-v/eval_results/eval_{dataset_name}_{file_name}_greedy_output.json"
    PROMPT_PATH = f"./src/r1-v/Evaluation/eval_{dataset_name}.json"
    
    if PROMPT_PATH.endswith('.jsonl'):
        with open(PROMPT_PATH, "r", encoding="utf-8") as f:
            for line in f:
                data.append(json.loads(line))
    elif PROMPT_PATH.endswith('.json'):
        with open(PROMPT_PATH, "r", encoding="utf-8") as f:
            data = json.load(f) ## data is a list of dict
    else:
        raise ValueError("Input file must be .json or .jsonl")

    QUESTION_TEMPLATE = (
        "{Question}\n"
        "Please think about this question as if you were a human pondering deeply. "
        "Engage in an internal dialogue using expressions such as 'let me think', 'wait', 'Hmm', 'oh, I see', 'let's break it down', etc, or other natural language thought expressions "
        "It's encouraged to include self-reflection or verification in the reasoning process. "
        "Provide your detailed reasoning between the <think> and </think> tags, and then give your final answer between the <answer> and </answer> tags."
    )

    TYPE_TEMPLATE = {
        "multiple choice": " Please provide only the single option letter (e.g., A, B, C, D, etc.) within the <answer> </answer> tags.",
        "numerical": " Please provide the numerical value (e.g., 42 or 3.14) within the <answer> </answer> tags.",
        "OCR": " Please transcribe text from the image/video clearly and provide your text answer within the <answer> </answer> tags.",
        "free-form": " Please provide your text answer within the <answer> </answer> tags.",
        "regression": " Please provide the numerical value (e.g., 42 or 3.14) within the <answer> </answer> tags."
    }

    
    
    ##### We apply VMR to each video. This is a long process.
    for sample in data:
        # compute work_dir alongside the original video
        orig = os.path.join(
            os.getcwd(),
            "src", "r1-v",                   
            sample["path"].lstrip("./")
        )
        #print(f"orig: {orig}")
        parent = os.path.dirname(orig)
        #print(f"parent: {parent}")
        stem   = os.path.splitext(os.path.basename(orig))[0]
        #print(f"stem: {stem}")
        work   = os.path.join(parent, stem)
        #print(f"work: {work}")
        
        
        
        os.makedirs(work, exist_ok=True)
        link = os.path.join(work, f"{stem}.mp4")
        if not os.path.exists(link):# put a sym link to the original video to its work folder, so all other file wil be inside the folder
            os.symlink(orig, link)
        
        
        
        # 2 to change to topk reconstruction, change the name of the output video here
        # the name of the new output video after compression
        summary_mp4 = os.path.join(work, f"{stem}_Compressed_top3.mp4")
        
        
        # if there is already this new video, skip this loop
        if os.path.exists(summary_mp4):
            
            print(f" Skipping pipeline: {summary_mp4} already exists.")
            sample["path"] = summary_mp4
            print("video path now is:", sample["path"])
            continue


        # write prompt.txt
        prompt  = sample["problem"]
        if sample["problem_type"] == "multiple choice":
            opts = " ".join(sample["options"])
            prompt += f" Options: {opts}"
        with open(os.path.join(work, "prompt.txt"), "w", encoding="utf-8") as f:
            f.write(prompt)

        # 1) run the PE pipeline (shot-detect, cut, CLIP-search) in work dir:
        video_arg  = f"./{stem}.mp4"
        
        prompt_arg = "./prompt.txt"
        
        print(f"Running PE pipeline with video: {video_arg} and prompt: {prompt_arg}")
        subprocess.run(
            ["bash", PIPELINE_SH, video_arg, prompt_arg],check=True, cwd=work
        )
        
        print("finish segmentation")        

        # reconstruct the summary video
        res_txt    = os.path.join(work, "final_results.txt")
        cut_d      = os.path.join(work, "cut_segments")
        
   
        print("start reconstructing video", link)
        
        # 3  we can specify here the topk number, here we use 1 or 3, if not specify, default is 3
        subprocess.run(
            ["python", RECONSTR_SH,
             "--orig_video", link,
             "--results",    res_txt,
             "--cut_dir",    cut_d,
             "--output",     summary_mp4,
             "--top_n",        "3"], # change to 1 for top1, 3 for top3
            check=True, cwd=work
        )
        print("finish reconstruction")

        # point the evaluator at the new summary
        sample["path"] = summary_mp4

    
    ############ change ends#################
    

    messages = []
    for x in data:
        print(x['path'])
        if x["problem_type"] == 'multiple choice':
            question = x['problem'] + "Options:\n"
            for op in x["options"]:
                question += op + "\n"
        else:
            question = x['problem']

        msg = [{
            "role": "user",
            "content": [
                {
                    "type": x['data_type'],
                    x['data_type']: x['path']
                },
                {
                    "type": "text",
                    "text": QUESTION_TEMPLATE.format(Question=question) + TYPE_TEMPLATE[x['problem_type']]
                }
            ]
        }]
        messages.append(msg)
        

    final_output = []
    start_idx = 0
    # here we need to know if we have a same-name output file, it won't reprocess the same samples
    if os.path.exists(OUTPUT_PATH):
        try:
            with open(OUTPUT_PATH, "r", encoding="utf-8") as f:
                existing = json.load(f)
                final_output = existing.get("results", [])
                start_idx = len(final_output)
                print(f"Resuming from sample index {start_idx}")
        except Exception as e:
            print(f"Error reading existing output file: {e}")


    def extract_think(output_str):
        pattern = r'<think>\s*(.*?)\s*</think>'
        match = re.search(pattern, output_str, re.DOTALL)
        if match:
            return match.group(1).strip()
        return ""

    def extract_answer(text):
        pattern = r'<answer>\s*(.*?)\s*</answer>'
        match = re.search(pattern, text, re.DOTALL)
        if match:
            return match.group(1).strip().rstrip('.') 
        return ""

    def normalize_number(num_str):
        try:
            num_str = num_str.replace(',', '')
            return float(num_str)
        except Exception as e:
            return None
        
    def mean_relative_accuracy(pred, target, start=0.5, end=0.95, interval=0.05):

        if not torch.is_tensor(pred):
            pred = torch.tensor(pred, dtype=torch.float32)
        if not torch.is_tensor(target):
            target = torch.tensor(target, dtype=torch.float32)
        
        epsilon = 1e-8
        rel_error = torch.abs(pred - target) / (torch.abs(target) + epsilon)
        
        thresholds = torch.arange(start, end + interval/2, interval, dtype=torch.float32)
        
        conditions = rel_error < (1 - thresholds)  
        mra = conditions.float().mean()  
        return mra.item()


    def reward_fn(sample, model_output, question_type):
        try:
            output_ans = extract_answer(model_output)
            if output_ans == '':
                output_ans = model_output
            gt_ans = extract_answer(sample.get("solution", ""))
            if question_type == "multiple choice":
                return 1.0 if output_ans.strip() == gt_ans.strip() else 0.0
            elif question_type == "numerical":
                gt_has_decimal = ("." in gt_ans) or ("," in gt_ans)
                out_has_decimal = ("." in output_ans) or ("," in output_ans)
                if gt_has_decimal != out_has_decimal:
                    return 0.0
                gt_number = normalize_number(gt_ans)
                out_number = normalize_number(output_ans)
                if gt_number is None or out_number is None:
                    return 0.0
                return 1.0 if round(gt_number, 2) == round(out_number, 2) else 0.0
            elif question_type == "regression":
                gt_number = normalize_number(gt_ans)
                out_number = normalize_number(output_ans)
                if gt_number is None or out_number is None:
                    return 0.0
                mra = mean_relative_accuracy(out_number, gt_number)
                return mra
            else:
                return 0.0
        except Exception as e:
            return 0.0

    mean_acc = []
    mean_mra = []
    gen_kwargs = dict(
        do_sample=True,
        temperature=0.01,
        top_p=0.001,
        max_new_tokens=1024,
    )
    vid_tok_id = processor.tokenizer.convert_tokens_to_ids("<|video_pad|>")  # replace with your model’s video token if different
    print("vid_tok_id",vid_tok_id )
    total_vid_tokens, n_videos = 0, 0
    for i in tqdm(range(start_idx, len(messages), BSZ), desc="Processing batches"):
        batch_messages = messages[i:i + BSZ]

        prompts = [processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True) for msg in batch_messages]
        

        try:
            image_inputs, video_inputs, video_kwargs = process_vision_info(batch_messages, return_video_kwargs=True)
            batch_output_text = []
            
            image_idx = 0
            video_idx = 0
            for idx, prompt in enumerate(prompts):
                mm_type = batch_messages[idx][0]["content"][0]["type"]

                # pick out exactly one element for images/videos
                if mm_type == "image":
                    this_image = [ image_inputs[idx] ]
                    this_video = []
                else:  # "video"
                    this_image = []
                    this_video = [ video_inputs[idx] ]

                # grab the per-sample kwargs (like fps, nframes, etc)
                this_kw = { k: [ video_kwargs[k][idx] ] for k in video_kwargs }

                inputs = processor(
                    text=[prompt],
                    images=None,
                    videos=this_video,
                    compress = COMPRESSION,
                    padding=True,
                    return_tensors="pt",
                    **this_kw,
                ).to("cuda")
                total_vid_tokens += int((inputs["input_ids"] == vid_tok_id).sum())
                print("for this video the video token num is",int((inputs["input_ids"] == vid_tok_id).sum()))
                n_videos += 1

                with torch.no_grad():
                    generated_ids = model.generate(compress = COMPRESSION,**inputs, **gen_kwargs)

                # strip off the prompt tokens and decode the tail
                trimmed = generated_ids[0, inputs.input_ids.shape[-1] :]
                out = processor.decode(
                    trimmed,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
                batch_output_text.append(out)

                torch.cuda.empty_cache()

            
            
        except Exception as e:
            print('error:', data[i]['path'])
            print('Exception:', e)
            batch_output_text = ['<answer>error</answer>'] * BSZ
            

        for j, (sample, model_output) in enumerate(zip(data[i:i+BSZ], batch_output_text), start=i):
            think_chain = extract_think(model_output)
            final_ans = extract_answer(model_output)
            if final_ans == "":
                final_ans = model_output
            sample["output"] = model_output
            sample["prediction"] = final_ans
            q_type = sample.get("problem_type", "")
            sample["reward"] = reward_fn(sample, model_output, q_type)
            sample['correct'] = True if sample["reward"]==1.0 else False
            if sample['problem_type'] != 'regression':
                mean_acc.append(sample["reward"])
            else:
                mean_mra.append(sample["reward"])
            if think_chain:
                sample["process"] = f"<think>{think_chain}</think>"
            final_output.append(sample)
        

        try:
            with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
                json.dump({"results": final_output}, f, indent=2, ensure_ascii=False)
            print(f"Processed batch {(i - start_idx)//BSZ + 1}, saved {len(final_output)} samples.")
        except Exception as e:
            print(f"Error writing to output file: {e}")
    avg_video_tokens = (total_vid_tokens / n_videos) if n_videos else 0.0
    final_acc={'mean_acc': 0.0, 'mean_mra': 0.0}
    final_acc['mean_acc'] = torch.tensor(mean_acc).mean().item()
    if mean_mra != []:
        final_acc['mean_mra'] = torch.tensor(mean_mra).mean().item()
    
    try:
        with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "results": final_output,
                    "final_acc": [final_acc],
                    "video_token_stats": {
                        "total_video_tokens": total_vid_tokens,
                        "n_videos": n_videos,
                        "avg_video_tokens": avg_video_tokens,
                    },
                },
                f,
                indent=2,
                ensure_ascii=False,
            )
        print(f"Final accuracy saved to {OUTPUT_PATH}")
    except Exception as e:
        print(f"Error writing final accuracy to output file: {e}")
    
    print(f"Results saved to {OUTPUT_PATH}")
