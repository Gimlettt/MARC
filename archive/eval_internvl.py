import os
import json
import re
from tqdm import tqdm
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
import torch
import argparse
import math
import numpy as np
import torchvision.transforms as T
from decord import VideoReader, cpu
from PIL import Image
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer,AutoConfig



BSZ = 1

parser = argparse.ArgumentParser(description="Evaluation benchmark")
parser.add_argument('--model_path', type=str, required=True, help="Path to the model")
parser.add_argument('--file_name', type=str, required=True, help="Name of the file")
args = parser.parse_args()

MODEL_PATH = args.model_path
file_name = args.file_name

print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
print("torch sees {} GPUs".format(torch.cuda.device_count()))
print("Current CUDA device (logical):", torch.cuda.current_device())
print("Physical device name:", torch.cuda.get_device_name(torch.cuda.current_device()))


cfg = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
cfg.force_image_size = 308

model = AutoModel.from_pretrained(
    MODEL_PATH,
    config=cfg,
    torch_dtype=torch.bfloat16,
    load_in_8bit=False,
    low_cpu_mem_usage=True,
    use_flash_attn=True,
    trust_remote_code=True,  # REQUIRED for InternVL3
    device_map="auto"
).eval()

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH, 
    trust_remote_code=True,  # REQUIRED for InternVL3
    use_fast=False
)
tokenizer.padding_side = "left"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

def build_transform(input_size):
    """
    === DETAILED PREPROCESSING STEP 1: BASIC TRANSFORMS ===
    
    QWEN2.5-VL: AutoProcessor handles all image preprocessing automatically
    INTERNVL3: We manually define transforms (resize, normalize, etc.)
    
    What each transform does:
    1. T.Lambda(convert RGB): Ensures image is in RGB format (not RGBA, grayscale, etc.)
    2. T.Resize: Resizes to input_size x input_size (usually 448x448)
       - Uses BICUBIC interpolation (smoother than nearest neighbor)
    3. T.ToTensor: Converts PIL Image (0-255) to torch tensor (0.0-1.0)
       - Also changes format from HWC to CHW (channels first)
    4. T.Normalize: Normalizes using ImageNet statistics
       - Subtracts mean, divides by std for each channel
       - This is CRITICAL - model was trained with these exact normalization values
    
    Final output: tensor of shape [3, 448, 448] with values roughly in [-2, 2] range
    """
    MEAN, STD = IMAGENET_MEAN, IMAGENET_STD
    transform = T.Compose([
        T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),  # Ensure RGB
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),  # Resize to 448x448
        T.ToTensor(),  # PIL Image -> torch.Tensor, [0,255] -> [0,1], HWC -> CHW
        T.Normalize(mean=MEAN, std=STD)  # ImageNet normalization: (x - mean) / std
    ])
    return transform

def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    """
    === DETAILED PREPROCESSING STEP 2: ASPECT RATIO MATCHING ===
    
    This function finds the best grid layout to preserve the original image aspect ratio.

    """
    best_ratio_diff = float('inf')
    best_ratio = (1, 1)
    area = width * height
    
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]  # Grid aspect ratio
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)  # How close?
        
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            # Tiebreaker: choose higher resolution for large images
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    
    return best_ratio

def dynamic_preprocess(image, min_num=1, max_num=12, image_size=308, use_thumbnail=False):
    """
    === DETAILED PREPROCESSING STEP 3: DYNAMIC TILING ===
    with min_num and max_num both being 1, we effectively do not use tiling, which is similar to Qwen2.5-VL's patch embedding
    QWEN2.5-VL vs INTERNVL3 approach:
    
    QWEN2.5-VL:
    - Patches: 14x14 = 196 small patches per image
    - Fixed grid, loses aspect ratio
    - Automatic via ViT patch embedding
    
    INTERNVL3:
    - Tiles: Up to 12 large tiles (448x448 each)
    - Variable grid preserves aspect ratio  
    - Manual preprocessing
    
    STEP-BY-STEP EXAMPLE:
    Input: 1920x1080 video frame
    
    Step 1: Calculate original aspect ratio = 1920/1080 = 1.78
    
    Step 2: Generate possible tile grids
    min_num=1, max_num=12 means we try grids from 1 tile to 12 tiles:
    (1,1), (1,2), (2,1), (1,3), (3,1), (2,2), (1,4), (4,1), (2,3), (3,2), etc.
    
    Step 3: Find closest aspect ratio
    - (3,2) grid has aspect ratio 3/2 = 1.5
    - (4,2) grid has aspect ratio 4/2 = 2.0
    - Since |1.78-1.5| < |1.78-2.0|, choose (3,2)
    
    This means: 3 tiles horizontally, 2 tiles vertically = 6 tiles total
    """
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height
    
    #print(f"DEBUG: Original image size: {orig_width}x{orig_height}, aspect ratio: {aspect_ratio:.2f}")

    # Generate all possible grid combinations
    # Example: min_num=1, max_num=12 generates:
    # (1,1), (1,2), (2,1), (1,3), (3,1), (2,2), (1,4), (4,1), (2,3), (3,2), etc.
    target_ratios = set(
        (i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1) if
        i * j <= max_num and i * j >= min_num)
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])
    
    # print(f"DEBUG: Available grid options: {target_ratios[:10]}...")  # Show first 10

    # find the closest aspect ratio to the target
    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size)
    
    # print(f"DEBUG: Selected grid: {target_aspect_ratio} (aspect ratio: {target_aspect_ratio[0]/target_aspect_ratio[1]:.2f})")

    # calculate the target width and height
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    # resize the image
    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size
        )
        # split the image
        split_img = resized_img.crop(box)
        processed_images.append(split_img)
    assert len(processed_images) == blocks
    if use_thumbnail and len(processed_images) != 1:
        thumbnail_img = image.resize((image_size, image_size))
        processed_images.append(thumbnail_img)
    return processed_images

def get_index(bound, fps, max_frame, first_idx=0, num_segments=32):
    if bound:
        start, end = bound[0], bound[1]
    else:
        start, end = -100000, 100000
    start_idx = max(first_idx, round(start * fps))
    end_idx = min(round(end * fps), max_frame)
    seg_size = float(end_idx - start_idx) / num_segments
    frame_indices = np.array([
        int(start_idx + (seg_size / 2) + np.round(seg_size * idx))
        for idx in range(num_segments)
    ])
    return frame_indices

def load_video(video_path, bound=None, input_size=308, max_num=1, num_segments=64):
    """
    === MAJOR DIFFERENCE FROM QWEN2.5-VL ===
    
    QWEN2.5-VL approach:
    ```python
    # One line does everything:
    image_inputs, video_inputs, video_kwargs = process_vision_info(messages)
    ```
    
    INTERNVL3 approach:
    - Manually load video using decord
    - Manually sample frames (num_segments=32 means 32 frames)
    - Manually process each frame through dynamic_preprocess
    - Manually stack everything
    
    This gives more control but requires more code.
    
    Returns:
    - pixel_values: All processed frames concatenated [total_tiles, 3, 448, 448], we change from 448 to 308 to satisfy that /14 is even, because there is a later downsampling. Also satisfy our parameter
    - num_patches_list: How many tiles each frame has (for reconstruction)
    """
    vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)  # Load video
    max_frame = len(vr) - 1
    fps = float(vr.get_avg_fps())

    pixel_values_list, num_patches_list = [], []
    transform = build_transform(input_size=input_size)
    
    # Sample frame indices (similar to Qwen2.5-VL's temporal sampling)
    frame_indices = get_index(bound, fps, max_frame, first_idx=0, num_segments=num_segments)
    
    for frame_index in frame_indices:
        img = Image.fromarray(vr[frame_index].asnumpy()).convert('RGB')
        # Split frame into tiles (this replaces Qwen2.5-VL's patch embedding)
        img = dynamic_preprocess(img, image_size=input_size, use_thumbnail=True, max_num=max_num)# return a image resized to 448*448
        pixel_values = [transform(tile) for tile in img]
        pixel_values = torch.stack(pixel_values)
        num_patches_list.append(pixel_values.shape[0])  # Track tiles per frame
        pixel_values_list.append(pixel_values)
    
    pixel_values = torch.cat(pixel_values_list)
    return pixel_values, num_patches_list

#for dataset_name in ['mvbench','tempcompass','videomme','videommmu','vsibench','mmvu']:
for dataset_name in ['mmvu']:

    OUTPUT_PATH = f"./src/r1-v/eval_results/eval_{dataset_name}_{file_name}_greedy_output.json"
    PROMPT_PATH = f"./src/r1-v/Evaluation/eval_{dataset_name}.json"
    
    if PROMPT_PATH.endswith('.jsonl'):
        with open(PROMPT_PATH, "r", encoding="utf-8") as f:
            for line in f:
                data.append(json.loads(line))
    elif PROMPT_PATH.endswith('.json'):
        with open(PROMPT_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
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
    total_vid_tokens, n_videos = 0, 0
    
    
    
    
    for i in tqdm(range(start_idx, len(data), BSZ), desc="Processing samples"):
        batch = data[i:i+BSZ]
        batch_output_text = []

        for sample in batch:
            # 1) Build question text
            if sample["problem_type"] == "multiple choice":
                question = sample["problem"] + "Options:\n" + "\n".join(sample["options"])
            else:
                question = sample["problem"]

            full_question = QUESTION_TEMPLATE.format(Question=question) + TYPE_TEMPLATE[sample["problem_type"]]

            # 2) Load/process video frames for InternVL
            video_path = os.getcwd() + "/src/r1-v" + sample["path"][1:]
            # pick the same size you aligned with cfg.force_image_size:
            INPUT_SIZE = 308  

            pixel_values, num_patches_list = load_video(
                video_path,
                num_segments=64,    # tune as needed
                max_num=1,          # 1 = no tiling per frame
                input_size=INPUT_SIZE
            )
            pixel_values = pixel_values.to(torch.bfloat16).cuda()
            print("num_image_token:", model.num_image_token)  # should be 121 when force_image_size=308
            tokens_this_video = model.num_image_token * sum(num_patches_list)# we still aggregate for average video tokens number
            print("tokens_this_video:", tokens_this_video)
            total_vid_tokens += tokens_this_video
            n_videos += 1

            # 3) Build the frame prefix: "Frame1: <image>\nFrame2: <image>\n..."
            video_prefix = ''.join([f'Frame{k+1}: <image>\n' for k in range(len(num_patches_list))])
            final_prompt = video_prefix + full_question

            # 4) Run InternVL chat
            with torch.no_grad():
                out_text = model.chat(
                    tokenizer,
                    pixel_values,
                    final_prompt,
                    generation_config=gen_kwargs,
                    num_patches_list=num_patches_list,
                    history=None
                )

            batch_output_text.append(out_text)
            torch.cuda.empty_cache()
            

        for j, (sample, model_output) in enumerate(zip(batch, batch_output_text), start=i):
            think_chain = extract_think(model_output)
            final_ans = extract_answer(model_output)
            if final_ans == "":
                final_ans = model_output.strip().rstrip('.')# we remove here for any trailing dot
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
