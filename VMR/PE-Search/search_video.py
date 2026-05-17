import torch
from PIL import Image
import core.vision_encoder.pe as pe
import core.vision_encoder.transforms as transforms
import os
import re
import glob
import cv2 # We'll need OpenCV for video frame extraction
import argparse
k = 64
def get_video_frames_and_average_features(video_path, preprocess_fn, model, num_frames=32):
    """
    Extracts N frames from a video at equal intervals, preprocesses them,
    and averages their CLIP features.

    Args:
        video_path (str): Path to the video file.
        preprocess_fn (callable): The image preprocessing function from CLIP.
        model (torch.nn.Module): The CLIP model.
        num_frames (int): The number of frames to sample.

    Returns:
        torch.Tensor: Averaged CLIP image features (1, Dims) or None if video processing fails.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return None

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count == 0:
        print(f"Error: Video {video_path} has no frames.")
        cap.release()
        return None

    if frame_count < num_frames:
        print(f"Warning: Video {video_path} has only {frame_count} frames, less than requested {num_frames}. Sampling all available frames.")
        sampling_indices = list(range(frame_count))
    else:
        # Calculate sampling intervals
        interval = frame_count // num_frames
        sampling_indices = [i * interval for i in range(num_frames)]
        # Ensure we don't go out of bounds or miss the last frames if interval is large
        if sampling_indices[-1] >= frame_count:
            sampling_indices[-1] = frame_count - 1
        sampling_indices = sorted(list(set(sampling_indices))) # Remove duplicates if any

    sampled_features = []

    for idx in sampling_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            # Convert BGR (OpenCV default) to RGB (PIL/CLIP expected)
            pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            # Preprocess and unsqueeze for model input
            image_input = preprocess_fn(pil_image).unsqueeze(0).cuda()
            with torch.no_grad(), torch.autocast("cuda"):
                image_features, _, _ = model(image_input, None)
                sampled_features.append(image_features)
        else:
            print(f"Warning: Could not read frame {idx} from {video_path}")

    cap.release()

    if not sampled_features:
        return None

    # Stack and average the features
    averaged_features = torch.mean(torch.cat(sampled_features, dim=0), dim=0, keepdim=True)
    # Normalize the averaged features
    averaged_features /= averaged_features.norm(dim=-1, keepdim=True)
    return averaged_features


def process_videos_with_clip(text_descriptions_file, video_base_folder, output_file):
    """
    Processes video files against text descriptions using CLIP.

    Args:
        text_descriptions_file (str): Path to the .txt file containing text descriptions.
        video_base_folder (str): Path to the folder containing numbered subfolders with videos.
        output_file (str): Path to the output .txt file.
    """
    # Load CLIP model
    print("Loading CLIP model...")
    model = pe.CLIP.from_config("PE-Core-G14-448", pretrained=True)
    model = model.cuda()
    preprocess = transforms.get_image_transform(model.image_size)
    tokenizer = transforms.get_text_tokenizer(model.context_length)
    print("CLIP model loaded.")

    # Read text descriptions
    with open(text_descriptions_file, 'r', encoding='utf-8') as f:
        text_descriptions = [line.strip() for line in f if line.strip()]
        # text_descriptions = text_descriptions[:1]  # debug Limit to first 100 descriptions for performance
    results = []

    for i, description in enumerate(text_descriptions):
        print(f"\nProcessing description {i+1}/{len(text_descriptions)}: \"{description}\"")
        sims=[]
        best_match_video_info = None
        max_similarity = -1.0

        # Encode text description
        text_input = tokenizer([description]).cuda()
        with torch.no_grad(), torch.autocast("cuda"):
            _, text_features, _ = model(None, text_input)
            text_features /= text_features.norm(dim=-1, keepdim=True)

        # Iterate through video folders
        # Assuming folder names are '1.0', '2.0', ..., '100.0'
        # video_folder_path = os.path.join(video_base_folder, f"{i+1}.0")
        # if not os.path.isdir(video_folder_path):
        #     print(f"Warning: Folder '{video_folder_path}' not found. Skipping description.")
        #     continue

        video_files = glob.glob(os.path.join(video_base_folder, "*", "*.mp4"))
        if not video_files:
            print(f"No .mp4 files found in '{video_base_folder}'. Skipping description.")
            continue

        for video_path in video_files:
            video_filename = os.path.basename(video_path)
            match = re.match(r"([a-zA-Z0-9_-]+)-(\d{2}-\d{2}-\d{2}\.\d{3})-(\d{2}-\d{2}-\d{2}\.\d{3})\.mp4", video_filename)
            if not match:
                print(f"Skipping malformed video filename: {video_filename}")
                continue

            youtube_id, start_timestamp, end_timestamp = match.groups()
            # Constructing YouTube link based on typical pattern. Adjust if yours is different.
            # Example: https://www.youtube.com/watch?v=L1PQOXnyrCg
            youtube_link = f"https://www.youtube.com/watch?v={youtube_id}"
            timestamp_str = f"{start_timestamp}-{end_timestamp}"

            # Extract frames and average features using the new function
            averaged_image_features = get_video_frames_and_average_features(video_path, preprocess, model, num_frames=8)

            if averaged_image_features is None:
                print(f"Could not process video: {video_filename}. Skipping.")
                continue

            # Calculate similarity
            similarity = (averaged_image_features @ text_features.T).item() # Cosine similarity
            print(f"  Video: {video_filename}, Similarity: {similarity:.4f}")
            sims.append((similarity, timestamp_str))
            print(f"  Video: {video_filename}, Similarity: {similarity:.4f}")

            if similarity > max_similarity:
                max_similarity = similarity
                best_match_video_info = (youtube_link, timestamp_str)

        # if best_match_video_info:
        #     results.append(f"{best_match_video_info[0]}\t{best_match_video_info[1]}")
        #     print(f"Best match for description \"{description}\": {best_match_video_info[0]} {best_match_video_info[1]} (Similarity: {max_similarity:.4f})")
        # else:
        #     results.append(f"No suitable video found for description: {description}")
        #     print(f"No suitable video found for description: {description}")
        if sims:
            # sort descending and take top 3
            topk = sorted(sims, key=lambda x: x[0], reverse=True)[:k]
            for sim, ts in topk:
                results.append(f"{ts}\t{sim:.4f}")
                print(f"    {ts}  (score: {sim:.4f})")
        else:
            results.append(f"No suitable video found for description: {description}")
            print(f"No suitable video found for description: {description}")

    # Write results to output file
    with open(output_file, 'w', encoding='utf-8') as f:
        for result in results:
            f.write(result + '\n')
    print(f"\nProcessing complete. Results saved to '{output_file}'")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process video descriptions and find matches based on specified file paths.")

    # Argument for the text descriptions file
    parser.add_argument(
        "-t", "--text_descriptions",
        type=str,
        default="/home/yunzeliu/OIX/youtube/prompt_CLIP_encoder.txt", # Default value
        help="Path to the text descriptions file."
    )

    # Argument for the video base folder
    parser.add_argument(
        "-v", "--video_folder",
        type=str,
        default="/mnt/nas/yunze/Downloaded_Videos_cut", # Default value
        help="Path to the base folder containing video subfolders."
    )

    # Argument for the output file
    parser.add_argument(
        "-o", "--output_file",
        type=str,
        default="./Youtube_video_matches.txt", # Default value
        help="Desired path and name for the output file."
    )

    args = parser.parse_args()

    process_videos_with_clip(args.text_descriptions, args.video_folder, args.output_file)
