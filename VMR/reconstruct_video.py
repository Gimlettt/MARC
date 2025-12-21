#!/usr/bin/env python3
"""

for this version, we want to achieve the effect that 
based on at most 64 clips, we reconstruct using at lease top3 and also clips with similarity score 


Usage:
    python reconstruct_video.py \
        --results src/example_video/final_results.txt \
        --cut_dir /src/example_video/cut_segments \
        --output output_video.mp4
"""
import argparse
import glob
import os
import subprocess
import tempfile
import shutil
import cv2
import numpy as np
import re
from moviepy import VideoFileClip


def parse_results(results_path, top_n):
    """
    Read the results file and return the list of the first top_n timestamp strings, and the similarity at the same time
    Each line: <timestamp>\t<similarity>
    
    """
    results = []
    with open(results_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if parts:
                timestamp = parts[0]
                similarity = float(parts[1]) 
                results.append((timestamp, similarity))
                # we only need the top_n timestamps
                if len(results) >= top_n:
                    break              
    return results


def find_all_clips(cut_dir):
    """
    Return a list of tuples (folder_index, clip_path, timestamp) for all clips under cut_dir/*/*.mp4
    Assumes folder names like '1.0', '2.0', etc.
    """
    clips = []
    for folder in sorted(glob.glob(os.path.join(cut_dir, '*')), key=lambda x: float(os.path.basename(x))):# this is a list of all folders under cut_dir
        for clip in glob.glob(os.path.join(folder, '*.mp4')):# for the video under the folder
            base = os.path.splitext(os.path.basename(clip))[0]# first we strip the path, then we strip the .mp4, having just the name of the video
            # because there is case that video name includes "-", so we explicitly look for time stamp pattern
            m = re.search(r'\d{2}-\d{2}-\d{2}\.\d{3}-\d{2}-\d{2}-\d{2}\.\d{3}', base)
            if m:
                timestamp = m.group(0)
            else:
                print("failed to parse timestamp from", base)

            clips.append((folder, clip, timestamp))
    return clips


def sample_up_to_frames(clip_path, tmp_dir, target_frames):
    """
    Sample up to target_frames from the clip, and save them as jpg in tmp_dir.
    If the clip has fewer than max_frames frames, we just extract all of them.
    return a list of frames
    """
    
    
    clip = VideoFileClip(clip_path)# opencv is not good for finding frame number
    total_frames = int(clip.fps * clip.duration)
    print("clip", clip_path, "has", total_frames, "frames", "target frames", target_frames)
    clip.reader.close()
    
    cap = cv2.VideoCapture(clip_path)# use opencv to extract the frame

    target_frames = min(target_frames, total_frames)# if the clip doesn't have enough frames to sample, we just take all of them
    
    indices = np.linspace(0, total_frames - 1, target_frames, dtype=int) # this is the indices we want to sample from the clip
    
    clip_dir = os.path.dirname(clip_path) # folder name of 1.0, 2.0, etc.
    prefix   = os.path.splitext(os.path.basename(clip_path))[0]# name of the clip
    
    output_paths = []
    for i, idx in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue
        fname = f"{prefix}_{i:04d}_weighted.jpg"
        out   = os.path.join(clip_dir, fname)
        print(out)
        cv2.imwrite(out, frame)
        output_paths.append(out)
    cap.release()
    print(output_paths)

    return output_paths


def concatenate_images_to_video(frame_files, output_path):

    if not frame_files:
        print("No frames to concatenate. Exiting.")
        return

    # 1) Copy into tmp_dir as 0001.jpg, 0002.jpg, …
    tmp_dir = tempfile.mkdtemp(prefix="pe_seq_")
    try:
        for idx, img in enumerate(frame_files, start=1):
            dst = os.path.join(tmp_dir, f"{idx:04d}.jpg")
            shutil.copy(img, dst)

        # 2) Run ffmpeg over that image sequence at 1 fps
        subprocess.run([
            'ffmpeg', '-y',
            '-framerate', '1',
            '-i', os.path.join(tmp_dir, '%04d.jpg'),
            '-c:v', 'libx264',
            '-pix_fmt', 'yuv420p',
            output_path
        ], check=True)
    finally:
        shutil.rmtree(tmp_dir)


def main():
    parser = argparse.ArgumentParser(
        description="Rebuild a summary video: sample top clips at 1fps and average others."
    )
    parser.add_argument('--orig_video', '-v', required=True,
                        help='Path to the original video file')
    parser.add_argument('--results', '-r', required=True,
                        help='Path to final_results.txt')
    parser.add_argument('--cut_dir', '-c', required=True,
                        help='Path to cut_segments directory')
    parser.add_argument('--output', '-o', required=True,
                        help='Output summary video path')
    parser.add_argument('--top_n', '-n', type=int, default=3,
                        help='Number of top clips to sample at 1fps')
    args = parser.parse_args()
    
    # we first count the number of frames that will be sampled in the original vidoe
    orig_video = VideoFileClip(args.orig_video)
    total_frames = int(orig_video.fps * orig_video.duration)  # total frames in the original video

    target_frame_count = min(total_frames, 64)
    print("target_frames:", target_frame_count)
    
    
    
    # this is a list of (timestamp, similarity) pairs
    top_results = parse_results(args.results, args.top_n)
    print("Top results:", top_results)
    
    # here based on the similarity, we calculate the number of frames for each topk clip to sample, we can build a dict to contain that info, this works with top1
    sims = [sim for _, sim in top_results]
    probability = [sim / sum(sims) for sim in sims]
    print("Probabilities:", probability)
    
    frame_quotas = [int(round(p * target_frame_count)) for p in probability]# this is the frame quota list for each clip
    print("Frame quotas:", frame_quotas)
    
    frame_allocations = {
        ts: {'similarity': sim, 'quota': int(q)}
        for (ts, sim), q in zip(top_results, frame_quotas)
    }
    
    print("Frame allocations:", frame_allocations)

    # Example inspect:
    for ts, info in frame_allocations.items():
        print(f"{ts}: sim={info['similarity']:.3f}, frames={info['quota']}")
    
    #### then in the for loop, we can follow this structure, and call a new sample function, which take in the target number of frames
    clips = find_all_clips(args.cut_dir)# clips follow time order, while frame_allocations is in the order of top_n, so we need to match them by timestamp

    tmp_dir = tempfile.mkdtemp(prefix='pe_top3_')
    try:
        all_frames = []
        for folder, clip_path, ts in clips:
            clip_ts = frame_allocations.get(ts)
            if not clip_ts:
                # print(f"Skipping clip {ts} as it is not in the top results.")
                continue
            
            quota = clip_ts['quota']
            if quota <= 0:
                print(f"Skipping clip {ts} as its frame quota is zero, which is weird, should debug")
                continue
            frames = sample_up_to_frames(clip_path, tmp_dir, quota)
            all_frames.extend(frames)
            
        # special occasion, if we have only one frame
        if len(all_frames) == 1:
            print("original video is just 1 second, use 2 frames")
            all_frames = all_frames * 2
            
                
        concatenate_images_to_video(all_frames, args.output)
    finally:
        shutil.rmtree(tmp_dir)

if __name__ == '__main__':
    main()
