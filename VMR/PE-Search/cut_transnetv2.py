#cut.py
import os
import subprocess
import json
import argparse

def get_video_duration_and_fps(video_path):
    """
    Gets the video duration in seconds and calculates FPS using ffprobe.

    Args:
        video_path (str): The path to the video file.

    Returns:
        tuple: (duration_seconds, calculated_fps) or (None, None) if an error occurs.
    """
    FFPROBE_TIMEOUT = 60 # seconds

    try:
        # Get video duration in seconds
        cmd_duration = [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            video_path
        ]
        duration_result = subprocess.run(cmd_duration, capture_output=True, text=True, check=True, timeout=FFPROBE_TIMEOUT)
        duration_seconds = float(duration_result.stdout.strip())

        # Get frame rate using ffprobe
        cmd_fps = [
            "ffprobe",
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=r_frame_rate",
            "-of", "default=noprint_wrappers=1:nokey=1",
            video_path
        ]
        fps_result = subprocess.run(cmd_fps, capture_output=True, text=True, check=True, timeout=FFPROBE_TIMEOUT)
        fps_output = fps_result.stdout.strip()

        num, den = map(int, fps_output.split('/'))
        calculated_fps = num / den if den != 0 else 0

        return duration_seconds, calculated_fps
    except subprocess.TimeoutExpired:
        print(f"Error: ffprobe timed out for {video_path} after {FFPROBE_TIMEOUT} seconds.")
        return None, None
    except (subprocess.CalledProcessError, ValueError) as e:
        print(f"Error getting video info for {video_path}: {e}")
        if isinstance(e, subprocess.CalledProcessError):
            print(f"ffprobe stdout: {e.stdout}")
            print(f"ffprobe stderr: {e.stderr}")
        return None, None

def split_video_from_scenes(main_input_folder, output_root_folder):
    """
    Splits videos in subfolders based on scene text files,
    calculating FPS dynamically for each video, filtering by duration,
    and saving to a new output folder structure.

    Args:
        main_input_folder (str): The path to the main folder containing subfolders with videos.
        output_root_folder (str): The root folder where all split videos will be saved.
    """
    # Define duration limits
    MIN_CLIP_DURATION_SECONDS = 1.0
    MAX_CLIP_DURATION_SECONDS = 1000000000.0
    FFMPEG_TIMEOUT_PER_CLIP = 300 # seconds (5 minutes)

    # Ensure the output root folder exists
    os.makedirs(output_root_folder, exist_ok=True)
    print(f"All split videos will be saved under: {output_root_folder}\n")

    for subdir, _, files in os.walk(main_input_folder):
        for file in files:
            if file.endswith(".mp4"):
                video_path = os.path.join(subdir, file)
                base_name = os.path.splitext(file)[0]
                scenes_file = os.path.join(subdir, f"{base_name}.mp4.scenes.txt")

                if os.path.exists(scenes_file):
                    print(f"\nProcessing video: {video_path}")
                    
                    # Calculate the relative path from the main_input_folder to the current video's directory
                    relative_path_to_video_dir = os.path.relpath(subdir, main_input_folder)
                    # Construct the corresponding output directory path
                    current_output_dir = os.path.join(output_root_folder, relative_path_to_video_dir)
                    # Create the output directory if it doesn't exist
                    os.makedirs(current_output_dir, exist_ok=True)
                    print(f"  Output directory for this video: {current_output_dir}")

                    duration, fps = get_video_duration_and_fps(video_path)

                    if duration is None or fps is None or fps == 0:
                        print(f"  Could not determine duration or FPS for {video_path}. Skipping.")
                        continue

                    with open(scenes_file, 'r') as f:
                        scenes = f.readlines()

                    if not scenes:
                        print(f"  Scenes file {scenes_file} is empty. Skipping.")
                        continue

                    try:
                        last_scene_line = scenes[-1].strip()
                        _, last_frame_in_scenes = map(int, last_scene_line.split())
                    except (ValueError, IndexError):
                        print(f"  Could not read last frame from {scenes_file}. Skipping.")
                        continue

                    if last_frame_in_scenes > 0 and duration > 0:
                        calculated_fps_from_scenes = last_frame_in_scenes / duration
                        if abs(calculated_fps_from_scenes - fps) > 0.1:
                            fps = calculated_fps_from_scenes
                            print(f"  Refined FPS using scenes file: {fps:.2f} (original ffprobe FPS: {fps:.2f})")
                        else:
                            print(f"  Using ffprobe FPS: {fps:.2f}")
                    else:
                        print(f"  Warning: Cannot refine FPS using scenes file (last frame: {last_frame_in_scenes}, duration: {duration}). Using ffprobe FPS: {fps:.2f}")


                    for i, scene_line in enumerate(scenes):
                        try:
                            start_frame, end_frame = map(int, scene_line.strip().split())
                            
                            start_time_seconds = start_frame / fps
                            end_time_seconds = end_frame / fps
                            
                            clip_duration = end_time_seconds - start_time_seconds

                            if clip_duration < MIN_CLIP_DURATION_SECONDS:
                                print(f"  Skipping scene {i+1} ({start_frame}-{end_frame}): Duration {clip_duration:.2f}s is less than {MIN_CLIP_DURATION_SECONDS}s.")
                                continue
                            if clip_duration > MAX_CLIP_DURATION_SECONDS:
                                print(f"  Skipping scene {i+1} ({start_frame}-{end_frame}): Duration {clip_duration:.2f}s is greater than {MAX_CLIP_DURATION_SECONDS}s.")
                                continue

                            start_time_str = convert_seconds_to_ffmpeg_time(start_time_seconds)
                            end_time_str = convert_seconds_to_ffmpeg_time(end_time_seconds)
                            
                            output_filename = f"{base_name}-{start_time_str.replace(':', '-')}-{end_time_str.replace(':', '-')}.mp4"
                            output_path = os.path.join(current_output_dir, output_filename) # Changed this line

                            ffmpeg_command = [
                                "ffmpeg",
                                "-y", # Overwrite output files without asking
                                "-ss", start_time_str,
                                "-to", end_time_str,
                                "-i", video_path,
                                "-c", "copy",
                                output_path
                            ]

                            print(f"  Splitting scene {i+1}: {start_time_str} to {end_time_str} (Duration: {clip_duration:.2f}s) -> {output_path}")
                            
                            subprocess.run(ffmpeg_command, capture_output=True, text=True, check=True, timeout=FFMPEG_TIMEOUT_PER_CLIP)
                            print(f"  Successfully created: {output_path}")

                        except subprocess.TimeoutExpired:
                            print(f"  Error: ffmpeg timed out for scene {i+1} ({start_frame}-{end_frame}) after {FFMPEG_TIMEOUT_PER_CLIP} seconds.")
                            print(f"  Video: {video_path}")
                        except ValueError:
                            print(f"  Warning: Invalid scene line format in {scenes_file}: {scene_line.strip()}")
                        except subprocess.CalledProcessError as e:
                            print(f"  Error splitting video {video_path} for scene {scene_line.strip()}: {e}")
                            print(f"  FFmpeg stdout: {e.stdout}")
                            print(f"  FFmpeg stderr: {e.stderr}")
                else:
                    print(f"No scenes file found for {video_path}. Skipping.")

def convert_seconds_to_ffmpeg_time(seconds):
    """Converts seconds to HH:MM:SS.ms format."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    remaining_seconds = seconds % 60
    return f"{hours:02}:{minutes:02}:{remaining_seconds:06.3f}"

# --- How to use the script ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split videos from scenes based on input and output folders.")

    parser.add_argument(
        "-i", "--input",
        type=str,
        required=True,
        help="The main input folder containing subfolders with videos."
    )

    parser.add_argument(
        "-o", "--output",
        type=str,
        required=True,
        help="The root folder where all split videos will be saved."
    )

    args = parser.parse_args()

    main_input_folder_to_process = args.input
    output_base_folder = args.output

    split_video_from_scenes(main_input_folder_to_process, output_base_folder)
