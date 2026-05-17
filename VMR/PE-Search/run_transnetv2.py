import os
import numpy as np
import tensorflow as tf
import sys
import argparse
import glob # Import glob for finding files with patterns


class TransNetV2:

    def __init__(self, model_dir=None):
        if model_dir is None:
            # Attempt to find weights relative to the script's location or in a default path
            script_dir = os.path.dirname(os.path.abspath(__file__))
            default_model_dir = os.path.join(script_dir, "transnetv2-weights/")

            if os.path.isdir(default_model_dir):
                model_dir = default_model_dir
                print(f"[TransNetV2] Using weights from {model_dir}.")
            else:
                 # Fallback or raise error if default not found - current behavior is to raise FileNotFoundError
                 # Let's keep the original error handling for clarity if model_dir is not explicitly given and default is missing
                 pass # The check below will handle the case where model_dir is still None or invalid

        if model_dir is None or not os.path.isdir(model_dir):
             raise FileNotFoundError(f"[TransNetV2] ERROR: Model weights directory not found. "
                                     f"Please specify weights path using --weights or ensure 'transnetv2-weights/' "
                                     f"is in the same directory as the script.")


        self._input_size = (27, 48, 3)
        try:
            self._model = tf.saved_model.load(model_dir)
        except OSError as exc:
            raise IOError(f"[TransNetV2] It seems that files in {model_dir} are corrupted or missing. "
                          f"Re-download them manually and retry. For more info, see: "
                          f"https://github.com/soCzech/TransNetV2/issues/1#issuecomment-647357796") from exc

    def predict_raw(self, frames: np.ndarray):
        assert len(frames.shape) == 5 and frames.shape[2:] == self._input_size, \
            "[TransNetV2] Input shape must be [batch, frames, height, width, 3]."
        frames = tf.cast(frames, tf.float32)

        logits, dict_ = self._model(frames)
        single_frame_pred = tf.sigmoid(logits)
        all_frames_pred = tf.sigmoid(dict_["many_hot"])

        return single_frame_pred, all_frames_pred

    def predict_frames(self, frames: np.ndarray):
        assert len(frames.shape) == 4 and frames.shape[1:] == self._input_size, \
            "[TransNetV2] Input shape must be [frames, height, width, 3]."

        def input_iterator():
            # return windows of size 100 where the first/last 25 frames are from the previous/next batch
            # the first and last window must be padded by copies of the first and last frame of the video
            no_padded_frames_start = 25
            no_padded_frames_end = 25 + 50 - (len(frames) % 50 if len(frames) % 50 != 0 else 50)  # 25 - 74

            # Ensure frames is not empty before padding
            if len(frames) == 0:
                print("[TransNetV2] Warning: Input frames is empty.")
                return

            start_frame = np.expand_dims(frames[0], 0)
            end_frame = np.expand_dims(frames[-1], 0)
            padded_inputs = np.concatenate(
                [start_frame] * no_padded_frames_start + [frames.astype(start_frame.dtype)] + [end_frame] * no_padded_frames_end, 0
            )

            ptr = 0
            while ptr + 100 <= len(padded_inputs):
                out = padded_inputs[ptr:ptr + 100]
                ptr += 50
                yield out[np.newaxis]

        predictions = []

        # Check if input_iterator will yield any values
        try:
            first_batch = next(input_iterator())
            predictions.append((tf.sigmoid(self._model(tf.cast(first_batch, tf.float32))[0]).numpy()[0, 25:75, 0],
                               tf.sigmoid(self._model(tf.cast(first_batch, tf.float32))[1]["many_hot"]).numpy()[0, 25:75, 0]))

            print("\r[TransNetV2] Processing video frames {}/{}".format(
                 min(len(predictions) * 50, len(frames)), len(frames)
             ), end="")

            for inp in input_iterator():
                # Skip the first batch as it's already processed
                if inp is first_batch:
                    continue
                single_frame_pred, all_frames_pred = self.predict_raw(inp)
                predictions.append((single_frame_pred.numpy()[0, 25:75, 0],
                                    all_frames_pred.numpy()[0, 25:75, 0]))

                print("\r[TransNetV2] Processing video frames {}/{}".format(
                    min(len(predictions) * 50, len(frames)), len(frames)
                ), end="")
            print("")

            single_frame_pred = np.concatenate([single_ for single_, all_ in predictions])
            all_frames_pred = np.concatenate([all_ for single_, all_ in predictions])

            return single_frame_pred[:len(frames)], all_frames_pred[:len(frames)]  # remove extra padded frames

        except StopIteration:
            print("[TransNetV2] No frames to process after padding.")
            return np.array([]), np.array([])


    def predict_video(self, video_fn: str):
        try:
            import ffmpeg
        except ModuleNotFoundError:
            raise ModuleNotFoundError("For `predict_video` function `ffmpeg` needs to be installed in order to extract "
                                      "individual frames from video file. Install `ffmpeg` command line tool and then "
                                      "install python wrapper by `pip install ffmpeg-python`.")

        print(f"[TransNetV2] Extracting frames from {video_fn}")
        try:
            video_stream, err = ffmpeg.input(video_fn).output(
                "pipe:", format="rawvideo", pix_fmt="rgb24", s="48x27"
            ).run(capture_stdout=True, capture_stderr=True)

            video = np.frombuffer(video_stream, np.uint8).reshape([-1, 27, 48, 3])
            print(f"[TransNetV2] Extracted {len(video)} frames.")
            if len(video) == 0:
                 print(f"[TransNetV2] Warning: No frames extracted from {video_fn}. Skipping.")
                 return None, None, None # Return None for video and predictions

            return (video, *self.predict_frames(video))
        except ffmpeg.Error as e:
             print(f"[TransNetV2] Error extracting frames from {video_fn}: {e.stderr.decode('utf8')}", file=sys.stderr)
             return None, None, None # Return None for video and predictions


    @staticmethod
    def predictions_to_scenes(predictions: np.ndarray, threshold: float = 0.5):
        predictions = (predictions > threshold).astype(np.uint8)

        scenes = []
        t, t_prev, start = -1, 0, 0
        # Add a check for empty predictions
        if predictions.size == 0:
            return np.array([], dtype=np.int32).reshape(-1, 2)

        for i, t in enumerate(predictions):
            if t_prev == 1 and t == 0:
                start = i
            if t_prev == 0 and t == 1 and i != 0:
                scenes.append([start, i])
            t_prev = t
        if t == 0:
            scenes.append([start, len(predictions) - 1]) # Correct end frame for the last scene

        # just fix if all predictions are 1
        if len(scenes) == 0:
             # If all predictions are 1, there are no cuts, so it's one scene from start to end
            if np.all(predictions == 1):
                 return np.array([[0, len(predictions) - 1]], dtype=np.int32)
            else:
                 # If all predictions are 0, there are no cuts, so it's one scene from start to end
                 return np.array([[0, len(predictions) - 1]], dtype=np.int32)


        return np.array(scenes, dtype=np.int32)

    @staticmethod
    def visualize_predictions(frames: np.ndarray, predictions):
        from PIL import Image, ImageDraw

        if isinstance(predictions, np.ndarray):
            predictions = [predictions]

        ih, iw, ic = frames.shape[1:]
        width = 25

        # pad frames so that length of the video is divisible by width
        # pad frames also by len(predictions) pixels in width in order to show predictions
        pad_with = width - len(frames) % width if len(frames) % width != 0 else 0
        # Pad height by 1 pixel to make space for the prediction line
        frames = np.pad(frames, [(0, pad_with), (0, 1), (0, len(predictions)), (0, 0)], mode='constant')


        predictions = [np.pad(x, (0, pad_with), mode='constant') for x in predictions]
        height = len(frames) // width

        # Reshape and concatenate frames to create a single image
        img_rows = np.split(frames, height)
        img_grid = [np.concatenate(row, axis=1) for row in img_rows]
        img = np.concatenate(img_grid, axis=0)


        img = Image.fromarray(img)
        draw = ImageDraw.Draw(img)

        # iterate over all frames
        for i, pred in enumerate(zip(*predictions)):
            x, y = i % width, i // width
            x_coord = x * (iw + len(predictions)) + iw
            y_coord = y * (ih + 1) + ih # Position at the bottom of the original frame

            # we can visualize multiple predictions per single frame
            for j, p in enumerate(pred):
                color = [0, 0, 0]
                # Assign different colors for different prediction types (e.g., single frame, all frames)
                # Using a simple cycle through R, G, B
                color[(j + 1) % 3] = 255

                # Scale the prediction value to the height of the frame minus the padding
                value = round(p * (ih -1)) # ih - 1 to avoid drawing exactly on the border if ih > 0
                if value > 0: # Only draw if there's a prediction value
                     # Draw the line from bottom up
                    draw.line((x_coord + j, y_coord, x_coord + j, y_coord - value), fill=tuple(color), width=1)
        return img


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=str, nargs="+", help="paths to video files or directories to process")
    parser.add_argument("--weights", type=str, default="/mnt/nas/zhuorui/TransNetV2/inference/transnetv2-weights",
                        help="path to TransNet V2 weights, tries to infer the location if not specified")
    parser.add_argument('--visualize', action="store_true",
                        help="save a png file with prediction visualization for each processed video")
    args = parser.parse_args()

    model = TransNetV2(args.weights)

    video_files_to_process = []

    # Collect video files from inputs (can be files or directories)
    for input_path in args.inputs:
   
        if os.path.isfile(input_path):
            video_files_to_process.append(input_path)
        elif os.path.isdir(input_path):
            print(input_path)
            print(f"[TransNetV2] Searching for video files in directory: {input_path}")
            # Add common video file extensions. Extend this list if needed.
            video_extensions = ['*.mp4', '*.avi', '*.mov', '*.mkv', '*.flv', '*.wmv']
            for ext in video_extensions:
                # Use os.path.join for creating platform-independent paths
                search_pattern = os.path.join(input_path, '**', ext)
                # Use recursive=True to search subdirectories
                found_files = glob.glob(search_pattern, recursive=True)
                video_files_to_process.extend(found_files)
            print(f"[TransNetV2] Found {len(found_files)} files with extension {ext} in {input_path}.")
        else:
            print(f"[TransNetV2] Warning: Input path {input_path} is not a valid file or directory. Skipping.", file=sys.stderr)

    if not video_files_to_process:
        print("[TransNetV2] No video files found to process.", file=sys.stderr)
        sys.exit(1)

    print(f"[TransNetV2] Found a total of {len(video_files_to_process)} video files to process.")

    for file in video_files_to_process:
        predictions_output_file = file + ".predictions.txt"
        scenes_output_file = file + ".scenes.txt"
        visualization_output_file = file + ".vis.png"

        if os.path.exists(predictions_output_file) or os.path.exists(scenes_output_file):
            print(f"[TransNetV2] {os.path.basename(predictions_output_file)} or {os.path.basename(scenes_output_file)} already exists. "
                  f"Skipping video {file}.", file=sys.stderr)
            continue

        video_frames, single_frame_predictions, all_frame_predictions = \
            model.predict_video(file)

        # Check if frame extraction or prediction was successful
        if video_frames is None:
            continue # Skip this file if prediction failed

        predictions = np.stack([single_frame_predictions, all_frame_predictions], 1)
        np.savetxt(predictions_output_file, predictions, fmt="%.6f")
        print(f"[TransNetV2] Saved predictions to {predictions_output_file}")

        scenes = model.predictions_to_scenes(single_frame_predictions)
        np.savetxt(scenes_output_file, scenes, fmt="%d")
        print(f"[TransNetV2] Saved scenes to {scenes_output_file}")


        if args.visualize:
            if os.path.exists(visualization_output_file):
                print(f"[TransNetV2] {os.path.basename(visualization_output_file)} already exists. "
                      f"Skipping visualization of video {file}.", file=sys.stderr)
                continue
            # Check if there are frames to visualize
            if video_frames.size > 0:
                pil_image = model.visualize_predictions(
                    video_frames, predictions=(single_frame_predictions, all_frame_predictions))
                pil_image.save(visualization_output_file)
                print(f"[TransNetV2] Saved visualization to {visualization_output_file}")
            else:
                 print(f"[TransNetV2] No frames to visualize for {file}. Skipping visualization.")


if __name__ == "__main__":
    main()
