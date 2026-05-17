#!/usr/bin/env bash
set -euo pipefail

# -----------------------------------------------------------------------------
# run_pe_pipeline.sh
#
# One-stop script to run the full PE-Retrieval pipeline on a single video,
# Assumes the Python scripts live in
# /mnt/nas/zhuorui/PE-Search.
#
# Usage:
#   ./run_pe_pipeline.sh /mnt/nas/zhuorui/Video-R1/src/example_video/video1.mp4 /mnt/nas/zhuorui/Video-R1/src/example_video/prompt.txt
# Prerequisites:
#   - Conda envs “transnet” and “perception_models” are configured as per README.
#   - Python scripts are located in /mnt/nas/zhuorui/PE-Search
# -----------------------------------------------------------------------------

# Input check
echo
if [ "$#" -ne 2 ]; then
  echo "Usage: $0 /path/to/video.mp4 /path/to/prompt.txt"
  exit 1
fi

eval "$(conda shell.bash hook)"

VIDEO_PATH="$1"
PROMPT_FILE="$2"
VIDEO_DIR="$(dirname "$VIDEO_PATH")"
CUT_DIR="$VIDEO_DIR/cut_segments"
PROMPT_CLIP="$VIDEO_DIR/prompt_CLIP.txt"
# Directory where your Python scripts live
SCRIPT_DIR="/PE-Search"

# 1) Shot-boundary detection
echo "[1/4] TransNetV2 inference on $(basename "$VIDEO_PATH")"
conda activate transnet
python "$SCRIPT_DIR/run_transnetv2.py" "$VIDEO_PATH"

# 2) Cut segments into clips
echo "[2/4] Cutting segments"
python "$SCRIPT_DIR/cut_transnetv2.py" -i "$VIDEO_DIR" -o "$CUT_DIR"

# 2b) Group flat clips into numbered folders
echo "   -> Grouping clips into subfolders"
cd "$CUT_DIR"
i=1
for clip in *.mp4; do
  folder="${i}.0"
  mkdir -p "$folder"
  mv -- "$clip" "$folder/"
  i=$((i+1))
done
cd - > /dev/null

# 3) Convert prompts for CLIP
echo "[3/4] Converting prompts"

conda activate perception_models
python "$SCRIPT_DIR/convert_prompt.py" -i "$PROMPT_FILE" -o "$PROMPT_CLIP"

# 4) Text-to-video search
echo "[4/4] Running search"
python "$SCRIPT_DIR/search_video.py" -t "$PROMPT_CLIP" -v "$CUT_DIR" -o "$VIDEO_DIR/final_results.txt"

# Done
echo "Pipeline complete."
echo "Outputs:"
echo "  - Predictions:   ${VIDEO_PATH}.predictions.txt"
echo "  - Scenes:        ${VIDEO_PATH}.scenes.txt"
echo "  - Segments:      ${CUT_DIR}/"
echo "  - Prompts:       $PROMPT_CLIP"
echo "  - Final results: $VIDEO_DIR/final_results.txt"
