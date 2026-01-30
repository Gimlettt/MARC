import os
import subprocess

def convert_to_mp4(input_file, output_file):
    """
    Use ffmpeg to convert the video to MP4 encoding.
    Ensures even dimensions to satisfy libx264.
    """
    temp_file = output_file + ".temp.mp4"
    cmd = [
        "ffmpeg", "-y",
        "-i", input_file,
        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:v", "libx264",
        "-c:a", "aac",
        temp_file
    ]
    print(f"Converting: {input_file} -> {output_file}")
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        print(f"❌ Failed: {input_file}\n{res.stderr}")
        if os.path.exists(temp_file):
            os.remove(temp_file)
    else:
        os.replace(temp_file, output_file)
        print(f" Success: {output_file}")

def is_convertible_video(filename):
    """
    Return True for video extensions we want to convert.
    """
    ext = os.path.splitext(filename)[1].lower()
    return ext in {'.avi', '.mov', '.mkv', '.flv', '.wmv', '.webm', '.mpeg', '.mpg'} 

def batch_convert(base_dir):
    for root, dirs, files in os.walk(base_dir):
        for fname in files:
            if is_convertible_video(fname):
                in_f = os.path.join(root, fname)
                out_f = os.path.join(root, os.path.splitext(fname)[0] + '.mp4')
                # skip if already converted
                if os.path.exists(out_f):
                    print(f"Skipping (exists): {out_f}")
                else:
                    convert_to_mp4(in_f, out_f)

if __name__ == "__main__":
    MVBENCH_DIR = "src/marc/Evaluation/MVBench"
    batch_convert(MVBENCH_DIR)
