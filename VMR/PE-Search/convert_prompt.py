import google.generativeai as genai
import os
import argparse
# --- API Key Configuration ---
# IMPORTANT: It's strongly recommended to use environment variables for API keys
# for security reasons. For example, before running the script:
# On Linux/macOS: export GOOGLE_API_KEY="YOUR_GEMINI_API_KEY"
# On Windows (CMD): set GOOGLE_API_KEY="YOUR_GEMINI_API_KEY"
# On Windows (PowerShell): $env:GOOGLE_API_KEY="YOUR_GEMINI_API_KEY"

# If you choose to hardcode it for testing (NOT RECOMMENDED for production):
API_KEY = "AIzaSyAja0qJxabKObmpCdzrTQfb4Sk_D70rJZ0" # Replace with your actual Gemini API Key

genai.configure(api_key=API_KEY)

# --- Gemini Model Configuration ---
# Ensure the model name is correct and available.
MODEL_NAME = "gemini-1.5-flash" # This is typically the correct ID for Gemini 1.5 Flash

# --- Define Conversion Function ---
def convert_text_for_clip(text: str) -> str:
    """
    Uses the Gemini API to convert text into a format suitable for CLIP encoding.
    This prompt is crucial for the quality of the output.
    """
    # Remove leading/trailing whitespace and ensure it's not empty after stripping
    text = text.strip()
    if not text:
        return "" # Handle empty lines

    try:
        model = genai.GenerativeModel(MODEL_NAME)
        prompt = f"""
        将以下句子转换为一个简洁、描述性的短语或句子，使其能够作为输入被CLIP（Contrastive Language-Image Pre-training）模型有效地编码和用于图像搜索。请确保转换后的文本能够捕捉原句的核心视觉概念。

        原句: "{text}"

        转换后的CLIP友好短语/句子:
        """
        response = model.generate_content(prompt)

        if response.candidates:
            candidate = response.candidates[0]

            # Robustly try to extract text from common API response structures
            if hasattr(candidate, 'text'):
                return candidate.text.strip()
            elif hasattr(candidate, 'content') and hasattr(candidate.content, 'text'):
                return candidate.content.text.strip()
            elif hasattr(candidate, 'parts') and candidate.parts and hasattr(candidate.parts[0], 'text'):
                return candidate.parts[0].text.strip()
            elif hasattr(candidate, 'content') and hasattr(candidate.content, 'parts') and candidate.content.parts and hasattr(candidate.content.parts[0], 'text'):
                return candidate.content.parts[0].text.strip()

            # If no text found in common paths, log the full candidate for debugging
            print(f"警告: 无法从API响应中提取文本内容 for '{text}'. Full Candidate: {candidate}")
            return "[提取失败]" # Indicate failure in output
        else:
            # Check for specific API feedback like safety ratings or blocking reasons
            feedback = getattr(response, 'prompt_feedback', None)
            if feedback and hasattr(feedback, 'block_reason') and feedback.block_reason:
                print(f"警告: API阻止了 '{text}' 的内容生成，原因: {feedback.block_reason}")
                return f"[内容被阻止: {feedback.block_reason}]"
            else:
                print(f"警告: 无法为 '{text}' 生成内容，API返回空或无候选项。")
                return "[生成失败]" # Indicate failure in output
    except Exception as e:
        print(f"处理句子 '{text}' 时发生错误: {e}")
        return f"[API错误: {e}]" # Return error message for debugging

# --- Main Processing Logic ---
def process_text_file(input_txt_file: str, output_txt_file: str):
    """
    Reads lines from an input text file, converts them using the Gemini API,
    and writes the original and converted text to an output text file.

    Args:
        input_txt_file (str): Path to the input .txt file.
        output_txt_file (str): Path to the output .txt file.
    """
    print(f"开始处理文本文件: {input_txt_file}")
    print(f"结果将写入: {output_txt_file}")

    processed_count = 0
    with open(input_txt_file, 'r', encoding='utf-8') as infile, \
         open(output_txt_file, 'w', encoding='utf-8') as outfile:
        for line_num, line in enumerate(infile):
            original_text = line.strip() # Remove leading/trailing whitespace including newline chars

            if not original_text: # Skip empty lines in input file
                outfile.write("\n") # Preserve empty lines in output
                continue

            converted_text = convert_text_for_clip(original_text)

            # Write original text and converted text to the output file
            # You can adjust the output format as needed. Here, it's "Original -> Converted"
            # outfile.write(f"原句: {original_text}\n")
            outfile.write(f"A photo of {converted_text}\n")
            # outfile.write("---\n") # Separator for clarity

            processed_count += 1
            if processed_count % 10 == 0:
                print(f"已处理 {processed_count} 行...")

    print(f"文本处理完成！总共处理了 {processed_count} 行有效文本。")
    print(f"结果已保存到 '{output_txt_file}'。")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process a text file from an input path and save the output to a specified path.")

    parser.add_argument(
        "-i", "--input",
        type=str,
        required=True,
        help="The path to the input .txt file."
    )

    parser.add_argument(
        "-o", "--output",
        type=str,
        required=True,
        help="The path where the processed .txt file will be saved."
    )

    args = parser.parse_args()

    input_file_path = args.input
    output_file_path = args.output

    process_text_file(input_file_path, output_file_path)