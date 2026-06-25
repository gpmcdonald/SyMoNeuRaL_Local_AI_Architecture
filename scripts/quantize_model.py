import os
import subprocess
import sys

def run_quantization(input_model, output_name):
    # Setup our workspace paths safely
    root_dir = os.path.dirname(os.path.abspath(__file__))
    quantize_bin = os.path.join(root_dir, "llama.cpp", "build", "bin", "llama-quantize")
    target_dir = os.path.join(root_dir, "Ollama", "models")

    # Define our output path destination
    output_file = os.path.join(target_dir, f"{output_name}_q4_k_m.gguf")

    # 1. Double check that the compiler binary actually exists
    if not os.path.exists(quantize_bin):
        print(f"[-] Error: Could not find compiled binary at {quantize_bin}")
        print("    Please ensure your 'cmake --build' command has completely reached 100% first.")
        return

    # 2. Check that the source weights are present
    if not os.path.exists(input_model):
        print(f"[-] Error: Input file '{input_model}' does not exist.")
        return

    print("\n" + "="*60)
    print(f"[+] Starting 4-Bit GPU Quantization Engine")
    print(f"[+] Source: {os.path.basename(input_model)}")
    print(f"[+] Target: {output_file}")
    print("="*60 + "\n")

    # 3. Assemble the native compilation arguments
    # We choose Q4_K_M because it offers the ultimate balance of speed and logic retention
    cmd = [quantize_bin, input_model, output_file, "Q4_K_M"]

    try:
        # Run the binary process and stream output to your active screen
        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            print(line, end="")
        process.wait()

        if process.returncode == 0:
            print(f"\n[+] SUCCESS! Your optimized model is now live in: {output_file}")
        else:
            print(f"\n[-] Quantization binary returned an error code: {process.returncode}")

    except Exception as e:
        print(f"[-] Critical exception during quantization processing: {e}")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python3 quantize_model.py <path_to_unquantized.gguf> <desired_output_name>")
        print("Example: python3 quantize_model.py ./raw_weights.gguf custom_qwen_32b")
        sys.exit(1)

    run_quantization(sys.argv[1], sys.argv[2])
