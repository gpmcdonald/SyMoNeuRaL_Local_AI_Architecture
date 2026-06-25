import os
import sys
import numpy as np

# Append the copied gguf-py directory to Python's system path natively
sys.path.append(os.path.join(os.path.dirname(__file__), 'gguf-py', 'gguf'))
from gguf_writer import GGUFWriter

def build_32b_from_scratch(output_path):
    print("\n" + "="*60)
    print("[+] INITIALIZING SOVEREIGN 32B CHIP COMPILATION FROM SCRATCH")
    print("="*60)

    # 1. Define the structural parameters for a 32-Billion Parameter Model
    vocab_size = 151936       # Deep vocabulary array capability
    n_embd = 5120            # The vector width of the transformer hidden states
    n_layer = 64             # The depth of the attention network layers
    n_head = 40              # Number of attention heads
    n_head_kv = 8            # Grouped Query Attention key-value head splits
    n_ff = 27648             # The internal high-dimensional space of the FFN blocks

    print(f"[*] Architecture Dimensions:")
    print(f"  -> Hidden Vector Size: {n_embd}")
    print(f"  -> Total Hidden Layers: {n_layer}")
    print(f"  -> Vocabulary Elements: {vocab_size}")

    # 2. Fire up the GGUF writer system
    writer = GGUFWriter(output_path, arch="llama")

    # 3. Inject mandatory architectural keys directly into the header block
    print("\n[*] Injecting structural configuration variables...")
    writer.add_architecture()
    writer.add_context_length(32768) # 32K context memory tracking threshold
    writer.add_embedding_length(n_embd)
    writer.add_block_count(n_layer)
    writer.add_feed_forward_length(n_ff)
    writer.add_head_count(n_head)
    writer.add_head_count_kv(n_head_kv)
    writer.add_layer_norm_rms_epsilon(1e-6)

    # 4. Initialize and compile the raw weight matrix arrays
    print("\n[*] Initializing neural network tensor matrices...")
    
    # Base Token Embeddings (Vocabulary Matrix)
    print("  -> Creating token embedding matrix layer...")
    token_embd = np.zeros((vocab_size, n_embd), dtype=np.float16)
    writer.add_tensor("token_embd.weight", token_embd)

    # Output language head layer
    print("  -> Creating final language head model projection...")
    output_head = np.zeros((vocab_size, n_embd), dtype=np.float16)
    writer.add_tensor("output.weight", output_head)
    
    # Final Layer Norm Array
    output_norm = np.ones(n_embd, dtype=np.float32)
    writer.add_tensor("output_norm.weight", output_norm)

    # Loop through all 64 layers to register the Attention and FFN weights
    print(f"  -> Progressing through {n_layer} network block sequences...")
    for i in range(n_layer):
        # Attention Matrices (Query, Key, Value, Output)
        writer.add_tensor(f"blk.{i}.attn_q.weight", np.zeros((n_embd, n_embd), dtype=np.float16))
        writer.add_tensor(f"blk.{i}.attn_k.weight", np.zeros((n_head_kv * 128, n_embd), dtype=np.float16))
        writer.add_tensor(f"blk.{i}.attn_v.weight", np.zeros((n_head_kv * 128, n_embd), dtype=np.float16))
        writer.add_tensor(f"blk.{i}.attn_output.weight", np.zeros((n_embd, n_embd), dtype=np.float16))
        
        # Feed-Forward Network Arrays (Gate, Up, Down Projections)
        writer.add_tensor(f"blk.{i}.ffn_gate.weight", np.zeros((n_ff, n_embd), dtype=np.float16))
        writer.add_tensor(f"blk.{i}.ffn_up.weight",   np.zeros((n_ff, n_embd), dtype=np.float16))
        writer.add_tensor(f"blk.{i}.ffn_down.weight", np.zeros((n_embd, n_ff), dtype=np.float16))
        
        # Layer Normalization Scales
        writer.add_tensor(f"blk.{i}.attn_norm.weight", np.ones(n_embd, dtype=np.float32))
        writer.add_tensor(f"blk.{i}.ffn_norm.weight",  np.ones(n_embd, dtype=np.float32))

    # 5. Serialize the compiled matrix maps directly to a GGUF file
    print("\n[*] Serialization block processing. Writing out file arrays...")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"\n[+] SUCCESS! File 'symoneural-coder_32b.gguf' compiled from scratch.")

if __name__ == "__main__":
    # Ensure our destination directory exists before writing
    os.makedirs("./Ollama/models", exist_ok=True)
    target_output = "./Ollama/models/symoneural-coder_32b.gguf"
    build_32b_from_scratch(target_output)
