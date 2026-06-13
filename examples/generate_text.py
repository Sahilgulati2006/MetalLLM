#!/usr/bin/env python3
"""Example: Generate text with MetalLLM"""

import sys
import os
import time

# Add build output directory to path
build_dir = os.path.join(os.path.dirname(__file__), '..', 'build', 'python', 'metal_llm')
sys.path.insert(0, build_dir)

import _metal_llm as metal_llm

def main():
    model_path = sys.argv[1] if len(sys.argv) > 1 else "../models/tinyllama-1.1b-chat-v1.0.Q4_0.gguf"

    print("=" * 50)
    print("  MetalLLM Text Generation")
    print("=" * 50)
    print()

    # Load model
    print(f"Loading model: {model_path}")
    start = time.time()
    model = metal_llm.Model(model_path)
    load_time = time.time() - start
    print(f"Loaded in {load_time:.1f}s")
    print(f"Device: {model.device_name()}")
    print()

    # Print config
    config = model.config()
    print("Model Config:")
    for key, val in config.items():
        print(f"  {key}: {val}")
    print()

    # Benchmark
    print("Running benchmark...")
    prompt_tokens = [1, 15043, 29892, 920, 526, 366]
    bench = model.benchmark(prompt_tokens, num_runs=3)
    print(f"  Prefill ({bench['prompt_length']} tokens): {bench['prefill_ms']} ms")
    print(f"  Prefill throughput: {bench['prefill_tokens_per_sec']:.1f} tok/s")
    print(f"  Decode: {bench['decode_ms']} ms/token")
    print(f"  Decode throughput: {bench['decode_tokens_per_sec']:.1f} tok/s")
    print()

    # Generate (greedy)
    print("Generating (greedy, 20 tokens)...")
    prompt = [1, 15043]  # BOS + "Hello"
    start = time.time()
    generated = model.generate(prompt, max_tokens=20, temperature=0.0)
    gen_time = time.time() - start
    print(f"  Generated {len(generated)} tokens in {gen_time:.2f}s")
    print(f"  Speed: {len(generated) / gen_time:.1f} tok/s")
    print(f"  Token IDs: {generated}")
    print()

    # Generate with sampling
    print("Generating (temp=0.8, 20 tokens)...")
    model.reset()
    generated = model.generate(prompt, max_tokens=20, temperature=0.8, top_k=40, top_p=0.9)
    print(f"  Token IDs: {generated}")
    print()

    # Cache info
    cache = model.cache_info()
    print(f"Cache: {cache['current_pos']} positions, {cache['cache_mb']:.1f} MB")
    print("\nDone!")

if __name__ == "__main__":
    main()