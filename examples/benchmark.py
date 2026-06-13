#!/usr/bin/env python3
"""Benchmark MetalLLM performance"""

import sys
import os
import time

build_dir = os.path.join(os.path.dirname(__file__), '..', 'build')
sys.path.insert(0, os.path.join(build_dir, 'python'))

import metal_llm

def main():
    model_path = sys.argv[1] if len(sys.argv) > 1 else "models/tinyllama-1.1b-chat-v1.0.Q4_0.gguf"

    print("MetalLLM Performance Benchmark")
    print("=" * 60)

    model = metal_llm.Model(model_path)
    print(f"Device: {model.device_name()}")
    config = model.config()
    print(f"Model: {config['name']} ({config['num_layers']} layers, {config['hidden_size']} hidden)")
    print()

    # Test different prompt lengths
    print(f"{'Prompt Len':<12} {'Prefill ms':<12} {'Prefill tok/s':<14} {'Decode ms':<11} {'Decode tok/s'}")
    print("-" * 60)

    for prompt_len in [1, 2, 4, 8, 16]:
        tokens = [1] + [15043] * (prompt_len - 1)
        bench = model.benchmark(tokens, num_runs=3)
        print(f"{prompt_len:<12} {bench['prefill_ms']:<12} "
              f"{bench['prefill_tokens_per_sec']:<14.1f} "
              f"{bench['decode_ms']:<11} "
              f"{bench['decode_tokens_per_sec']:.1f}")

    print()

    # Generation speed test
    print("Generation Speed Test (30 tokens):")
    prompt = [1, 15043]
    start = time.time()
    tokens = model.generate(prompt, max_tokens=30, temperature=0.0)
    elapsed = time.time() - start
    print(f"  Total time: {elapsed:.2f}s")
    print(f"  Tokens generated: {len(tokens)}")
    print(f"  Throughput: {len(tokens) / elapsed:.1f} tokens/sec")

if __name__ == "__main__":
    main()