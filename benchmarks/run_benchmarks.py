#!/usr/bin/env python3
"""MetalLLM Comprehensive Benchmark Suite"""

import sys
import os
import time
import json

build_dir = os.path.join(os.path.dirname(__file__), '..', 'build', 'python', 'metal_llm')
sys.path.insert(0, build_dir)

import _metal_llm as metal_llm

def format_table(headers, rows, col_widths=None):
    if col_widths is None:
        col_widths = [max(len(str(h)), max(len(str(r[i])) for r in rows)) + 2 for i, h in enumerate(headers)]
    sep = "+" + "+".join("-" * w for w in col_widths) + "+"
    header_row = "|" + "|".join(str(h).center(w) for h, w in zip(headers, col_widths)) + "|"
    lines = [sep, header_row, sep]
    for row in rows:
        lines.append("|" + "|".join(str(r).center(w) for r, w in zip(row, col_widths)) + "|")
    lines.append(sep)
    return "\n".join(lines)

def benchmark_prefill(model, lengths, num_runs=3):
    """Benchmark prefill at different sequence lengths"""
    results = []
    for length in lengths:
        tokens = [1] + [15043] * (length - 1)
        times = []
        for _ in range(num_runs):
            model.reset()
            start = time.time()
            model.prefill(tokens)
            elapsed = (time.time() - start) * 1000
            times.append(elapsed)
        avg_ms = sum(times) / len(times)
        tok_per_sec = length * 1000.0 / avg_ms
        results.append((length, f"{avg_ms:.1f}", f"{tok_per_sec:.1f}"))
    return results

def benchmark_decode(model, context_lengths, num_decode=20, num_runs=3):
    """Benchmark decode speed at different context lengths"""
    results = []
    for ctx_len in context_lengths:
        tokens = [1] + [15043] * (ctx_len - 1)
        model.reset()
        logits = model.prefill(tokens)

        times = []
        token = logits.index(max(logits))
        for _ in range(num_decode):
            start = time.time()
            logits = model.decode(token)
            elapsed = (time.time() - start) * 1000
            times.append(elapsed)
            token = logits.index(max(logits))

        avg_ms = sum(times) / len(times)
        tok_per_sec = 1000.0 / avg_ms
        results.append((ctx_len, f"{avg_ms:.1f}", f"{tok_per_sec:.1f}"))
    return results

def benchmark_generation(model, prompts, max_tokens=50):
    """Benchmark end-to-end generation"""
    results = []
    for prompt_text in prompts:
        tokens = model.encode(prompt_text)
        model.reset()

        start = time.time()
        generated = model.generate(tokens, max_tokens=max_tokens, temperature=0.0)
        elapsed = time.time() - start

        total_tokens = len(generated)
        tok_per_sec = total_tokens / elapsed if elapsed > 0 else 0
        output = model.decode_text(generated[:20])  # First 20 tokens of output

        results.append({
            "prompt": prompt_text[:30],
            "prompt_tokens": len(tokens),
            "generated_tokens": total_tokens,
            "total_time_ms": int(elapsed * 1000),
            "tokens_per_sec": round(tok_per_sec, 1),
            "output_preview": output[:60]
        })
    return results

def benchmark_memory(model):
    """Report memory usage"""
    config = model.config()
    cache = model.cache_info()

    hidden = config["hidden_size"]
    layers = config["num_layers"]
    vocab = config["vocab_size"]
    ffn = config["intermediate_size"]
    kv_heads = config["num_kv_heads"]
    head_dim = config["head_dim"]

    # Estimate weight memory (F32 after dequant)
    per_layer = (hidden * hidden * 2 + hidden * kv_heads * head_dim * 2 +  # QKV + O
                 hidden * ffn * 3 +  # gate, up, down
                 hidden * 2) * 4  # norms (small)
    embedding = vocab * hidden * 4
    total_weights = layers * per_layer + embedding * 2

    return {
        "weights_mb": round(total_weights / (1024 * 1024), 1),
        "kv_cache_mb": round(cache["cache_mb"], 1),
        "total_estimated_mb": round((total_weights / (1024 * 1024)) + cache["cache_mb"], 1)
    }

def main():
    model_path = sys.argv[1] if len(sys.argv) > 1 else "models/tinyllama-1.1b-chat-v1.0.Q4_0.gguf"

    print()
    print("=" * 70)
    print("              MetalLLM BENCHMARK SUITE")
    print("=" * 70)
    print()

    # Load model
    print(f"Loading model: {model_path}")
    start = time.time()
    model = metal_llm.Model(model_path)
    load_time = time.time() - start

    config = model.config()
    print(f"Model: {config['name']}")
    print(f"Device: {model.device_name()}")
    print(f"Load time: {load_time:.2f}s")
    print(f"Parameters: {config['num_layers']}L, {config['hidden_size']}H, {config['num_attention_heads']}A")
    print(f"Vocab: {config['vocab_size']}, Context: {config['context_length']}")
    print()

    # ═══════════════════════════════════════════
    # 1. PREFILL BENCHMARK
    # ═══════════════════════════════════════════
    print("-" * 70)
    print("  1. PREFILL PERFORMANCE (prompt processing)")
    print("-" * 70)
    print()

    prefill_results = benchmark_prefill(model, [1, 2, 4, 8, 16, 32, 64], num_runs=3)
    print(format_table(
        ["Seq Length", "Time (ms)", "Tokens/sec"],
        prefill_results
    ))
    print()

    # ═══════════════════════════════════════════
    # 2. DECODE BENCHMARK
    # ═══════════════════════════════════════════
    print("-" * 70)
    print("  2. DECODE PERFORMANCE (token generation)")
    print("-" * 70)
    print()

    decode_results = benchmark_decode(model, [4, 16, 32, 64, 128], num_decode=10, num_runs=1)
    print(format_table(
        ["Context Len", "ms/token", "Tokens/sec"],
        decode_results
    ))
    print()

    # ═══════════════════════════════════════════
    # 3. END-TO-END GENERATION
    # ═══════════════════════════════════════════
    print("-" * 70)
    print("  3. END-TO-END GENERATION")
    print("-" * 70)
    print()

    prompts = [
        "Hello",
        "The meaning of life is",
        "Once upon a time in a land far away",
        "Write a Python function that",
    ]

    gen_results = benchmark_generation(model, prompts, max_tokens=30)
    for r in gen_results:
        print(f"  Prompt: \"{r['prompt']}...\"")
        print(f"    Tokens: {r['prompt_tokens']} prompt + {r['generated_tokens']} generated")
        print(f"    Time: {r['total_time_ms']} ms ({r['tokens_per_sec']} tok/s)")
        print(f"    Output: \"{r['output_preview']}...\"")
        print()

    # ═══════════════════════════════════════════
    # 4. MEMORY USAGE
    # ═══════════════════════════════════════════
    print("-" * 70)
    print("  4. MEMORY USAGE")
    print("-" * 70)
    print()

    mem = benchmark_memory(model)
    print(f"  Model weights (F32 in GPU): {mem['weights_mb']} MB")
    print(f"  KV Cache (allocated):       {mem['kv_cache_mb']} MB")
    print(f"  Total estimated:            {mem['total_estimated_mb']} MB")
    print()

    # ═══════════════════════════════════════════
    # 5. TOKENIZER TEST
    # ═══════════════════════════════════════════
    print("-" * 70)
    print("  5. TOKENIZER VERIFICATION")
    print("-" * 70)
    print()

    test_strings = [
        "Hello, world!",
        "The quick brown fox jumps over the lazy dog.",
        "Machine learning is fascinating.",
        "1 + 1 = 2",
    ]

    for text in test_strings:
        tokens = model.encode(text)
        decoded = model.decode_text(tokens[1:])  # Skip BOS for display
        print(f"  Input:   \"{text}\"")
        print(f"  Tokens:  {tokens} ({len(tokens)} tokens)")
        print(f"  Decoded: \"{decoded}\"")
        print()

    # ═══════════════════════════════════════════
    # SUMMARY
    # ═══════════════════════════════════════════
    print("=" * 70)
    print("  SUMMARY")
    print("=" * 70)
    print()
    print(f"  Model:          {config['name']}")
    print(f"  Device:         {model.device_name()}")
    print(f"  Load time:      {load_time:.2f}s")
    print(f"  Prefill (16t):  {prefill_results[4][1]} ms ({prefill_results[4][2]} tok/s)")
    print(f"  Decode:         {decode_results[1][1]} ms/tok ({decode_results[1][2]} tok/s)")
    print(f"  Memory:         {mem['total_estimated_mb']} MB total")
    print()
    print("=" * 70)

    # Save results to JSON
    output = {
        "model": config,
        "device": model.device_name(),
        "load_time_s": round(load_time, 2),
        "prefill": [{"seq_len": int(r[0]), "ms": float(r[1]), "tok_per_sec": float(r[2])} for r in prefill_results],
        "decode": [{"context_len": int(r[0]), "ms_per_token": float(r[1]), "tok_per_sec": float(r[2])} for r in decode_results],
        "generation": gen_results,
        "memory": mem
    }

    results_path = os.path.join(os.path.dirname(__file__), "results.json")
    with open(results_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"  Results saved to: {results_path}")
    print()

if __name__ == "__main__":
    main()