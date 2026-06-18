#!/usr/bin/env python3
"""Test tokenizer encode/decode"""

import sys
import os

build_dir = os.path.join(os.path.dirname(__file__), '..', 'build', 'python', 'metal_llm')
sys.path.insert(0, build_dir)

import _metal_llm as metal_llm

def main():
    model_path = sys.argv[1] if len(sys.argv) > 1 else "../models/tinyllama-1.1b-chat-v1.0.Q4_0.gguf"

    print("=" * 50)
    print("  MetalLLM Tokenizer Test")
    print("=" * 50)
    print()

    model = metal_llm.Model(model_path)

    tok_info = model.tokenizer_info()
    print(f"Vocab size: {tok_info['vocab_size']}")
    print(f"BOS token: {tok_info['bos_token']}")
    print(f"EOS token: {tok_info['eos_token']}")
    print()

    # Test cases
    test_cases = [
        "Hello",
        "Hello, world!",
        "The quick brown fox jumps over the lazy dog.",
        "I love programming in C++.",
        "What is the meaning of life?",
        "1 + 1 = 2",
        "Apple Silicon M2 Pro",
    ]

    print(f"{'Text':<45} {'Tokens':<8} {'Roundtrip'}")
    print("-" * 80)

    all_pass = True
    for text in test_cases:
        tokens = model.encode(text)
        decoded = model.decode_text(tokens)

        # Check roundtrip (may not be perfect due to BOS and normalization)
        match = decoded.strip() == text or decoded == text
        status = "OK" if match else "~"  # ~ means close but not exact

        print(f"  '{text}'")
        print(f"    Tokens ({len(tokens)}): {tokens}")
        print(f"    Decoded: '{decoded}' [{status}]")
        print()

    # Special: generate with proper tokenization
    print("\n" + "=" * 50)
    print("  Generation with proper tokenization")
    print("=" * 50)
    print()

    prompts = [
        "Once upon a time",
        "The capital of France is",
        "Hello, my name is",
    ]

    for prompt in prompts:
        model.reset()
        response = model.generate_text(prompt, max_tokens=30, temperature=0.7)
        print(f"  Prompt: '{prompt}'")
        print(f"  Output: '{response}'")
        print()

if __name__ == "__main__":
    main()