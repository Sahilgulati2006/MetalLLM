#!/usr/bin/env python3
"""Interactive chat with MetalLLM"""

import sys
import os
import time

build_dir = os.path.join(os.path.dirname(__file__), '..', 'build', 'python', 'metal_llm')
sys.path.insert(0, build_dir)

import _metal_llm as metal_llm

def main():
    model_path = sys.argv[1] if len(sys.argv) > 1 else "../models/tinyllama-1.1b-chat-v1.0.Q4_0.gguf"

    print("=" * 50)
    print("  MetalLLM Interactive Chat")
    print("=" * 50)
    print()

    # Load model
    print(f"Loading model: {model_path}")
    model = metal_llm.Model(model_path)
    print(f"Device: {model.device_name()}")
    print()

    # Show tokenizer info
    tok_info = model.tokenizer_info()
    print(f"Tokenizer: {tok_info['vocab_size']} tokens")
    print()

    # Test encode/decode
    test_text = "Hello, how are you?"
    tokens = model.encode(test_text)
    decoded = model.decode_text(tokens)
    print(f"Encode test: '{test_text}'")
    print(f"  Tokens: {tokens}")
    print(f"  Decoded: '{decoded}'")
    print()

    # Chat loop
    print("Type your message (or 'quit' to exit):")
    print("-" * 50)

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if user_input.lower() in ['quit', 'exit', 'q']:
            print("Bye!")
            break

        if not user_input:
            continue

        # Generate response
        model.reset()
        start = time.time()
        response = model.generate_text(
            user_input,
            max_tokens=100,
            temperature=0.7,
            top_k=40,
            top_p=0.9
        )
        elapsed = time.time() - start

        print(f"Assistant: {response}")
        print(f"  ({elapsed:.2f}s)")

if __name__ == "__main__":
    main()