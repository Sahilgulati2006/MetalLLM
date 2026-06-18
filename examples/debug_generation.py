#!/usr/bin/env python3
"""Debug generation quality"""

import sys, os
build_dir = os.path.join(os.path.dirname(__file__), '..', 'build', 'python', 'metal_llm')
sys.path.insert(0, build_dir)
import _metal_llm as metal_llm

model_path = sys.argv[1] if len(sys.argv) > 1 else "models/tinyllama-1.1b-chat-v1.0.Q4_0.gguf"
model = metal_llm.Model(model_path)

print("=== Generation Quality Debug ===\n")

# Test 1: Does greedy generation repeat?
print("Test 1: Greedy (temp=0) - checking for repetition")
model.reset()
tokens = model.encode("Hello")
generated = model.generate(tokens, max_tokens=20, temperature=0.0)
text = model.decode_text(generated)
print(f"  Input: 'Hello'")
print(f"  Output tokens: {generated}")
print(f"  Output text: '{text}'")
print()

# Test 2: Check top logits after BOS
print("Test 2: Top tokens after BOS")
model.reset()
logits = model.prefill([1])  # Just BOS
# Get top 10
indexed = sorted(enumerate(logits), key=lambda x: -x[1])[:10]
print("  Top 10 after BOS:")
for idx, score in indexed:
    token_text = model.decode_text([idx])
    print(f"    {idx:6d} ({score:8.3f}): '{token_text}'")
print()

# Test 3: Check after "The"
print("Test 3: Top tokens after 'The'")
model.reset()
tokens = model.encode("The")
logits = model.prefill(tokens)
indexed = sorted(enumerate(logits), key=lambda x: -x[1])[:10]
print("  Top 10 after 'The':")
for idx, score in indexed:
    token_text = model.decode_text([idx])
    print(f"    {idx:6d} ({score:8.3f}): '{token_text}'")
print()

# Test 4: Short greedy continuations
print("Test 4: Short greedy continuations")
prompts = ["The", "I am", "Hello,", "1 + 1 ="]
for p in prompts:
    model.reset()
    tokens = model.encode(p)
    gen = model.generate(tokens, max_tokens=10, temperature=0.0)
    text = model.decode_text(gen)
    print(f"  '{p}' → '{text}'")



import numpy as np

# Check 1: Does the embedding lookup work?
tokens = [1, 15043]  # BOS + "Hello"
logits = model.forward(tokens)
logits_arr = np.array(logits)
print(f"Logit stats: min={logits_arr.min():.3f} max={logits_arr.max():.3f} std={logits_arr.std():.3f}")
print(f"Top 5 tokens: {np.argsort(logits_arr)[-5:][::-1].tolist()}")

# Check 2: Single BOS token — what does the model predict?
logits_bos = model.forward([1])
logits_bos = np.array(logits_bos)
print(f"\nAfter BOS only:")
print(f"Logit stats: min={logits_bos.min():.3f} max={logits_bos.max():.3f} std={logits_bos.std():.3f}")
top5 = np.argsort(logits_bos)[-5:][::-1]
for t in top5:
    print(f"  {t}: {logits_bos[t]:.3f}")


import numpy as np

# Forward BOS only — single token, single layer worth of computation
logits = np.array(model.forward([1]))
print(f"BOS logit std: {logits.std():.3f}  max: {logits.max():.3f}")
# Expected working: std ~4.5, max ~18
# Yours: std=1.46, max=7.71 → exactly 3.07x too small

# 3x compression ratio is suspicious — check if hidden_size is
# being treated as 3*hidden somewhere, dividing RMS by sqrt(3)
# sqrt(3) = 1.732, your ratio is ~3.07x in std = ~1.75x in scale
# That's sqrt(3) !! 

# Check: is hidden_dim being passed correctly?
# rmsnorm divides by sqrt(mean(x^2) + eps)
# If hidden_dim is 3x too large, RMS = sqrt(sum/3N) instead of sqrt(sum/N)
# Output gets multiplied by sqrt(3) in denominator → values 1/sqrt(3) = 0.577x smaller
# Over 22 layers this compounds
print(f"Scale ratio from expected: {logits.std() / 4.5:.3f}")
print(f"sqrt(hidden/actual): {(2048/logits.std()**2):.1f}")

import numpy as np

# Test rmsnorm in isolation by checking a single-layer forward
# with a known input

# What's the embedding vector magnitude?
# Token 1 (BOS) embedding should have RMS ~1.0 after norm
# We can infer this from the logit scale

# The real test: does logit std scale linearly with num layers?
# If rmsnorm is broken, deeper models will be MORE broken

# Quick proxy: compare forward([1]) vs forward([1, 1])
l1 = np.array(model.forward([1]))       # 1 token
l2 = np.array(model.forward([1, 1]))    # 2 tokens (uses last token's logits)

print(f"1-token std:  {l1.std():.4f}")
print(f"2-token std:  {l2.std():.4f}")
print(f"Ratio:        {l2.std()/l1.std():.4f}")

# Also: what are the raw embedding magnitudes?
# If you can expose it, check token_embd for token 1:
# expected RMS of embedding ~0.02-0.05 for TinyLlama (small init)

l_bos_bos = np.array(model.forward([1, 1]))
l_bos_the = np.array(model.forward([1, 450]))
print(f"[BOS,BOS] std: {l_bos_bos.std():.4f}  top: {np.argsort(l_bos_bos)[-3:][::-1].tolist()}")
print(f"[BOS,The] std: {l_bos_the.std():.4f}  top: {np.argsort(l_bos_the)[-3:][::-1].tolist()}")