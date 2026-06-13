#!/usr/bin/env python3
"""MetalLLM Server: OpenAI-compatible API for local LLM inference"""

import sys
import os
import time
import json
import uuid
from typing import Optional, List

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

# Add build directory to path
build_dir = os.path.join(os.path.dirname(__file__), '..', 'build', 'python', 'metal_llm')
sys.path.insert(0, build_dir)

import _metal_llm as metal_llm

# ═══════════════════════════════════════════
# App setup
# ═══════════════════════════════════════════
app = FastAPI(
    title="MetalLLM",
    description="Apple Silicon LLM Inference Server",
    version="0.1.0"
)

# Global model instance
model: Optional[metal_llm.Model] = None
model_name: str = ""

# ═══════════════════════════════════════════
# Request/Response Models (OpenAI-compatible)
# ═══════════════════════════════════════════

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatCompletionRequest(BaseModel):
    model: str = "tinyllama"
    messages: List[ChatMessage]
    max_tokens: int = 128
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 40
    stream: bool = False
    stop: Optional[List[str]] = None

class CompletionRequest(BaseModel):
    model: str = "tinyllama"
    prompt: str
    max_tokens: int = 128
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 40
    stream: bool = False

class ModelLoadRequest(BaseModel):
    model_path: str

class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int

class Choice(BaseModel):
    index: int
    message: ChatMessage
    finish_reason: str

class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[Choice]
    usage: Usage

# ═══════════════════════════════════════════
# Simple tokenizer (token IDs for now)
# In production, you'd use sentencepiece/tiktoken
# ═══════════════════════════════════════════

def simple_encode(text: str) -> List[int]:
    """Very basic encoding - BOS + hash-based token IDs.
    In a real implementation, use the model's tokenizer."""
    tokens = [1]  # BOS
    # Simple word-level hashing (placeholder)
    words = text.split()
    for word in words:
        token_id = (hash(word) % 31998) + 1  # Map to valid token range
        tokens.append(token_id)
    return tokens

def simple_decode(token_ids: List[int]) -> str:
    """Placeholder decode - just show token IDs.
    In a real implementation, use the model's tokenizer."""
    # Filter out special tokens
    filtered = [t for t in token_ids if t > 2]
    return f"[tokens: {filtered}]"

# ═══════════════════════════════════════════
# API Endpoints
# ═══════════════════════════════════════════

@app.get("/")
async def root():
    return {
        "name": "MetalLLM",
        "version": "0.1.0",
        "status": "running",
        "model_loaded": model is not None,
        "model_name": model_name
    }

@app.get("/v1/models")
async def list_models():
    models = []
    if model is not None:
        models.append({
            "id": model_name,
            "object": "model",
            "owned_by": "local",
            "created": int(time.time())
        })
    return {"object": "list", "data": models}

@app.post("/v1/models/load")
async def load_model(request: ModelLoadRequest):
    global model, model_name

    if not os.path.exists(request.model_path):
        raise HTTPException(status_code=404, detail=f"Model file not found: {request.model_path}")

    try:
        start = time.time()
        model = metal_llm.Model(request.model_path)
        load_time = time.time() - start
        model_name = os.path.basename(request.model_path)

        config = model.config()
        return {
            "status": "loaded",
            "model": model_name,
            "load_time_ms": int(load_time * 1000),
            "device": model.device_name(),
            "config": config
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="No model loaded. POST /v1/models/load first.")

    # Convert messages to token IDs
    # Combine all messages into a prompt
    prompt_text = ""
    for msg in request.messages:
        if msg.role == "system":
            prompt_text += f"System: {msg.content}\n"
        elif msg.role == "user":
            prompt_text += f"User: {msg.content}\n"
        elif msg.role == "assistant":
            prompt_text += f"Assistant: {msg.content}\n"
    prompt_text += "Assistant:"

    prompt_tokens = simple_encode(prompt_text)

    # Generate
    start = time.time()
    model.reset()

    if request.stream:
        return StreamingResponse(
            stream_chat_response(prompt_tokens, request),
            media_type="text/event-stream"
        )

    generated = model.generate(
        prompt_tokens,
        max_tokens=request.max_tokens,
        temperature=request.temperature,
        top_k=request.top_k,
        top_p=request.top_p,
    )
    gen_time = time.time() - start

    response_text = simple_decode(generated)

    response = ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4().hex[:8]}",
        created=int(time.time()),
        model=request.model,
        choices=[
            Choice(
                index=0,
                message=ChatMessage(role="assistant", content=response_text),
                finish_reason="stop" if (len(generated) > 0 and generated[-1] == 2) else "length"
            )
        ],
        usage=Usage(
            prompt_tokens=len(prompt_tokens),
            completion_tokens=len(generated),
            total_tokens=len(prompt_tokens) + len(generated)
        )
    )
    return response

async def stream_chat_response(prompt_tokens, request):
    """Stream tokens as SSE events (OpenAI-compatible)"""
    response_id = f"chatcmpl-{uuid.uuid4().hex[:8]}"

    # Prefill
    model.reset()
    logits = model.prefill(prompt_tokens)

    # Sample first token
    # Simple argmax for streaming demo
    import numpy as np

    for i in range(request.max_tokens):
        # Get next token (greedy for simplicity in streaming)
        token_id = logits.index(max(logits)) if request.temperature == 0 else \
                   int(max(range(len(logits)), key=lambda x: logits[x]))

        if token_id == 2:  # EOS
            # Send stop event
            data = {
                "id": response_id,
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": request.model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]
            }
            yield f"data: {json.dumps(data)}\n\n"
            yield "data: [DONE]\n\n"
            return

        # Send token event
        data = {
            "id": response_id,
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": request.model,
            "choices": [{
                "index": 0,
                "delta": {"content": f" [{token_id}]"},
                "finish_reason": None
            }]
        }
        yield f"data: {json.dumps(data)}\n\n"

        # Decode next
        logits = model.decode(token_id)

    # Max tokens reached
    data = {
        "id": response_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": request.model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]
    }
    yield f"data: {json.dumps(data)}\n\n"
    yield "data: [DONE]\n\n"

@app.post("/v1/completions")
async def completions(request: CompletionRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="No model loaded.")

    prompt_tokens = simple_encode(request.prompt)

    model.reset()
    start = time.time()
    generated = model.generate(
        prompt_tokens,
        max_tokens=request.max_tokens,
        temperature=request.temperature,
        top_k=request.top_k,
        top_p=request.top_p,
    )
    gen_time = time.time() - start

    return {
        "id": f"cmpl-{uuid.uuid4().hex[:8]}",
        "object": "text_completion",
        "created": int(time.time()),
        "model": request.model,
        "choices": [{
            "text": simple_decode(generated),
            "index": 0,
            "finish_reason": "stop" if (len(generated) > 0 and generated[-1] == 2) else "length"
        }],
        "usage": {
            "prompt_tokens": len(prompt_tokens),
            "completion_tokens": len(generated),
            "total_tokens": len(prompt_tokens) + len(generated)
        }
    }

@app.get("/v1/benchmark")
async def benchmark():
    if model is None:
        raise HTTPException(status_code=503, detail="No model loaded.")

    tokens = [1, 15043, 29892, 920, 526]
    bench = model.benchmark(tokens, num_runs=3)
    config = model.config()

    return {
        "model": model_name,
        "device": model.device_name(),
        "config": config,
        "benchmark": bench,
        "cache": model.cache_info()
    }

@app.post("/v1/reset")
async def reset_cache():
    if model is None:
        raise HTTPException(status_code=503, detail="No model loaded.")
    model.reset()
    return {"status": "cache_reset"}

# ═══════════════════════════════════════════
# Startup: auto-load model if env var set
# ═══════════════════════════════════════════

@app.on_event("startup")
async def startup():
    global model, model_name
    model_path = os.environ.get("METAL_LLM_MODEL")
    if model_path and os.path.exists(model_path):
        print(f"Auto-loading model: {model_path}")
        model = metal_llm.Model(model_path)
        model_name = os.path.basename(model_path)
        print(f"Model loaded: {model_name}")
        print(f"Device: {model.device_name()}")

# ═══════════════════════════════════════════
# Run
# ═══════════════════════════════════════════

if __name__ == "__main__":
    import uvicorn

    # Check for model path argument
    if len(sys.argv) > 1:
        os.environ["METAL_LLM_MODEL"] = sys.argv[1]

    print("=" * 50)
    print("  MetalLLM Server")
    print("  OpenAI-compatible API on http://localhost:8000")
    print("=" * 50)
    print()

    uvicorn.run(app, host="0.0.0.0", port=8000)