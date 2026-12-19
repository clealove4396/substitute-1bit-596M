#!/usr/bin/env python3
"""Minimal reference runner for substitute-1bit-596M (Apache-2.0).

Model derived from Qwen/Qwen3-0.6B; see README.md and LICENSE.
Reads the local NPZ checkpoint and local Qwen3 config/tokenizer only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent


def resolve_device(requested: str) -> str:
    value = (requested or "auto").strip().lower()
    if value == "cpu":
        return "cpu"
    if value == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available; use --device cpu.")
        return "cuda"
    if value not in ("auto", ""):
        raise ValueError("device must be one of: auto, cpu, cuda")
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model(weights_path: Path, config_dir: Path, factor: float, requested_device: str):
    """Decode 1-bit signs with scale * factor directly into the BF16 model parameters."""
    if not weights_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {weights_path}")
    if not (config_dir / "config.json").is_file():
        raise FileNotFoundError(f"config.json not found in: {config_dir}")

    dtype = torch.bfloat16
    data = np.load(weights_path, allow_pickle=True)
    meta = json.loads(str(data["__meta_json__"][0]))
    tokenizer = AutoTokenizer.from_pretrained(str(config_dir), local_files_only=True)
    config = AutoConfig.from_pretrained(str(config_dir), local_files_only=True)
    try:
        model = AutoModelForCausalLM.from_config(config, dtype=dtype)
    except TypeError:  # transformers versions before the dtype= rename
        model = AutoModelForCausalLM.from_config(config, torch_dtype=dtype)

    named_parameters = dict(model.named_parameters())
    loaded = set()
    chunk_bits = 8 * 1024 * 1024  # multiple of 8 bits; ~32 MB float32 scratch
    with torch.no_grad():
        for name, info in meta["tensors"].items():
            key = info["key"]
            shape = tuple(info["shape"])
            param = named_parameters.get(name)
            if param is None:
                raise KeyError(f"Checkpoint tensor has no matching model parameter: {name}")
            if tuple(param.shape) != shape:
                raise ValueError(f"Shape mismatch for {name}: model {tuple(param.shape)} vs checkpoint {shape}")
            if info["type"] == "1bit":
                scale = float(data[f"{key}__s"][0]) * factor
                numel = int(info["numel"])
                packed = data[f"{key}__p"]
                flat = param.data.reshape(-1)
                for start in range(0, numel, chunk_bits):
                    end = min(start + chunk_bits, numel)
                    count = end - start
                    bits = np.unpackbits(np.asarray(packed[start // 8 : (end + 7) // 8]), count=count)
                    chunk = torch.from_numpy(bits).to(torch.float32)
                    chunk.mul_(2.0 * scale).sub_(scale)
                    flat[start:end].copy_(chunk.to(dtype))
                    del bits, chunk
                del packed, flat
            else:
                raw = torch.from_numpy(data[f"{key}__raw"]).to(dtype).reshape(shape)
                param.data.copy_(raw)
                del raw
            loaded.add(name)

    if meta.get("tied_lm_head") and hasattr(model, "lm_head") and hasattr(model, "model"):
        if hasattr(model.model, "embed_tokens"):
            model.lm_head.weight = model.model.embed_tokens.weight
    missing = [
        name
        for name, _ in model.named_parameters()
        if name not in loaded and not (meta.get("tied_lm_head") and name == "lm_head.weight")
    ]
    if missing:
        raise RuntimeError(f"Model parameters missing from checkpoint: {missing[:8]}")
    del named_parameters, loaded, data

    device = resolve_device(requested_device)
    if device == "cuda":
        model = model.to("cuda")
    model.eval()
    return model, tokenizer, device


def main() -> int:
    parser = argparse.ArgumentParser(description="Reference runner for substitute-1bit-596M")
    parser.add_argument("--weights", type=Path, default=HERE / "substitute-1bit-596M.npz")
    parser.add_argument("--config", type=Path, default=HERE, help="directory with Qwen3 config/tokenizer files")
    parser.add_argument("--prompt", default="你好，请用一句话介绍你自己。")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--factor", type=float, default=0.5, help="decode-time scale factor (v2 default: 0.5)")
    parser.add_argument("--temperature", type=float, default=0.0, help="0 = greedy decoding")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=os.environ.get("QWEN3_DEVICE", "auto"), help="auto, cpu or cuda")
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be >= 1")

    started = time.time()
    try:
        model, tokenizer, device = load_model(args.weights, args.config, args.factor, args.device)
    except Exception as exc:
        print(f"Failed to load model: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    loaded_at = time.time()

    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer(rendered, return_tensors="pt").to(device)
    prompt_tokens = int(inputs["input_ids"].shape[1])
    gen_kwargs = dict(inputs)
    gen_kwargs.update(max_new_tokens=args.max_new_tokens, pad_token_id=tokenizer.eos_token_id)
    if args.temperature > 0.0:
        torch.manual_seed(args.seed)
        gen_kwargs.update(do_sample=True, temperature=args.temperature, top_p=0.9, top_k=50)
    else:
        gen_kwargs.update(do_sample=False)
    with torch.inference_mode():
        out_ids = model.generate(**gen_kwargs)
    reply = tokenizer.decode(out_ids[0, prompt_tokens:], skip_special_tokens=True).strip()

    print(
        "[substitute-1bit-596M] device=%s factor=%s prompt_tokens=%d new_tokens=%d load=%.1fs total=%.1fs"
        % (device, args.factor, prompt_tokens, int(out_ids.shape[1]) - prompt_tokens, loaded_at - started, time.time() - started)
    )
    print(f"Prompt: {args.prompt}")
    print(f"Reply: {reply}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
