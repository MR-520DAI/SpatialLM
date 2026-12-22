"""Offline conversion of SpatialLM 1.1 safetensors. No torch, GPU or model code needed."""
import argparse
import json
from pathlib import Path

import gguf
import numpy as np
from jinja2.sandbox import ImmutableSandboxedEnvironment


def read_weights(folder):
    weights = {}
    for file in folder.glob("*.safetensors"):
        with file.open("rb") as f:
            size = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(size))
        header.pop("__metadata__", None)
        for name, info in header.items():
            dtype = {"F32": "<f4", "F16": "<f2"}[info["dtype"]]
            weights[name] = np.memmap(file, dtype, "r", offset=8+size+info["data_offsets"][0],
                                      shape=tuple(info["shape"]))
    return weights


def prompts(src, out, is_llama):
    spec = json.loads((src / "tokenizer_config.json").read_text("utf8"))
    template = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(spec["chat_template"])
    code = (Path(__file__).resolve().parents[1] / "code_template.txt").read_text("utf8")
    for mode, objects in [("arch", "walls, doors, windows"), ("all", "walls, doors, windows, boxes"),
                          ("object", "boxes")]:
        prompt = f"<|point_start|><|point_pad|><|point_end|>Detect {objects}. The reference code is as followed: {code}"
        messages = [{"role": "user", "content": prompt}]
        if not is_llama:
            messages.insert(0, {"role": "system", "content": "You are a helpful assistant."})
        text = template.render(messages=messages, add_generation_prompt=True,
                               bos_token=spec["bos_token"], eos_token=spec["eos_token"])
        (out / (mode + ".prompt")).write_bytes(text.encode())


def decoder(src, out, cfg, weights, is_llama):
    arch = gguf.MODEL_ARCH.LLAMA if is_llama else gguf.MODEL_ARCH.QWEN2
    writer = gguf.GGUFWriter(out / "decoder.gguf", gguf.MODEL_ARCH_NAMES[arch])
    heads, kv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    depth = cfg["num_hidden_layers"]
    width = cfg["hidden_size"] // heads
    writer.add_name(src.name)
    writer.add_context_length(cfg["max_position_embeddings"])
    writer.add_block_count(depth)
    writer.add_embedding_length(cfg["hidden_size"])
    writer.add_feed_forward_length(cfg["intermediate_size"])
    writer.add_head_count(heads)
    writer.add_head_count_kv(kv)
    writer.add_layer_norm_rms_eps(cfg["rms_norm_eps"])
    writer.add_rope_freq_base(cfg["rope_theta"])
    writer.add_rope_dimension_count(width)
    writer.add_file_type(1)

    tok = json.loads((src / "tokenizer.json").read_text("utf8"))
    n = cfg["vocab_size"]
    tokens = [f"[PAD{i}]" for i in range(n)]
    types = [5] * n
    for token, i in tok["model"]["vocab"].items():
        tokens[i], types[i] = token, 1
    for entry in tok["added_tokens"]:
        i = entry["id"]
        tokens[i], types[i] = entry["content"], 3 if entry["special"] else 4
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("llama-bpe" if is_llama else "qwen2")
    writer.add_token_list(tokens)
    writer.add_token_types(types)
    writer.add_token_merges([" ".join(m) if isinstance(m, list) else m for m in tok["model"]["merges"]])
    writer.add_bos_token_id(cfg["bos_token_id"])
    writer.add_eos_token_id(cfg["eos_token_id"][0] if is_llama else cfg["eos_token_id"])
    writer.add_add_bos_token(False)
    if is_llama:
        writer.add_eot_token_id(cfg["eos_token_id"][-1])
        rope = cfg["rope_scaling"]
        cycles = rope["original_max_position_embeddings"] / (
            2 * np.pi * cfg["rope_theta"] ** (np.arange(0, width, 2) / width))
        low, high = rope["low_freq_factor"], rope["high_freq_factor"]
        alpha = np.clip((cycles - low) / (high - low), 0, 1)
        factors = 1 / (alpha + (1-alpha) / rope["factor"])
        writer.add_tensor("rope_freqs.weight", factors.astype("f4"))
    names = gguf.get_tensor_name_map(arch, depth)
    for key, data in weights.items():
        if key.startswith("point_"):
            continue
        name = names.get_name(key, try_suffixes=(".weight", ".bias"))
        if not name:
            raise ValueError(key)
        if is_llama and key.endswith(("q_proj.weight", "k_proj.weight")):
            h = heads if key.endswith("q_proj.weight") else kv
            data = data.reshape(h, 2, width//2, -1).swapaxes(1, 2).reshape(data.shape)
        writer.add_tensor(name, np.asarray(data, dtype="f2" if data.ndim == 2 else "f4", order="C"))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--part", choices=["encoder", "decoder", "both"], default="both")
    args = parser.parse_args()
    src = args.model.resolve()
    out = Path(__file__).resolve().parent / "models" / src.name
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((src / "config.json").read_text("utf8"))
    if cfg["model_type"] not in ("spatiallm_llama", "spatiallm_qwen") or cfg["point_backbone"] != "sonata":
        raise ValueError("Expected a SpatialLM 1.1 Llama or Qwen model")
    is_llama = cfg["model_type"] == "spatiallm_llama"
    weights = read_weights(src)
    prompts(src, out, is_llama)
    if args.part != "encoder":
        decoder(src, out, cfg, weights, is_llama)
    if args.part != "decoder":
        from export_encoder import export
        export(out, cfg, weights)
    print(out)


if __name__ == "__main__":
    main()
