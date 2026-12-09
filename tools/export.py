"""Exports Cohere Transcribe 2.0 Nano for the Metal engine: one weights file, one index, one vocabulary.

    export.py [--out DIR]        (default ~/.cache/cohere-metal/nano)

Downloads the model from Hugging Face on first use (about 0.9 GB, cached in ~/.cache/huggingface) and writes:
  weights.bin   every tensor the engine reads, fp16 (norm weights and the mel tables fp32), each at a 16 KiB boundary
                so the engine can map the file straight into GPU buffers
  index.json    name -> {offset, shape, dtype}, plus the config values the engine needs
  vocab.json    id -> piece, and the ids of special tokens, for the detokenizer

What changes on the way (all exact up to rounding, checked by reference.py):
  - the conv module's BatchNorm folds into the depthwise convolution before it;
  - Q, K and V concatenate into one matrix per attention; gate and up into one per feed-forward;
  - the decoder's cross-attention K and V absorb the encoder->decoder projection (no bias, so the product is exact);
  - the timestamp heads are left out: the engine only transcribes.

Needs the packages in tools/requirements.txt.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

MODEL_ID = "CohereLabs/cohere-transcribe-2.0-nano"
ALIGN = 16384


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default=MODEL_ID, help="HF repo id or local snapshot directory")
    parser.add_argument("--out", type=Path, default=Path.home() / ".cache/cohere-metal/nano")
    args = parser.parse_args()

    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    model = AutoModelForSpeechSeq2Seq.from_pretrained(args.model_dir, dtype=torch.float32).eval()
    processor = AutoProcessor.from_pretrained(args.model_dir)
    sd = {k: v.detach().float() for k, v in model.state_dict().items()}
    enc_cfg, dec_cfg = model.config.encoder_config, model.config.decoder_config

    tensors: dict[str, tuple[np.ndarray, str]] = {}

    def put(name: str, value: torch.Tensor | np.ndarray, dtype: str = "f16") -> None:
        arr = value.numpy() if isinstance(value, torch.Tensor) else value
        arr = np.ascontiguousarray(arr.astype(np.float16 if dtype == "f16" else np.float32))
        if dtype == "f16" and not np.isfinite(arr).all():
            raise ValueError(f"{name} overflows fp16")
        tensors[name] = (arr, dtype)

    # --- mel front end (fp32 tables, taken from the feature extractor itself)
    fe = processor.feature_extractor
    put("mel.filters", fe.mel_filters.contiguous(), "f32")  # [128, 257]
    put("mel.window", torch.hann_window(fe.win_length, periodic=False), "f32")  # [400]

    # --- subsampler
    p = "model.encoder.subsampler."
    put("sub.conv0.w", sd[p + "layers.0.weight"].reshape(256, 9), "f32")
    put("sub.conv0.b", sd[p + "layers.0.bias"], "f32")
    put("sub.dw1.w", sd[p + "layers.2.weight"].reshape(256, 9), "f32")
    put("sub.dw1.b", sd[p + "layers.2.bias"], "f32")
    put("sub.pw1.w", sd[p + "layers.3.weight"].reshape(256, 256))
    put("sub.pw1.b", sd[p + "layers.3.bias"], "f32")
    put("sub.dw2.w", sd[p + "layers.5.weight"].reshape(256, 9), "f32")
    put("sub.dw2.b", sd[p + "layers.5.bias"], "f32")
    put("sub.pw2.w", sd[p + "layers.6.weight"].reshape(256, 256))
    put("sub.pw2.b", sd[p + "layers.6.bias"], "f32")
    # [768, 4096]. PyTorch flattens (channel, mel_bin) as channel * 16 + bin; the engine keeps activations channel-last,
    # so the columns are reordered to bin * 256 + channel.
    put("sub.out.w", sd[p + "linear.weight"].reshape(768, 256, 16).permute(0, 2, 1).reshape(768, 4096))
    put("sub.out.b", sd[p + "linear.bias"], "f32")

    # --- encoder blocks
    for i in range(enc_cfg.num_hidden_layers):
        p = f"model.encoder.layers.{i}."
        o = f"enc.{i}."
        for ff in ("feed_forward1", "feed_forward2"):
            short = "ff1" if ff.endswith("1") else "ff2"
            put(o + short + ".gu.w", torch.cat([sd[p + ff + ".gate_proj.weight"], sd[p + ff + ".up_proj.weight"]]))
            put(o + short + ".gu.b", torch.cat([sd[p + ff + ".gate_proj.bias"], sd[p + ff + ".up_proj.bias"]]), "f32")
            put(o + short + ".down.w", sd[p + ff + ".down_proj.weight"])
            put(o + short + ".down.b", sd[p + ff + ".down_proj.bias"], "f32")
        a = p + "self_attn."
        put(o + "attn.qkv.w", torch.cat([sd[a + "q_proj.weight"], sd[a + "k_proj.weight"], sd[a + "v_proj.weight"]]))
        put(o + "attn.o.w", sd[a + "o_proj.weight"])
        put(o + "attn.o.b", sd[a + "o_proj.bias"], "f32")
        put(o + "attn.qn", sd[a + "q_norm.weight"], "f32")
        put(o + "attn.kn", sd[a + "k_norm.weight"], "f32")
        c = p + "conv."
        put(o + "conv.pw1.w", sd[c + "pointwise_conv1.weight"][:, :, 0])
        put(o + "conv.pw1.b", sd[c + "pointwise_conv1.bias"], "f32")
        # BatchNorm (eval) folded into the depthwise conv: y = (conv(x) - mean) * g / sqrt(var + eps) + beta
        bn = model.model.encoder.layers[i].conv.norm
        scale = sd[c + "norm.weight"] / torch.sqrt(sd[c + "norm.running_var"] + bn.eps)
        put(o + "conv.dw.w", (sd[c + "depthwise_conv.weight"][:, 0, :] * scale[:, None]), "f32")  # [768, 9]
        put(o + "conv.dw.b", (sd[c + "depthwise_conv.bias"] - sd[c + "norm.running_mean"]) * scale + sd[c + "norm.bias"], "f32")
        put(o + "conv.pw2.w", sd[c + "pointwise_conv2.weight"][:, :, 0])
        put(o + "conv.pw2.b", sd[c + "pointwise_conv2.bias"], "f32")
        for n in ("norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2"):
            put(o + n, sd[p + n + ".weight"], "f32")
    put("enc.out_norm", sd["model.encoder.out_norm.weight"], "f32")

    # --- decoder
    bridge = sd["model.multi_modal_projector.linear.weight"]  # [1024, 768]
    put("dec.embed", sd["model.decoder.embed_tokens.weight"])  # [16384, 1024], also the output head (tied)
    if not torch.equal(sd["proj_out.weight"], sd["model.decoder.embed_tokens.weight"]):
        raise ValueError("output head is not tied to the embedding")
    for i in range(dec_cfg.num_hidden_layers):
        p = f"model.decoder.layers.{i}."
        o = f"dec.{i}."
        a = p + "self_attn."
        put(o + "self.qkv.w", torch.cat([sd[a + "q_proj.weight"], sd[a + "k_proj.weight"], sd[a + "v_proj.weight"]]))
        put(o + "self.o.w", sd[a + "o_proj.weight"])
        put(o + "self.qn", sd[a + "q_norm.weight"], "f32")
        put(o + "self.kn", sd[a + "k_norm.weight"], "f32")
        x = p + "encoder_attn."
        put(o + "cross.q.w", sd[x + "q_proj.weight"])
        put(o + "cross.kv.w", torch.cat([sd[x + "k_proj.weight"] @ bridge, sd[x + "v_proj.weight"] @ bridge]))  # [2048, 768]
        put(o + "cross.o.w", sd[x + "o_proj.weight"])
        put(o + "cross.qn", sd[x + "q_norm.weight"], "f32")
        put(o + "cross.kn", sd[x + "k_norm.weight"], "f32")
        put(o + "mlp.gu.w", torch.cat([sd[p + "mlp.gate_proj.weight"], sd[p + "mlp.up_proj.weight"]]))
        put(o + "mlp.down.w", sd[p + "mlp.down_proj.weight"])
        for n in ("input_layernorm", "post_attention_layernorm", "final_layernorm"):
            put(o + n, sd[p + n + ".weight"], "f32")
    put("dec.norm", sd["model.decoder.norm.weight"], "f32")

    # --- write
    args.out.mkdir(parents=True, exist_ok=True)
    index: dict[str, dict] = {}
    offset = 0
    with (args.out / "weights.bin").open("wb") as fh:
        for name, (arr, dtype) in tensors.items():
            pad = (-offset) % ALIGN
            fh.write(b"\0" * pad)
            offset += pad
            index[name] = {"offset": offset, "shape": list(arr.shape), "dtype": dtype}
            fh.write(arr.tobytes())
            offset += arr.nbytes
        fh.write(b"\0" * ((-offset) % ALIGN))

    tok = processor.tokenizer
    languages = ("ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh")
    prompts: dict[str, dict[str, list[int]]] = {}
    for lang in (*languages, "auto"):
        req_lang = None if lang == "auto" else lang
        prompts[lang] = {}
        for mode in ("verbatim", "clean"):
            ids = processor.apply_transcription_request(
                np.zeros(16000, np.float32), language=req_lang, transcript_mode=mode
            )
            prompts[lang][mode] = ids["decoder_input_ids"][0].tolist()
    config = {
        "model": MODEL_ID,
        "revision": Path(model.config._name_or_path).name,
        "mel": {"n_fft": fe.n_fft, "hop": fe.hop_length, "win": fe.win_length, "bins": fe.feature_size,
                "preemphasis": fe.preemphasis, "log_guard": 2.0**-24, "norm_eps": 1e-5,
                "max_clip_s": fe.max_audio_clip_s, "overlap_s": fe.overlap_chunk_second,
                "min_energy_window": fe.min_energy_window_samples},
        "encoder": {"layers": enc_cfg.num_hidden_layers, "dim": enc_cfg.hidden_size, "heads": enc_cfg.num_attention_heads,
                    "ffn": enc_cfg.intermediate_size, "conv_kernel": enc_cfg.conv_kernel_size,
                    "eps": enc_cfg.rms_norm_eps, "rope_theta": enc_cfg.rope_parameters["rope_theta"]},
        "decoder": {"layers": dec_cfg.num_hidden_layers, "dim": dec_cfg.hidden_size, "heads": dec_cfg.num_attention_heads,
                    "kv_heads": dec_cfg.num_key_value_heads, "head_dim": dec_cfg.head_dim, "ffn": dec_cfg.intermediate_size,
                    "vocab": dec_cfg.vocab_size, "eps": dec_cfg.rms_norm_eps,
                    "rope_theta": dec_cfg.rope_parameters["rope_theta"], "max_positions": dec_cfg.max_position_embeddings},
        "eos": model.config.eos_token_id,
        "max_length": model.generation_config.max_length,
        "prompts": prompts,
    }
    (args.out / "index.json").write_text(json.dumps({"config": config, "tensors": index}, indent=1))

    vocab = tok.convert_ids_to_tokens(list(range(dec_cfg.vocab_size)))
    special = sorted(set(tok.all_special_ids) | {t.id for t in []} | set(tok.added_tokens_decoder.keys()))
    (args.out / "vocab.json").write_text(json.dumps({"pieces": vocab, "special": special}, ensure_ascii=False))
    print(f"wrote {len(tensors)} tensors, {offset / 2**20:.1f} MiB, to {args.out}")


if __name__ == "__main__":
    main()
