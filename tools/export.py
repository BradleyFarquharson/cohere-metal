"""Exports Cohere Transcribe 2.0 and Nano for the Metal engine: one weights file, one index, one vocabulary.

    export.py [--model-dir HF_ID_OR_SNAPSHOT] [--out DIR]   (defaults to Nano)

Downloads the model from Hugging Face on first use (cached in ~/.cache/huggingface) and writes:
  weights.bin   every tensor the engine reads, fp16 (norm weights and the mel tables fp32), each at a 16 KiB boundary
                so the engine can map the file straight into GPU buffers
  index.json    name -> {offset, shape, dtype}, plus the config values the engine needs
  vocab.json    id -> piece, and the ids of special tokens, for the detokenizer
  alignment.json  the word timestamp head's vocabulary (its own BPE tokenizer, alignment_tokenizer/ on the Hub)

What changes on the way (all exact up to rounding, checked by reference.py):
  - the conv module's BatchNorm folds into the depthwise convolution before it;
  - Q, K and V concatenate into one matrix per attention; gate and up into one per feed-forward;
  - the decoder's cross-attention K and V absorb the encoder->decoder projection (no bias, so the product is exact);
  - the timestamp heads' convolutions are laid out as [out, tap * in], so each runs as one matrix multiply.

The index names each tensor, so older engines can read the new weight order without a format change.

Needs the packages in tools/requirements.txt.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

MODEL_ID = "CohereLabs/cohere-transcribe-2.0-nano"
ALIGN = 16384


def checkpoint_snapshot(source: str) -> tuple[Path, str | None, str | None]:
    """Return the directory both loaders should use, and its Hub repo and commit if known."""
    folder = Path(source).expanduser()
    if not folder.is_dir():
        snapshot = Path(snapshot_download(source, ignore_patterns=["tests/*"]))
        return snapshot, source, snapshot.name

    snapshot = folder.resolve()
    cache_repo = snapshot.parent.parent.name
    if snapshot.parent.name == "snapshots" and cache_repo.startswith("models--") and re.fullmatch(r"[0-9a-f]{40}", snapshot.name):
        return snapshot, cache_repo.removeprefix("models--").replace("--", "/"), snapshot.name
    return snapshot, None, None


def load_dtype(snapshot: Path) -> torch.dtype:
    """Choose the format to load the model in, without losing precision.

    If all the weights are stored as bf16, as in Cohere's two models, load them as bf16. Otherwise load them as fp32.
    Only the files transformers loads count: Cohere's folders also hold fp8_scales.safetensors, which is fp32.
    """
    files, index = {"model.safetensors"}, snapshot / "model.safetensors.index.json"
    if not (snapshot / "model.safetensors").is_file() and index.is_file():
        files = set(json.loads(index.read_text())["weight_map"].values())
    dtypes = set()
    for file in files:
        if not (snapshot / file).is_file():
            return torch.float32
        with safe_open(snapshot / file, "pt") as weights:
            dtypes |= {weights.get_slice(name).get_dtype() for name in weights.keys()}
    return torch.bfloat16 if "BF16" in dtypes and dtypes <= {"BF16", "I64"} else torch.float32


class Float32Reads(dict):
    """A state dict that converts each tensor to fp32 when it is read, so the whole model never is in fp32 at once."""

    def __getitem__(self, name: str) -> torch.Tensor:
        return super().__getitem__(name).detach().float()


def quantize_i8(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-row symmetric int8 quantization matching Kernels.metal quantize_rows."""
    w = np.ascontiguousarray(arr, dtype=np.float32)
    max_abs = np.max(np.abs(w), axis=1)
    scale = (max_abs / 127.0).astype(np.float32)
    inv = np.where(max_abs > 0, 127.0 / np.where(max_abs > 0, max_abs, 1.0), 0.0).astype(np.float32)
    q = np.clip(np.rint(w * inv[:, None]), -127.0, 127.0).astype(np.int8)
    return np.ascontiguousarray(q), np.ascontiguousarray(scale)


def quantize_q4(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Group-32 asymmetric 4-bit quantization matching Kernels.metal quantize_rows_q4."""
    w = np.ascontiguousarray(arr, dtype=np.float32)
    rows, k = w.shape
    if k % 32 != 0:
        raise ValueError(f"q4 requires K divisible by 32, got {k}")
    g = k // 32
    wg = w.reshape(rows, g, 32)
    lo = wg.min(axis=-1)
    hi = wg.max(axis=-1)
    scale_h = ((hi - lo) / 15.0).astype(np.float16)
    offset_h = lo.astype(np.float16)
    sm = np.ascontiguousarray(np.stack([scale_h, offset_h], axis=-1), dtype=np.float16)  # [rows, g, 2]
    scale_f = scale_h.astype(np.float32)
    offset_f = offset_h.astype(np.float32)
    inv = np.where(scale_f > 0, 1.0 / np.where(scale_f > 0, scale_f, 1.0), 0.0)
    q = np.clip(np.rint((wg - offset_f[..., None]) * inv[..., None]), 0.0, 15.0).astype(np.uint8)
    packed = np.ascontiguousarray(q[..., :16] | (q[..., 16:] << 4), dtype=np.uint8)  # [rows, g, 16]
    return packed, sm


def should_export_alignment(
    bundle: str,
    encoder_quant: str,
    decoder_quant: str,
    skip_alignment: bool = False,
    include_alignment: bool = False,
) -> bool:
    """Whether to include the word timestamp and boundary heads in the exported bundle."""
    if skip_alignment:
        return False
    if include_alignment:
        return True
    # Default fp16+fp16 2.15B is 4.27 GB (just under 4 GiB), so omit alignment heads unless quantized
    # (where the bundle stays well below 4 GiB) or explicitly requested with --include-alignment.
    return bundle == "nano" or encoder_quant != "fp16" or decoder_quant != "fp16"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default=MODEL_ID, help="HF repo id or local snapshot directory")
    parser.add_argument("--out", type=Path, help="output directory (default: ~/.cache/cohere-metal/nano or full)")
    parser.add_argument("--model-name", default=None, help="Override model identifier written to index.json")
    parser.add_argument("--encoder-quant", choices=("fp16", "q8"), default="fp16",
                        help="Encoder Conformer linear weight format (fp16 default, q8 uses native Metal 4 int8 matmul2d)")
    parser.add_argument("--decoder-quant", choices=("fp16", "q4", "q8", "mixed"), default="fp16",
                        help="Decoder weight format (fp16 quantizes at load; q4/q8/mixed pre-pack zero-copy in weights.bin)")
    align_group = parser.add_mutually_exclusive_group()
    align_group.add_argument("--skip-alignment", action="store_true",
                             help="Omit word timestamp heads to shrink bundle size for dictation-only use")
    align_group.add_argument("--include-alignment", action="store_true",
                             help="Include word timestamp heads even for fp16+fp16 2.15B (exceeds 4 GiB; requires >4 GiB Metal buffers)")
    args = parser.parse_args()

    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    snapshot, source_repo, revision = checkpoint_snapshot(args.model_dir)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(snapshot, dtype=load_dtype(snapshot)).eval()
    processor = AutoProcessor.from_pretrained(snapshot)
    sd = Float32Reads(model.state_dict())
    enc_cfg, dec_cfg = model.config.encoder_config, model.config.decoder_config

    architecture = (enc_cfg.num_hidden_layers, enc_cfg.hidden_size, enc_cfg.intermediate_size, dec_cfg.num_hidden_layers)
    if architecture == (24, 768, 2304, 4):
        model_id, bundle = MODEL_ID, "nano"
    elif architecture == (48, 1280, 3840, 8):
        model_id, bundle = "CohereLabs/cohere-transcribe-2.0", "full"
    else:
        raise ValueError(f"unsupported Cohere encoder/decoder dimensions: {architecture}")
    if args.out is None:
        args.out = Path.home() / ".cache/cohere-metal" / bundle

    tensors: dict[str, tuple[np.ndarray, str, list[int]]] = {}

    def put(name: str, value: torch.Tensor | np.ndarray, dtype: str = "f16") -> None:
        arr = value.numpy() if isinstance(value, torch.Tensor) else value
        if dtype == "f16":
            arr = np.ascontiguousarray(arr.astype(np.float16))
            if not np.isfinite(arr).all():
                raise ValueError(f"{name} overflows fp16")
            tensors[name] = (arr, "f16", list(arr.shape))
        elif dtype == "f32":
            arr = np.ascontiguousarray(arr.astype(np.float32))
            tensors[name] = (arr, "f32", list(arr.shape))
        elif dtype == "i8":
            q, s = quantize_i8(arr)
            tensors[name] = (q, "i8", list(arr.shape))
            tensors[name + ".s"] = (s, "f32", list(s.shape))
        elif dtype == "q4":
            packed, sm = quantize_q4(arr)
            tensors[name] = (packed, "q4", list(arr.shape))
            tensors[name + ".s"] = (sm, "f16", list(sm.shape))
        else:
            raise ValueError(f"unsupported dtype {dtype}")

    def enc_dtype() -> str:
        return "i8" if args.encoder_quant == "q8" else "f16"

    def dec_dtype(role: str) -> str:
        if args.decoder_quant == "fp16":
            return "f16"
        if args.decoder_quant == "q8":
            return "i8"
        if args.decoder_quant == "q4":
            return "q4"
        # mixed: keep sensitive head & gate-up in int8, rest in 4-bit
        return "i8" if role in ("head", "gate-up") else "q4"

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
    # [encoder width, 4096]. PyTorch flattens (channel, mel_bin) as channel * 16 + bin; the engine keeps activations channel-last,
    # so the columns are reordered to bin * 256 + channel.
    put("sub.out.w", sd[p + "linear.weight"].reshape(enc_cfg.hidden_size, 256, 16).permute(0, 2, 1).reshape(enc_cfg.hidden_size, 4096))
    put("sub.out.b", sd[p + "linear.bias"], "f32")

    # --- encoder blocks
    ed = enc_dtype()
    for i in range(enc_cfg.num_hidden_layers):
        p = f"model.encoder.layers.{i}."
        o = f"enc.{i}."
        for ff in ("feed_forward1", "feed_forward2"):
            short = "ff1" if ff.endswith("1") else "ff2"
            put(o + short + ".gu.w", torch.cat([sd[p + ff + ".gate_proj.weight"], sd[p + ff + ".up_proj.weight"]]), ed)
            put(o + short + ".gu.b", torch.cat([sd[p + ff + ".gate_proj.bias"], sd[p + ff + ".up_proj.bias"]]), "f32")
            put(o + short + ".down.w", sd[p + ff + ".down_proj.weight"], ed)
            put(o + short + ".down.b", sd[p + ff + ".down_proj.bias"], "f32")
        a = p + "self_attn."
        put(o + "attn.qkv.w", torch.cat([sd[a + "q_proj.weight"], sd[a + "k_proj.weight"], sd[a + "v_proj.weight"]]), ed)
        put(o + "attn.o.w", sd[a + "o_proj.weight"], ed)
        put(o + "attn.o.b", sd[a + "o_proj.bias"], "f32")
        put(o + "attn.qn", sd[a + "q_norm.weight"], "f32")
        put(o + "attn.kn", sd[a + "k_norm.weight"], "f32")
        c = p + "conv."
        put(o + "conv.pw1.w", sd[c + "pointwise_conv1.weight"][:, :, 0], ed)
        put(o + "conv.pw1.b", sd[c + "pointwise_conv1.bias"], "f32")
        # BatchNorm (eval) folded into the depthwise conv: y = (conv(x) - mean) * g / sqrt(var + eps) + beta
        bn = model.model.encoder.layers[i].conv.norm
        scale = sd[c + "norm.weight"] / torch.sqrt(sd[c + "norm.running_var"] + bn.eps)
        put(o + "conv.dw.w", (sd[c + "depthwise_conv.weight"][:, 0, :] * scale[:, None]), "f32")  # [768, 9]
        put(o + "conv.dw.b", (sd[c + "depthwise_conv.bias"] - sd[c + "norm.running_mean"]) * scale + sd[c + "norm.bias"], "f32")
        put(o + "conv.pw2.w", sd[c + "pointwise_conv2.weight"][:, :, 0], ed)
        put(o + "conv.pw2.b", sd[c + "pointwise_conv2.bias"], "f32")
        for n in ("norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2"):
            put(o + n, sd[p + n + ".weight"], "f32")
    put("enc.out_norm", sd["model.encoder.out_norm.weight"], "f32")

    # --- decoder
    bridge = sd["model.multi_modal_projector.linear.weight"]  # [1024, 768]
    # The encoder uses all layers' cross K/V as one matrix. Store them together in layer order.
    for i in range(dec_cfg.num_hidden_layers):
        x = f"model.decoder.layers.{i}.encoder_attn."
        put(f"dec.{i}.cross.kv.w", torch.cat([sd[x + "k_proj.weight"] @ bridge, sd[x + "v_proj.weight"] @ bridge]), "f16")
    embed_w = sd["model.decoder.embed_tokens.weight"]
    head_w = sd["proj_out.weight"]
    put("dec.embed", embed_w, "f16")  # [16384, 1024], kept fp16 for token embedding lookups
    head_dt = dec_dtype("head")
    if head_dt != "f16" or not torch.equal(head_w, embed_w):
        put("dec.head.w", head_w, head_dt)
    for i in range(dec_cfg.num_hidden_layers):
        p = f"model.decoder.layers.{i}."
        o = f"dec.{i}."
        a = p + "self_attn."
        put(o + "self.qkv.w", torch.cat([sd[a + "q_proj.weight"], sd[a + "k_proj.weight"], sd[a + "v_proj.weight"]]), dec_dtype("qkv"))
        put(o + "self.o.w", sd[a + "o_proj.weight"], dec_dtype("self-o"))
        put(o + "self.qn", sd[a + "q_norm.weight"], "f32")
        put(o + "self.kn", sd[a + "k_norm.weight"], "f32")
        x = p + "encoder_attn."
        put(o + "cross.q.w", sd[x + "q_proj.weight"], dec_dtype("cross-q"))
        put(o + "cross.o.w", sd[x + "o_proj.weight"], dec_dtype("cross-o"))
        put(o + "cross.qn", sd[x + "q_norm.weight"], "f32")
        put(o + "cross.kn", sd[x + "k_norm.weight"], "f32")
        put(o + "mlp.gu.w", torch.cat([sd[p + "mlp.gate_proj.weight"], sd[p + "mlp.up_proj.weight"]]), dec_dtype("gate-up"))
        put(o + "mlp.down.w", sd[p + "mlp.down_proj.weight"], dec_dtype("down"))
        for n in ("input_layernorm", "post_attention_layernorm", "final_layernorm"):
            put(o + n, sd[p + n + ".weight"], "f32")
    put("dec.norm", sd["model.decoder.norm.weight"], "f32")

    # --- word timestamp heads (README, Word timestamps): appended last, so every tensor above keeps its offset
    align_cfg = None
    align_bpe = None
    blank_id = None
    # Default fp16+fp16 2.15B omits alignment heads to stay under 4 GiB; quantized 2.15B (~2.2 GB with q8 encoder)
    # and explicit --include-alignment exports include them alongside Nano.
    has_align = (
        should_export_alignment(bundle, args.encoder_quant, args.decoder_quant, args.skip_alignment, args.include_alignment)
        and getattr(model.config, "alignment_head_config", None) is not None
        and hasattr(model, "alignment_head")
    )
    if has_align:
        head_cfg = model.config.alignment_head_config
        a = "alignment_head."
        ctc = sd[a + f"word_timestamp_head.{head_cfg.word_timestamp_layer}.weight"]  # [classes, encoder_dim, 1]
        # the word timestamp head's classes are the alignment tokenizer's ids; its word-start marker alone is the blank
        align_tok = processor.alignment_tokenizer
        blank_id = align_tok.convert_tokens_to_ids(processor.word_start_token)
        if head_cfg.hidden_act != "gelu" or ctc.shape[0] != head_cfg.vocab_size or blank_id != head_cfg.vocab_size - 1:
            raise ValueError("unexpected word timestamp head: the engine expects GELU and the blank as the last class")
        align_bpe = json.loads(align_tok.backend_tokenizer.to_str())["model"]
        if align_bpe["type"] != "BPE" or not align_bpe["byte_fallback"] or align_bpe.get("continuing_subword_prefix") or align_bpe.get("end_of_word_suffix"):
            raise ValueError("the alignment tokenizer is not the plain byte-fallback BPE the engine implements")
        put("align.ctc.w", ctc[:, :, 0])
        put("align.ctc.b", sd[a + f"word_timestamp_head.{head_cfg.word_timestamp_layer}.bias"], "f32")
        p = a + "projector."
        put("align.proj.enc.w", sd[p + "encoder_projection.weight"])  # [256, encoder_dim]
        put("align.proj.enc.b", sd[p + "encoder_projection.bias"], "f32")
        put("align.proj.sub", sd[p + "subframe_embeddings"], "f32")  # [8, 256]
        mel = sd[p + "mel_projection.weight"]  # [256, 128 mel bins, 5 taps] -> [256, tap * 128 + bin]
        put("align.proj.mel.w", mel.permute(0, 2, 1).reshape(mel.shape[0], -1))
        put("align.proj.mel.b", sd[p + "mel_projection.bias"], "f32")
        for i in range(len(head_cfg.word_boundary_dilations)):
            p = a + f"word_boundary_head.blocks.{i}."
            o = f"align.wb.{i}."
            put(o + "norm.w", sd[p + "norm.weight"], "f32")
            put(o + "norm.b", sd[p + "norm.bias"], "f32")
            conv = sd[p + "conv.weight"]  # [256, 256 in, 5 taps] -> [256, tap * 256 + in]
            put(o + "conv.w", conv.permute(0, 2, 1).reshape(conv.shape[0], -1))
            put(o + "conv.b", sd[p + "conv.bias"], "f32")
            put(o + "pw.w", sd[p + "pointwise_conv.weight"][:, :, 0])
            put(o + "pw.b", sd[p + "pointwise_conv.bias"], "f32")
        put("align.cls.w", sd[a + "word_boundary_head.classifier.weight"][:, :, 0], "f32")  # [2, 256]
        put("align.cls.b", sd[a + "word_boundary_head.classifier.bias"], "f32")
        align_cfg = {"ctc_layer": head_cfg.word_timestamp_layer, "boundary_layer": head_cfg.word_boundary_layer,
                     "classes": head_cfg.vocab_size, "blank": blank_id, "hidden": head_cfg.hidden_size,
                     "kernel": head_cfg.kernel_size, "dilations": list(head_cfg.word_boundary_dilations),
                     "act": head_cfg.hidden_act, "norm_eps": model.alignment_head.word_boundary_head.blocks[0].norm.eps,
                     "subsampling": processor.subsampling_factor, "window": processor.word_boundary_window_frames,
                     "penalty": processor.word_boundary_penalty, "min_duration": processor.word_boundary_min_duration_frames}

    # --- write
    args.out.mkdir(parents=True, exist_ok=True)
    # Keep 16 KiB tensor alignment for default fp16 bundles (preserves exact upstream offsets); compact quantized
    # bundles align individual tensors to 256 bytes and pad the file end to 16 KiB for page-aligned mmap.
    compact = args.encoder_quant != "fp16" or args.decoder_quant != "fp16"
    tensor_align = 256 if compact else ALIGN
    index: dict[str, dict] = {}
    offset = 0
    with (args.out / "weights.bin").open("wb") as fh:
        for name, (arr, dtype, shape) in tensors.items():
            pad = (-offset) % tensor_align
            fh.write(b"\0" * pad)
            offset += pad
            index[name] = {"offset": offset, "shape": shape, "dtype": dtype}
            fh.write(arr.tobytes())
            offset += arr.nbytes
        end_pad = (-offset) % ALIGN
        fh.write(b"\0" * end_pad)
        offset += end_pad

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
        "model": args.model_name or source_repo or model_id,
        "source_repo": source_repo,
        "revision": revision,
        "encoder_quant": args.encoder_quant,
        "decoder_quant": args.decoder_quant,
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
    if align_cfg is not None:
        config["align"] = align_cfg
    (args.out / "index.json").write_text(json.dumps({"config": config, "tensors": index}, indent=1))

    vocab = tok.convert_ids_to_tokens(list(range(dec_cfg.vocab_size)))
    special = sorted(set(tok.all_special_ids) | {t.id for t in []} | set(tok.added_tokens_decoder.keys()))
    (args.out / "vocab.json").write_text(json.dumps({"pieces": vocab, "special": special}, ensure_ascii=False))
    if align_bpe is not None:
        merges = [m if isinstance(m, list) else m.split(" ") for m in align_bpe["merges"]]
        (args.out / "alignment.json").write_text(json.dumps({"vocab": align_bpe["vocab"], "merges": merges, "unk": align_bpe["unk_token"],
                                                             "blank": blank_id}, ensure_ascii=False))
    print(f"wrote {len(tensors)} tensors, {offset / 2**20:.1f} MiB, to {args.out} (enc={args.encoder_quant}, dec={args.decoder_quant})")


if __name__ == "__main__":
    main()
