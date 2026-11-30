#!/usr/bin/env python3
"""
Fast Disk-Sharded LoRA Fine-Tuner for OpenAI Whisper-Large-V3-Turbo Decoder
on Bilingual Central Kurdish (Sorani) + Classical Arabic Islamic Lectures.
1. Pre-extracts frozen 32-layer encoder hidden states ONCE to fp16 disk shards (~3 min on T4).
2. Frees encoder, then trains LoRA (r=32) on the 4-layer decoder + proj_out in ~1-2 min/epoch (<4 GB VRAM).
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torchaudio.functional as AF
from peft import LoraConfig, get_peft_model
from transformers import WhisperForConditionalGeneration, WhisperProcessor

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "data" / "dataset"
MODEL_BASE_DIR = BASE_DIR / "data" / "models" / "whisper_turbo_islamic_kurdish"
OUTPUT_DIR = MODEL_BASE_DIR / "lora_adapter"
SHARD_DIR = MODEL_BASE_DIR / "enc_shards"
MODEL_ID = "openai/whisper-large-v3-turbo"


def _load_wav_16k(wav_path: str) -> np.ndarray:
    wav, sr = sf.read(wav_path)
    if len(wav.shape) > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        wav = AF.resample(torch.from_numpy(wav.astype("float32")).unsqueeze(0), sr, 16000).squeeze(0).numpy()
    return wav.astype("float32")


def _extract_encoder_shards(
    samples: list[dict],
    processor: WhisperProcessor,
    encoder: nn.Module,
    prefix_ids: list[int],
    eos_id: int,
    device: str,
    enc_dtype: torch.dtype,
    split_name: str,
    batch_size: int = 16,
    shard_size: int = 256,
) -> list[str]:
    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    shard_paths: list[str] = []
    buf: list[dict] = []
    shard_idx = 0

    def _flush():
        nonlocal shard_idx
        if not buf:
            return
        spath = SHARD_DIR / f"{split_name}_{shard_idx:03d}.pt"
        torch.save(buf, spath)
        shard_paths.append(str(spath))
        buf.clear()
        shard_idx += 1

    with torch.no_grad():
        for start in range(0, len(samples), batch_size):
            batch = samples[start : start + batch_size]
            wavs = [_load_wav_16k(s["wav_path"]) for s in batch]
            feats = processor(wavs, sampling_rate=16000, return_tensors="pt").input_features.to(device, dtype=enc_dtype)
            enc_hidden = encoder(feats).last_hidden_state.half().cpu()  # [B, 1500, 1280]

            for i, s in enumerate(batch):
                full_seq = prefix_ids + s["tok_ids"] + [eos_id]
                buf.append({
                    "enc_hidden": enc_hidden[i].contiguous(),
                    "dec_input": torch.tensor(full_seq[:-1], dtype=torch.long),
                    "labels": torch.tensor([-100] * (len(prefix_ids) - 1) + full_seq[len(prefix_ids) :], dtype=torch.long),
                    "is_ar": bool(s["is_ar"]),
                })
                if len(buf) >= shard_size:
                    _flush()

            done = min(start + batch_size, len(samples))
            if done % 640 == 0 or done == len(samples):
                print(f" - [{done}/{len(samples)}] {split_name} encoder features extracted...")

    _flush()
    return shard_paths


def _collate_shard_batch(items: list[dict], pad_id: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    enc_h = torch.stack([x["enc_hidden"] for x in items])
    max_len = max(x["dec_input"].shape[0] for x in items)
    dec_in = torch.full((len(items), max_len), pad_id, dtype=torch.long)
    labels = torch.full((len(items), max_len), -100, dtype=torch.long)
    for i, x in enumerate(items):
        n = x["dec_input"].shape[0]
        dec_in[i, :n] = x["dec_input"]
        labels[i, :n] = x["labels"]
    return enc_h, dec_in, labels


def train_whisper_lora(
    epochs: int = 8,
    lr: float = 1e-4,
    batch_size: int = 8,
    accum_steps: int = 2,
    ar_upsample: int = 3,
    lora_r: int = 32,
    use_cache: bool = True,
):
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    enc_dtype = torch.float16 if device in ("cuda", "mps") else torch.float32
    print(
        f"LoRA Fine-Tuning {MODEL_ID} decoder on {device} "
        f"(bs={batch_size}, accum={accum_steps}, r={lora_r}, ar_upsample={ar_upsample})..."
    )

    processor = WhisperProcessor.from_pretrained(MODEL_ID)
    model = WhisperForConditionalGeneration.from_pretrained(MODEL_ID, dtype=enc_dtype)
    model.config.use_cache = False

    prompt_ids = processor.get_decoder_prompt_ids(language="ar", task="transcribe", no_timestamps=True)
    sot_id = model.config.decoder_start_token_id
    prefix_ids = [sot_id] + [tok_id for _, tok_id in prompt_ids]
    eos_id = processor.tokenizer.eos_token_id
    pad_id = processor.tokenizer.pad_token_id or eos_id

    samples = []
    for jname in ("dataset.jsonl", "quran_arabic.jsonl", "tafsir_kurdish.jsonl", "multispeaker_kurdish.jsonl"):
        jpath = DATASET_DIR / jname
        if not jpath.exists():
            continue
        cnt = 0
        with open(jpath, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                item = json.loads(line)
                wav_path = DATASET_DIR / item["audio_file"]
                if wav_path.exists() and 0.8 <= item["duration"] <= 30.0:
                    tok_ids = processor.tokenizer(item["text"], add_special_tokens=False).input_ids
                    if 0 < len(tok_ids) <= 440:
                        is_ar = (jname == "quran_arabic.jsonl") or (item.get("language") == "ar")
                        samples.append({"wav_path": str(wav_path), "tok_ids": tok_ids, "is_ar": is_ar})
                        cnt += 1
        print(f" - Loaded {cnt} clips from {jname}")

    print(f"Loaded {len(samples)} clean segments (<= 30s) for training.")
    np.random.seed(42)
    indices = np.random.permutation(len(samples))
    split = int(len(samples) * 0.92)
    train_samples = [samples[i] for i in indices[:split]]
    val_samples = [samples[i] for i in indices[split:]]

    manifest_path = SHARD_DIR / "manifest.json"
    train_shards, val_shards = None, None
    if use_cache and manifest_path.exists():
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        if m.get("n_samples") == len(samples) and all(Path(p).exists() for p in m.get("train_shards", [])):
            train_shards, val_shards = m["train_shards"], m["val_shards"]
            print(f"Loaded cached encoder shards ({len(train_shards)} train, {len(val_shards)} val).")

    if train_shards is None:
        if SHARD_DIR.exists():
            shutil.rmtree(SHARD_DIR)
        print(f"Pre-extracting frozen encoder hidden states for {len(samples)} clips...")
        t_ext = time.time()
        encoder = model.get_encoder().to(device).eval()
        train_shards = _extract_encoder_shards(
            train_samples, processor, encoder, prefix_ids, eos_id, device, enc_dtype, "train"
        )
        val_shards = _extract_encoder_shards(
            val_samples, processor, encoder, prefix_ids, eos_id, device, enc_dtype, "val"
        )
        print(f"Encoder extraction complete in {time.time() - t_ext:.2f}s!")
        if use_cache:
            manifest_path.write_text(
                json.dumps({"n_samples": len(samples), "train_shards": train_shards, "val_shards": val_shards}),
                encoding="utf-8",
            )
        del encoder

    print("Freeing 32-layer encoder...")
    del model.model.encoder
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()

    # Cast 4-layer decoder + proj_out to fp32 (tiny: <1.5 GB) so AdamW + LoRA are rock-solid with zero GradScaler issues
    model = model.float()
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_r * 2,
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
        lora_dropout=0.05,
        bias="none",
    )
    model = get_peft_model(model, lora_cfg).to(device)
    model.print_trainable_parameters()

    decoder = model.base_model.model.model.decoder
    proj_out = model.base_model.model.proj_out
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    # Estimate steps per epoch (accounting for ar_upsample on Arabic items in shards)
    est_train_items = len(train_samples) + sum(1 for s in train_samples if s["is_ar"]) * max(0, ar_upsample - 1)
    est_steps_per_ep = max(1, (est_train_items + batch_size - 1) // batch_size)
    total_opt_steps = max((est_steps_per_ep // accum_steps) * epochs, 1)

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_opt_steps, eta_min=1e-6)
    criterion = nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=0.05)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    drive_backup_dir = Path("/content/drive/MyDrive/kurdish_asr_output/whisper_lora_adapter")
    has_drive = Path("/content/drive/MyDrive").exists()
    best_val_loss = float("inf")
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        train_loss = 0.0
        seen = 0
        shard_order = list(train_shards)
        random.shuffle(shard_order)
        optimizer.zero_grad(set_to_none=True)

        step = 0
        for s_idx, spath in enumerate(shard_order):
            raw_items = torch.load(spath, map_location="cpu")
            if ar_upsample > 1:
                ar_items = [x for x in raw_items if x.get("is_ar")]
                shard_items = raw_items + ar_items * (ar_upsample - 1)
            else:
                shard_items = raw_items
            random.shuffle(shard_items)

            for b_start in range(0, len(shard_items), batch_size):
                batch = shard_items[b_start : b_start + batch_size]
                enc_h, dec_in, labels = _collate_shard_batch(batch, pad_id)
                enc_h = enc_h.to(device, dtype=torch.float32, non_blocking=True)
                dec_in = dec_in.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                dec_out = decoder(input_ids=dec_in, encoder_hidden_states=enc_h).last_hidden_state
                valid_mask = labels != -100
                logits = proj_out(dec_out[valid_mask])
                loss = criterion(logits, labels[valid_mask])

                step += 1
                if not torch.isnan(loss) and not torch.isinf(loss):
                    (loss / accum_steps).backward()
                    train_loss += loss.item() * len(batch)
                seen += len(batch)

                is_last = (s_idx == len(shard_order) - 1) and (b_start + batch_size >= len(shard_items))
                if step % accum_steps == 0 or is_last:
                    torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
            del raw_items, shard_items

        train_loss /= max(seen, 1)

        model.eval()
        val_ku, n_ku = 0.0, 0
        val_ar, n_ar = 0.0, 0
        with torch.no_grad():
            for spath in val_shards:
                shard_items = torch.load(spath, map_location="cpu")
                for b_start in range(0, len(shard_items), batch_size):
                    batch = shard_items[b_start : b_start + batch_size]
                    enc_h, dec_in, labels = _collate_shard_batch(batch, pad_id)
                    enc_h = enc_h.to(device, dtype=torch.float32, non_blocking=True)
                    dec_in = dec_in.to(device, non_blocking=True)
                    labels = labels.to(device, non_blocking=True)

                    logits = proj_out(decoder(input_ids=dec_in, encoder_hidden_states=enc_h).last_hidden_state)
                    for i in range(len(batch)):
                        l_i = criterion(logits[i].view(-1, logits.size(-1)), labels[i].view(-1))
                        if not torch.isnan(l_i) and not torch.isinf(l_i):
                            if batch[i].get("is_ar"):
                                val_ar += l_i.item()
                                n_ar += 1
                            else:
                                val_ku += l_i.item()
                                n_ku += 1
                del shard_items

        avg_ku = val_ku / max(n_ku, 1)
        avg_ar = val_ar / max(n_ar, 1)
        val_loss = (0.5 * avg_ku + 0.5 * avg_ar) if (n_ku > 0 and n_ar > 0) else ((val_ku + val_ar) / max(n_ku + n_ar, 1))
        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            model.save_pretrained(str(OUTPUT_DIR))
            processor.save_pretrained(str(OUTPUT_DIR))
            if has_drive:
                if drive_backup_dir.exists():
                    shutil.rmtree(drive_backup_dir)
                shutil.copytree(OUTPUT_DIR, drive_backup_dir)

        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] ({time.time() - t_ep:.1f}s) | Train: {train_loss:.4f} | "
            f"Val (bal): {val_loss:.4f} (ku={avg_ku:.4f}, ar={avg_ar:.4f}) {'[BEST]' if is_best else ''}"
        )

    print(f"\nTraining complete in {time.time() - t0:.2f}s! Best Val Loss: {best_val_loss:.4f}")
    print(f"Saved LoRA adapter to: {OUTPUT_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--accum-steps", type=int, default=2)
    parser.add_argument("--ar-upsample", type=int, default=3)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()
    train_whisper_lora(
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        accum_steps=args.accum_steps,
        ar_upsample=args.ar_upsample,
        lora_r=args.lora_r,
        use_cache=not args.no_cache,
    )
