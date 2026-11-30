#!/usr/bin/env python3
"""
LoRA Fine-Tuner for OpenAI Whisper-Large-V3-Turbo on Bilingual Central Kurdish (Sorani)
+ Classical Arabic Islamic Lectures (with Harakat, ﴿...﴾, «...», and Arabic root letters).
Supports CUDA (Colab T4 fp16 + gradient checkpointing), Apple Silicon MPS, and CPU.
"""

from __future__ import annotations

import argparse
import contextlib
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
from torch.utils.data import DataLoader, Dataset
from transformers import WhisperForConditionalGeneration, WhisperProcessor

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "data" / "dataset"
OUTPUT_DIR = BASE_DIR / "data" / "models" / "whisper_turbo_islamic_kurdish" / "lora_adapter"
MODEL_ID = "openai/whisper-large-v3-turbo"


class WhisperASRDataset(Dataset):
    def __init__(
        self,
        samples: list[dict],
        processor: WhisperProcessor,
        prefix_ids: list[int],
        eos_id: int,
        speed_perturb: bool = False,
    ):
        self.samples = samples
        self.processor = processor
        self.prefix_ids = prefix_ids
        self.eos_id = eos_id
        self.speed_perturb = speed_perturb

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        s = self.samples[idx]
        wav, sr = sf.read(s["wav_path"])
        if len(wav.shape) > 1:
            wav = wav.mean(axis=1)
        wav_t = torch.from_numpy(wav.astype("float32"))
        if sr != 16000:
            wav_t = AF.resample(wav_t.unsqueeze(0), sr, 16000).squeeze(0)
        if self.speed_perturb and random.random() < 0.5:
            spd = random.choice((0.9, 1.1))
            wav_t = AF.resample(wav_t.unsqueeze(0), int(16000 * spd), 16000).squeeze(0)

        feats = self.processor(wav_t.numpy(), sampling_rate=16000, return_tensors="pt").input_features[0]
        full_seq = self.prefix_ids + s["tok_ids"] + [self.eos_id]
        dec_input = torch.tensor(full_seq[:-1], dtype=torch.long)
        labels = torch.tensor(
            [-100] * (len(self.prefix_ids) - 1) + full_seq[len(self.prefix_ids) :],
            dtype=torch.long,
        )
        return {
            "input_features": feats,
            "dec_input": dec_input,
            "labels": labels,
            "is_ar": s["is_ar"],
        }


def collate_whisper_batch(batch: list[dict], pad_token_id: int) -> dict:
    input_features = torch.stack([b["input_features"] for b in batch])
    max_len = max(b["dec_input"].shape[0] for b in batch)
    dec_inputs = torch.full((len(batch), max_len), pad_token_id, dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    for i, b in enumerate(batch):
        n = b["dec_input"].shape[0]
        dec_inputs[i, :n] = b["dec_input"]
        labels[i, :n] = b["labels"]
    is_ar = torch.tensor([b["is_ar"] for b in batch], dtype=torch.bool)
    return {
        "input_features": input_features,
        "dec_input": dec_inputs,
        "labels": labels,
        "is_ar": is_ar,
    }


def train_whisper_lora(
    epochs: int = 6,
    lr: float = 1e-4,
    batch_size: int = 8,
    accum_steps: int = 2,
    ar_upsample: int = 3,
    lora_r: int = 16,
    speed_perturb: bool = False,
):
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    use_amp = device == "cuda"
    print(
        f"LoRA Fine-Tuning {MODEL_ID} on {device} "
        f"(amp={use_amp}, bs={batch_size}, accum={accum_steps}, r={lora_r}, ar_upsample={ar_upsample}, speed={speed_perturb})..."
    )

    processor = WhisperProcessor.from_pretrained(MODEL_ID)
    load_dtype = torch.float16 if device == "cuda" else torch.float32
    model = WhisperForConditionalGeneration.from_pretrained(MODEL_ID, dtype=load_dtype)
    model.config.use_cache = False
    if device == "cuda":
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_r * 2,
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
        lora_dropout=0.05,
        bias="none",
    )
    model = get_peft_model(model, lora_cfg).to(device)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()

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
    if ar_upsample > 1:
        ar_train = [s for s in train_samples if s["is_ar"]]
        train_samples = train_samples + ar_train * (ar_upsample - 1)
        print(f"Upsampled {len(ar_train)} Arabic train clips x{ar_upsample} -> {len(train_samples)} total train clips.")
    val_samples = [samples[i] for i in indices[split:]]

    train_ds = WhisperASRDataset(train_samples, processor, prefix_ids, eos_id, speed_perturb=speed_perturb)
    val_ds = WhisperASRDataset(val_samples, processor, prefix_ids, eos_id, speed_perturb=False)

    num_workers = 2 if device == "cuda" else 0
    collate_fn = lambda b: collate_whisper_batch(b, pad_id)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers,
        pin_memory=(device == "cuda"), collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=(device == "cuda"), collate_fn=collate_fn,
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    total_steps = max((len(train_loader) // accum_steps) * epochs, 1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-6)
    criterion = nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.float16) if use_amp else contextlib.nullcontext()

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
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(train_loader, 1):
            feats = batch["input_features"].to(device, dtype=load_dtype, non_blocking=True)
            dec_in = batch["dec_input"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with amp_ctx:
                out = model(input_features=feats, decoder_input_ids=dec_in)
                loss = criterion(out.logits.float().view(-1, out.logits.size(-1)), labels.view(-1))

            if not torch.isnan(loss) and not torch.isinf(loss):
                scaler.scale(loss / accum_steps).backward()
                train_loss += loss.item() * feats.size(0)
            seen += feats.size(0)

            if step % accum_steps == 0 or step == len(train_loader):
                if use_amp:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if step % 150 == 0 or step == len(train_loader):
                print(
                    f"  Epoch [{epoch:02d}/{epochs:02d}] step {step}/{len(train_loader)} "
                    f"| loss: {train_loss / max(seen, 1):.4f} | {time.time() - t_ep:.1f}s"
                )

        train_loss /= max(seen, 1)

        model.eval()
        val_ku, n_ku = 0.0, 0
        val_ar, n_ar = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                feats = batch["input_features"].to(device, dtype=load_dtype, non_blocking=True)
                dec_in = batch["dec_input"].to(device, non_blocking=True)
                labels = batch["labels"].to(device, non_blocking=True)
                with amp_ctx:
                    logits = model(input_features=feats, decoder_input_ids=dec_in).logits.float()
                for i in range(feats.size(0)):
                    l_i = criterion(logits[i].view(-1, logits.size(-1)), labels[i].view(-1))
                    if not torch.isnan(l_i) and not torch.isinf(l_i):
                        if batch["is_ar"][i]:
                            val_ar += l_i.item()
                            n_ar += 1
                        else:
                            val_ku += l_i.item()
                            n_ku += 1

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
            f"Epoch [{epoch:02d}/{epochs:02d}] | Train: {train_loss:.4f} | "
            f"Val (bal): {val_loss:.4f} (ku={avg_ku:.4f}, ar={avg_ar:.4f}) {'[BEST]' if is_best else ''}"
        )

    print(f"\nTraining complete in {time.time() - t0:.2f}s! Best Val Loss: {best_val_loss:.4f}")
    print(f"Saved LoRA adapter to: {OUTPUT_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--accum-steps", type=int, default=2)
    parser.add_argument("--ar-upsample", type=int, default=3)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--speed-perturb", action="store_true")
    args = parser.parse_args()
    train_whisper_lora(
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        accum_steps=args.accum_steps,
        ar_upsample=args.ar_upsample,
        lora_r=args.lora_r,
        speed_perturb=args.speed_perturb,
    )
