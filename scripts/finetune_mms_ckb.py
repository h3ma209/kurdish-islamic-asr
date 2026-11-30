#!/usr/bin/env python3
"""
Targeted Fine-Tuner for Meta MMS-1B Central Kurdish (ckb) LM Head.
Warm-starts 100% from Meta's pre-trained ckb lm_head (111 tokens, 142k params),
normalizing rare Arabic-only letters to their ckb phonetic equivalents during CTC
training so zero cold-start tokens exist. KenLM + ScriptureRescorer then restore
authentic Arabic root letters (ض ط ص ذ أ إ اللَّه) and full Harakat at decode time.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import random
import re
import shutil
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torchaudio.functional as AF
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoProcessor, Wav2Vec2ForCTC

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "data" / "dataset"
OUTPUT_DIR = BASE_DIR / "data" / "models" / "mms_1b_islamic_kurdish"

STRIP_RE = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED\u0640\uf072\ufeff\u200C-\u200F﴿﴾«»ﷺ]")
EXTRA_ARABIC_TOKENS = ("ذ", "ض", "ظ", "ص", "ط", "ة", "أ", "إ", "آ")
PHONETIC_TWIN_MAP = {
    "ذ": "ز",
    "ض": "ز",
    "ظ": "ز",
    "ص": "س",
    "ط": "ت",
    "ة": "ه",
    "أ": "ا",
    "إ": "ا",
    "آ": "ا",
}


def encode_bilingual(text: str, vocab: dict[str, int]) -> list[int]:
    clean = STRIP_RE.sub("", text).replace("ٱ", "ا")
    clean = re.sub(r"\s+", " ", clean).strip()
    ids = []
    for ch in clean:
        tok = "|" if ch == " " else ch
        if tok in vocab:
            ids.append(vocab[tok])
    return ids


def expand_vocab_and_head(
    base_vocab: dict[str, int],
    model: Wav2Vec2ForCTC,
    ckpt_path: Path,
    backup_path: Path,
) -> dict[str, int]:
    vocab = dict(base_vocab)
    next_id = max(vocab.values()) + 1
    for tok in EXTRA_ARABIC_TOKENS:
        if tok not in vocab:
            vocab[tok] = next_id
            next_id += 1

    old_head = model.lm_head
    in_dim = old_head.in_features
    has_bias = old_head.bias is not None
    new_head = nn.Linear(in_dim, len(vocab), bias=has_bias)

    src_ckpt = backup_path if backup_path.exists() else (ckpt_path if ckpt_path.exists() else None)
    if ckpt_path.exists() and not backup_path.exists():
        tmp = torch.load(ckpt_path, map_location="cpu")
        if tmp["lm_head"]["weight"].shape[0] == len(base_vocab):
            shutil.copy2(ckpt_path, backup_path)
            src_ckpt = backup_path
            print(f"Backed up {len(base_vocab)}-token checkpoint -> {backup_path.name}")

    with torch.no_grad():
        if src_ckpt is not None:
            ckpt = torch.load(src_ckpt, map_location="cpu")
            for idx, state in ckpt["adapters"].items():
                model.wav2vec2.encoder.layers[int(idx)].adapter_layer.load_state_dict(state)
            w = ckpt["lm_head"]["weight"]
            n_copy = min(w.shape[0], len(vocab))
            new_head.weight[:n_copy].copy_(w[:n_copy])
            if has_bias and "bias" in ckpt["lm_head"]:
                b = ckpt["lm_head"]["bias"]
                new_head.bias[:n_copy].copy_(b[:n_copy])
            # Warm-start extra Arabic rows from phonetic twins if expanding from 111
            if w.shape[0] < len(vocab):
                for tok, twin in PHONETIC_TWIN_MAP.items():
                    tid, wid = vocab[tok], vocab[twin]
                    new_head.weight[tid].copy_(new_head.weight[wid])
                    if has_bias:
                        new_head.bias[tid].copy_(new_head.bias[wid])
            print(f"Warm-started adapters + {n_copy}->{len(vocab)} lm_head rows from {src_ckpt.name}!")
        else:
            n_copy = old_head.weight.shape[0]
            new_head.weight[:n_copy].copy_(old_head.weight)
            if has_bias:
                new_head.bias[:n_copy].copy_(old_head.bias)
            for tok, twin in PHONETIC_TWIN_MAP.items():
                tid, wid = vocab[tok], vocab[twin]
                new_head.weight[tid].copy_(new_head.weight[wid])
                if has_bias:
                    new_head.bias[tid].copy_(new_head.bias[wid])

    model.lm_head = new_head
    return vocab


def _load_wav_mono(wav_path: str) -> torch.Tensor:
    """Load an audio file as a 1D float32 tensor."""
    wav, _ = sf.read(wav_path)
    if len(wav.shape) > 1:
        wav = wav.mean(axis=1)
    return torch.from_numpy(wav.astype("float32"))


def _pack_batches_by_budget(items: list, len_fn, max_batch_size: int, max_budget: int) -> list[list]:
    """Group items into batches capped by both count and padded length budget."""
    batches: list[list] = []
    cur: list = []
    cur_max = 0
    for item in items:
        item_len = len_fn(item)
        next_max = max(cur_max, item_len)
        if cur and (len(cur) >= max_batch_size or next_max * (len(cur) + 1) > max_budget):
            batches.append(cur)
            cur = [item]
            cur_max = item_len
        else:
            cur.append(item)
            cur_max = next_max
    if cur:
        batches.append(cur)
    return batches


def _extract_hidden_states(
    samples: list[dict],
    processor: AutoProcessor,
    model: Wav2Vec2ForCTC,
    start_layer: int,
    device: str,
    use_amp: bool,
    shard_dir: Path,
    split_name: str,
    max_batch_size: int = 16,
    max_batch_samples: int = 16000 * 80,
    shard_size: int = 512,
    speed_perturb: bool = False,
    label_desc: str = "clips",
) -> tuple[list[str], int]:
    """Stream layer-`start_layer` hidden states to disk shards with minimal CPU RAM."""
    enc = model.wav2vec2.encoder
    all_layers = enc.layers
    orig_ln = enc.layer_norm
    # Only run layers 0..start_layer-1 without final layer_norm to match hidden_states[start_layer]
    enc.layers = all_layers[:start_layer]
    enc.layer_norm = nn.Identity()

    speeds = (0.9, 1.0, 1.1) if speed_perturb else (1.0,)
    meta: list[tuple[str, float, int, list[int], bool]] = []
    for s in samples:
        n_frames = sf.info(s["wav_path"]).frames
        is_ar = bool(s.get("is_ar", False))
        for spd in speeds:
            est_len = int(n_frames / spd)
            if int((est_len / 16000.0) * 50) <= len(s["labels"]):
                continue
            meta.append((s["wav_path"], spd, est_len, s["labels"], is_ar))

    # Sort longest-first so large GPU allocations happen upfront without fragmentation
    meta.sort(key=lambda x: x[2], reverse=True)
    batches = _pack_batches_by_budget(meta, lambda x: x[2], max_batch_size, max_batch_samples)

    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_paths: list[str] = []
    shard_buf: list[dict] = []
    shard_idx = 0
    total_saved = 0
    done = 0
    next_log = 640
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.float16) if use_amp else contextlib.nullcontext()

    def _flush_shard():
        nonlocal shard_idx
        if not shard_buf:
            return
        spath = shard_dir / f"{split_name}_{shard_idx:03d}.pt"
        torch.save(shard_buf, spath)
        shard_paths.append(str(spath))
        shard_buf.clear()
        shard_idx += 1

    with torch.no_grad():
        for batch in batches:
            wavs: list[np.ndarray] = []
            labels_list: list[list[int]] = []
            is_ar_list: list[bool] = []
            for wav_path, spd, _, labels, is_ar in batch:
                wav_t = _load_wav_mono(wav_path)
                if spd == 1.0:
                    w_aug = wav_t.numpy()
                else:
                    wav_dev = wav_t.unsqueeze(0).to(device) if device == "cuda" else wav_t.unsqueeze(0)
                    w_aug = AF.resample(wav_dev, int(16000 * spd), 16000).squeeze(0).cpu().numpy()
                if int((len(w_aug) / 16000.0) * 50) <= len(labels):
                    continue
                wavs.append(w_aug)
                labels_list.append(labels)
                is_ar_list.append(is_ar)

            if not wavs:
                done += len(batch)
                continue

            inp = processor(wavs, sampling_rate=16000, return_tensors="pt", padding=True)
            input_values = inp.input_values.to(device)
            attention_mask = inp.attention_mask.to(device) if "attention_mask" in inp else None
            raw_lens = (
                attention_mask.sum(dim=1)
                if attention_mask is not None
                else torch.tensor([len(w) for w in wavs], device=device)
            )
            feat_lens = model.wav2vec2._get_feat_extract_output_lengths(raw_lens).tolist()

            with amp_ctx:
                out = model.wav2vec2(input_values, attention_mask=attention_mask, output_hidden_states=False)

            hidden_batch = out.last_hidden_state.half().cpu()
            for i, flen in enumerate(feat_lens):
                shard_buf.append({
                    "hidden": hidden_batch[i, :int(flen)].contiguous(),
                    "labels": torch.tensor(labels_list[i], dtype=torch.long),
                    "is_ar": is_ar_list[i],
                })
                total_saved += 1

            if len(shard_buf) >= shard_size:
                _flush_shard()

            done += len(batch)
            if done >= next_log or done == len(meta):
                print(f" - [{done}/{len(meta)}] {label_desc} extracted...")
                next_log += 640

    _flush_shard()
    enc.layers = all_layers
    enc.layer_norm = orig_ln
    return shard_paths, total_saved


def _apply_spec_aug_batch(h: torch.Tensor, min_len: int) -> torch.Tensor:
    """Apply SpecAugment time and channel masking in-place on GPU/CPU [B, T, C] tensor."""
    _, t_len, c_len = h.shape
    if min_len > 20:
        max_w = max(1, min(12, min_len // 10))
        for _ in range(2):
            w = random.randint(1, max_w)
            t0_m = random.randint(0, t_len - w)
            h[:, t0_m:t0_m + w, :] = 0.0
    for _ in range(2):
        cw = random.randint(1, 64)
        c0_m = random.randint(0, c_len - cw)
        h[:, :, c0_m:c0_m + cw] = 0.0
    return h


def _make_length_bucketed_batches(
    data: list[dict], batch_size: int, shuffle: bool, max_batch_frames: int = 4000
) -> list[list[dict]]:
    """Group samples of similar frame lengths into batches capped by count and frame budget."""
    if shuffle:
        # Jitter lengths slightly so batches vary across epochs while staying length-coherent
        ordered = sorted(data, key=lambda x: x["hidden"].shape[0] + random.randint(-16, 16))
    else:
        ordered = sorted(data, key=lambda x: x["hidden"].shape[0])
    batches = _pack_batches_by_budget(ordered, lambda x: x["hidden"].shape[0], batch_size, max_batch_frames)
    if shuffle:
        random.shuffle(batches)
    return batches


def train_mms_ckb_head(
    epochs: int = 8,
    lr: float = 5e-5,
    batch_size: int = 12,
    accum_steps: int = 1,
    start_layer: int = 16,
    speed_perturb: bool = False,
    use_cache: bool = True,
    ar_upsample: int = 3,
):
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    use_amp = device == "cuda"
    attn_impl = "sdpa" if device == "cuda" else "eager"
    print(
        f"Fine-Tuning Meta MMS-1B bilingual (ckb+ar) top-{48 - start_layer} adapter layers + 120-tok lm_head "
        f"on {device} (amp={use_amp}, attn={attn_impl}, bs={batch_size}, speed_perturb={speed_perturb})..."
    )

    processor = AutoProcessor.from_pretrained("facebook/mms-1b-all")
    model = Wav2Vec2ForCTC.from_pretrained("facebook/mms-1b-all", attn_implementation=attn_impl)
    processor.tokenizer.set_target_lang("ckb")
    model.load_adapter("ckb")

    ckpt_path = OUTPUT_DIR / "finetuned_ckb_adapter.pt"
    backup_path = OUTPUT_DIR / "finetuned_ckb_adapter_111.pt.bak"
    vocab = expand_vocab_and_head(processor.tokenizer.get_vocab(), model, ckpt_path, backup_path)
    model.to(device)

    for p in model.parameters():
        p.requires_grad = False

    enc = model.wav2vec2.encoder
    trainable_params = []
    for i in range(start_layer, len(enc.layers)):
        for p in enc.layers[i].adapter_layer.parameters():
            p.requires_grad = True
            trainable_params.append(p)
    for p in model.lm_head.parameters():
        p.requires_grad = True
        trainable_params.append(p)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_DIR / "vocab.json", "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)

    n_params = sum(p.numel() for p in trainable_params)
    print(f"Frozen layers 0..{start_layer - 1} | Trainable adapters ({start_layer}..47) + {len(vocab)}-tok lm_head: {n_params:,} params\n")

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
                if wav_path.exists() and item["duration"] >= 0.8:
                    labels = encode_bilingual(item["text"], vocab)
                    if len(labels) > 0 and int(item["duration"] * 50) >= len(labels):
                        is_ar = (jname == "quran_arabic.jsonl") or (item.get("language") == "ar")
                        samples.append({"wav_path": str(wav_path), "labels": labels, "is_ar": is_ar})
                        cnt += 1
        print(f" - Loaded {cnt} clips from {jname}")

    print(f"Loaded {len(samples)} clean verified clips for training.")
    np.random.seed(42)
    indices = np.random.permutation(len(samples))
    split = int(len(samples) * 0.92)
    train_samples = [samples[i] for i in indices[:split]]
    if ar_upsample > 1:
        ar_train = [s for s in train_samples if s["is_ar"]]
        train_samples = train_samples + ar_train * (ar_upsample - 1)
        print(f"Upsampled {len(ar_train)} Arabic train clips x{ar_upsample} -> {len(train_samples)} total train clips.")
    val_samples = [samples[i] for i in indices[split:]]

    shard_dir = OUTPUT_DIR / f"feature_shards_L{start_layer}"
    manifest_path = shard_dir / "manifest.json"
    train_shards, val_shards = None, None
    n_train, n_val = 0, 0
    if use_cache and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest.get("n_samples") == len(samples)
            and manifest.get("speed_perturb") == speed_perturb
            and manifest.get("ar_upsample", 1) == ar_upsample
            and all(Path(p).exists() for p in manifest.get("train_shards", []))
        ):
            train_shards = manifest["train_shards"]
            val_shards = manifest["val_shards"]
            n_train = manifest["n_train"]
            n_val = manifest["n_val"]
            print(f"Loaded cached layer-{start_layer} shards from {shard_dir.name} ({n_train} train, {n_val} val).")

    if train_shards is None:
        if shard_dir.exists():
            shutil.rmtree(shard_dir)
        print(f"Pre-extracting layer-{start_layer} hidden states for {len(samples)} clips (sharded, max bs=16)...")
        t_ext = time.time()
        model.wav2vec2.eval()
        # Offload unused top layers to CPU during extraction to save ~1.9 GB VRAM
        if device == "cuda":
            for layer in enc.layers[start_layer:]:
                layer.to("cpu")
            torch.cuda.empty_cache()
        train_desc = "train samples (3x speed perturb)" if speed_perturb else "train samples"
        train_shards, n_train = _extract_hidden_states(
            train_samples, processor, model, start_layer, device, use_amp,
            shard_dir=shard_dir, split_name="train",
            max_batch_size=16, max_batch_samples=16000 * 80, speed_perturb=speed_perturb, label_desc=train_desc,
        )
        val_shards, n_val = _extract_hidden_states(
            val_samples, processor, model, start_layer, device, use_amp,
            shard_dir=shard_dir, split_name="val",
            max_batch_size=16, max_batch_samples=16000 * 80, speed_perturb=False, label_desc="val samples",
        )
        print(f"Extraction complete in {time.time() - t_ext:.2f}s!")
        if use_cache:
            manifest_path.write_text(
                json.dumps({
                    "n_samples": len(samples),
                    "speed_perturb": speed_perturb,
                    "ar_upsample": ar_upsample,
                    "train_shards": train_shards,
                    "val_shards": val_shards,
                    "n_train": n_train,
                    "n_val": n_val,
                }),
                encoding="utf-8",
            )

    print("Freeing lower backbone...")
    del model.wav2vec2.feature_extractor
    del model.wav2vec2.feature_projection
    enc.layers = enc.layers[start_layer:]
    gc.collect()
    if device == "cuda":
        for layer in enc.layers:
            layer.to(device)
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    criterion = nn.CTCLoss(blank=vocab["<pad>"], zero_infinity=True)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.float16) if use_amp else contextlib.nullcontext()

    best_val_loss = float("inf")
    saved_ckpt_path = OUTPUT_DIR / "finetuned_ckb_adapter.pt"

    class _ZeroPos(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.zeros((), device=x.device, dtype=x.dtype)

    # Bypass pos_conv_embed & dropout (already applied at layer 0) while keeping native enc.forward masking
    enc.pos_conv_embed = _ZeroPos()
    enc.dropout = nn.Identity()

    def forward_top(h_in: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        h = enc(h_in, attention_mask=attn_mask).last_hidden_state
        return model.lm_head(h)

    def run_batch(batch: list[dict], augment: bool) -> torch.Tensor:
        h_list = [x["hidden"] for x in batch]
        input_lens = torch.tensor([h.shape[0] for h in h_list], dtype=torch.long)
        h_pad = pad_sequence(h_list, batch_first=True)
        if not use_amp:
            h_pad = h_pad.float()
        targets = torch.cat([x["labels"] for x in batch])
        target_lens = torch.tensor([len(x["labels"]) for x in batch], dtype=torch.long)
        if device == "cuda":
            h_pad = h_pad.pin_memory().to(device, non_blocking=True)
            targets = targets.pin_memory().to(device, non_blocking=True)
        else:
            h_pad = h_pad.to(device)
            targets = targets.to(device)

        if augment:
            _apply_spec_aug_batch(h_pad, int(input_lens.min().item()))

        t_max = h_pad.shape[1]
        attn_mask = (torch.arange(t_max, device=device).unsqueeze(0) < input_lens.to(device).unsqueeze(1))

        with amp_ctx:
            logits = forward_top(h_pad, attn_mask)
        log_probs = logits.float().log_softmax(dim=-1).transpose(0, 1)
        return criterion(log_probs, targets, input_lens, target_lens)

    t0 = time.time()
    drive_backup_dir = Path("/content/drive/MyDrive/kurdish_asr_output")
    has_drive = Path("/content/drive/MyDrive").exists()

    for epoch in range(1, epochs + 1):
        t_ep = time.time()
        enc.eval()
        for layer in enc.layers:
            layer.adapter_layer.train()
        model.lm_head.train()
        train_loss = 0.0
        seen_train = 0
        shard_order = list(train_shards)
        random.shuffle(shard_order)
        optimizer.zero_grad(set_to_none=True)

        step = 0
        for s_idx, spath in enumerate(shard_order):
            shard_data = torch.load(spath, map_location="cpu")
            train_batches = _make_length_bucketed_batches(shard_data, batch_size=batch_size, shuffle=True, max_batch_frames=3000)
            for b_idx, batch in enumerate(train_batches):
                step += 1
                loss = run_batch(batch, augment=True)
                if not torch.isnan(loss) and not torch.isinf(loss):
                    scaler.scale(loss / accum_steps).backward()
                    train_loss += loss.item() * len(batch)
                seen_train += len(batch)

                is_last = (s_idx == len(shard_order) - 1) and (b_idx == len(train_batches) - 1)
                if step % accum_steps == 0 or is_last:
                    if use_amp:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        has_nan = any(p.grad is not None and torch.isnan(p.grad).any() for p in trainable_params)
                        if not has_nan:
                            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                            optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
            del shard_data
            print(
                f"  Epoch [{epoch:02d}/{epochs:02d}] shard {s_idx + 1}/{len(shard_order)} "
                f"| avg loss: {train_loss / max(seen_train, 1):.4f} | {time.time() - t_ep:.1f}s"
            )

        scheduler.step()
        train_loss /= max(n_train, 1)

        enc.layers.eval()
        model.lm_head.eval()
        val_loss_ku, n_val_ku = 0.0, 0
        val_loss_ar, n_val_ar = 0.0, 0
        with torch.no_grad():
            for spath in val_shards:
                shard_data = torch.load(spath, map_location="cpu")
                for is_ar_grp in (False, True):
                    sub = [x for x in shard_data if bool(x.get("is_ar", False)) == is_ar_grp]
                    if not sub:
                        continue
                    for batch in _make_length_bucketed_batches(sub, batch_size=batch_size, shuffle=False, max_batch_frames=3000):
                        loss = run_batch(batch, augment=False)
                        if not torch.isnan(loss) and not torch.isinf(loss):
                            if is_ar_grp:
                                val_loss_ar += loss.item() * len(batch)
                                n_val_ar += len(batch)
                            else:
                                val_loss_ku += loss.item() * len(batch)
                                n_val_ku += len(batch)
                del shard_data

        avg_ku = val_loss_ku / max(n_val_ku, 1)
        avg_ar = val_loss_ar / max(n_val_ar, 1)
        val_loss = (0.5 * avg_ku + 0.5 * avg_ar) if (n_val_ku > 0 and n_val_ar > 0) else ((val_loss_ku + val_loss_ar) / max(n_val_ku + n_val_ar, 1))
        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            torch.save(
                {
                    "start_layer": start_layer,
                    "vocab_size": len(vocab),
                    "adapters": {start_layer + idx: layer.adapter_layer.state_dict() for idx, layer in enumerate(enc.layers)},
                    "lm_head": model.lm_head.state_dict(),
                },
                saved_ckpt_path,
            )
            if has_drive:
                drive_backup_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(saved_ckpt_path, drive_backup_dir / saved_ckpt_path.name)
                shutil.copy2(OUTPUT_DIR / "vocab.json", drive_backup_dir / "vocab.json")

        print(f"Epoch [{epoch:02d}/{epochs:02d}] | Train: {train_loss:.4f} | Val (bal): {val_loss:.4f} (ku={avg_ku:.4f}, ar={avg_ar:.4f}) {'[BEST]' if is_best else ''}")

    print(f"\nTraining completed in {time.time() - t0:.2f}s! Best Val Loss: {best_val_loss:.4f}")
    print(f"Saved fine-tuned adapter + head to: {saved_ckpt_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--accum-steps", type=int, default=1)
    parser.add_argument("--start-layer", type=int, default=16)
    parser.add_argument("--ar-upsample", type=int, default=3)
    parser.add_argument("--speed-perturb", action="store_true")
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()
    train_mms_ckb_head(
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        accum_steps=args.accum_steps,
        start_layer=args.start_layer,
        speed_perturb=args.speed_perturb,
        use_cache=not args.no_cache,
        ar_upsample=args.ar_upsample,
    )
