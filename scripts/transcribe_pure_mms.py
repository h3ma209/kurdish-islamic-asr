#!/usr/bin/env python3
"""
Pure Stock Meta MMS-1B (ckb) Transcriber.
Zero fine-tuned adapters, zero KenLM pruning — preserves full multi-speaker Kurdish Sorani generalization.
Chunks long audio on low-energy pauses so 30+ min lectures run cleanly on MPS/CUDA/CPU.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF
from transformers import AutoProcessor, Wav2Vec2ForCTC

from scripts.infer_dual_lang import segment_on_pauses


class PureMMSTranscriber:
    def __init__(self, device: str = "mps", lang: str = "ckb"):
        if device == "cuda" and torch.cuda.is_available():
            self.device = "cuda"
        elif device == "mps" and torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"

        t0 = time.time()
        print(f"Loading stock facebook/mms-1b-all ({lang}) on {self.device}...")
        self.processor = AutoProcessor.from_pretrained("facebook/mms-1b-all")
        self.model = Wav2Vec2ForCTC.from_pretrained("facebook/mms-1b-all")
        self.processor.tokenizer.set_target_lang(lang)
        self.model.load_adapter(lang)
        self.model.to(self.device).eval()
        print(f"Ready in {time.time() - t0:.2f}s!")

    def transcribe(self, audio_path: str | Path, chunk_sec: float = 60.0) -> dict:
        wav, sr = sf.read(str(audio_path))
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        wav = wav.astype("float32")
        if sr != 16000:
            wav = AF.resample(torch.from_numpy(wav).unsqueeze(0), sr, 16000).squeeze(0).numpy()

        dur = len(wav) / 16000.0
        t0 = time.time()

        if dur <= chunk_sec + 15.0:
            chunks = [(0.0, dur, wav)]
        else:
            chunks = segment_on_pauses(wav, sr=16000, min_sec=20.0, max_sec=chunk_sec)

        parts = []
        with torch.no_grad():
            for _, _, seg in chunks:
                inp = self.processor(seg, sampling_rate=16000, return_tensors="pt").to(self.device)
                ids = torch.argmax(self.model(**inp).logits[0], dim=-1).cpu().numpy()
                txt = self.processor.decode(ids).strip()
                if txt:
                    parts.append(txt)

        text = " ".join(parts)
        elapsed = time.time() - t0
        return {
            "audio": str(audio_path),
            "duration_sec": round(dur, 2),
            "total_time_sec": round(elapsed, 2),
            "speedup_realtime": round(dur / max(elapsed, 0.01), 1),
            "transcription": text,
        }


def main():
    parser = argparse.ArgumentParser(description="Pure Stock Meta MMS-1B (ckb) Transcriber")
    parser.add_argument("audio", type=Path, help="Audio file (.wav, .mp3, etc.)")
    parser.add_argument("--chunk-sec", type=float, default=60.0, help="Max chunk length for long audio")
    args = parser.parse_args()

    t = PureMMSTranscriber()
    res = t.transcribe(args.audio, chunk_sec=args.chunk_sec)
    print(f"\n[{Path(res['audio']).name}] {res['duration_sec']}s in {res['total_time_sec']}s ({res['speedup_realtime']}x RT)")
    print(res["transcription"])


if __name__ == "__main__":
    main()
