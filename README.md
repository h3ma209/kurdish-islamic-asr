# Kurdish Islamic ASR (`kurdish-islamic-asr`)

Standalone local Central Kurdish (Sorani, `ckb`) speech-to-text built on **Pure Stock Meta `facebook/mms-1b-all` (`ckb`)** (**zero LLM, zero custom adapter overfitting, ~21–27x real-time** on Apple Silicon MPS).

## Primary Inference (Pure Stock MMS-1B)
Benchmarking showed pure stock `facebook/mms-1b-all` (`ckb`) generalizes far better across unseen Kurdish speakers than small-dataset fine-tuned adapters or aggressive KenLM OOV pruning:

```bash
python scripts/transcribe_pure_mms.py path/to/audio.wav
```

- Auto-chunks long lectures (`>75s`) on low-energy pauses (`--chunk-sec 60.0`) so 30+ min audio runs cleanly on MPS/CUDA/CPU.
- First run caches `facebook/mms-1b-all` (`~4 GB`) from Hugging Face.

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python scripts/transcribe_pure_mms.py path/to/audio.wav
```

## Key Files
- `scripts/transcribe_pure_mms.py` — **primary** pure stock `MMS-1B` (`ckb`) transcriber (recommended)
- `scripts/infer_dual_lang.py` — experimental dual-router (`MMS-1B ckb` + `Whisper-large-v3-turbo` for Arabic chunks)
- `scripts/scripture_rescorer.py` — phonetic Quran/Hadith/Honorifics harakat rescorer backed by `data/quran/scriptures.db`
- `scripts/infer_custom_mms.py` — legacy fine-tuned adapter + 3-gram KenLM CLI (`data/models/mms_1b_islamic_kurdish/`)
- `scripts/finetune_mms_ckb.py` — MMS-1B adapter + SpecAugment training script
- `scripts/build_kenlm_arpa.py` — KenLM 3-gram ARPA builder aligned to MMS `ckb` vocab
