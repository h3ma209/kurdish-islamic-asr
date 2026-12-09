# Kurdish Islamic ASR (`kurdish-islamic-asr`)

Standalone local Central Kurdish (Sorani, `ckb`) speech-to-text built on **Pure Stock Meta `facebook/mms-1b-all` (`ckb`)** (**zero LLM, ~21–27x real-time** on Apple Silicon MPS).

## Primary Inference (Pure Stock MMS-1B)
Pure stock `facebook/mms-1b-all` (`ckb`) generalizes cleanly across unseen Kurdish speakers:

```bash
python scripts/transcribe_pure_mms.py path/to/audio.wav
```

- Auto-chunks long audio (`>75s`) on low-energy pauses (`--chunk-sec 60.0`) so 30+ min recordings run cleanly on MPS/CUDA/CPU.
- First run caches `facebook/mms-1b-all` (`~4 GB`) from Hugging Face.

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python scripts/transcribe_pure_mms.py path/to/audio.wav
```

## Key Files
- `scripts/transcribe_pure_mms.py` — **primary** pure stock `MMS-1B` (`ckb`) transcriber
- `scripts/infer_dual_lang.py` — experimental dual-router (`MMS-1B ckb` + `Whisper-large-v3-turbo` for Arabic segments)
- `scripts/scripture_rescorer.py` — phonetic Quran/Hadith/Honorifics harakat rescorer backed by `data/quran/scriptures.db`
- `scripts/infer_custom_mms.py` — optional adapter + 3-gram KenLM CLI (`data/models/mms_1b_islamic_kurdish/`)
- `scripts/llm_post_edit.py` — optional LLM transcript post-editor
