# Phase 1 — Whisper + NLLB-200

Offline Punjabi/Urdu speech transcription and translation using OpenAI Whisper and Meta NLLB-200.

---

## How It Works

```
Audio → Whisper [task=translate, lang=ur] → English text
English text → NLLB-200 [eng_Latn → urd_Arab] → Urdu
English text → NLLB-200 [eng_Latn → pan_Guru] → Punjabi Gurmukhi
```

**Why English as intermediate?**
Direct Urdu/Punjabi transcription of mixed Lahori dialect gives poor results. Whisper's English translation is its strongest capability — trained on far larger English-aligned data. Using clean English as a bridge before NLLB translation produces significantly better output.

---

## Output Languages

| Language | Script | Quality | Method |
|---|---|---|---|
| English | Latin | Excellent | Whisper direct translation |
| Urdu | Arabic (Nastaliq) | Good — formal tone | NLLB-200 from English |
| Punjabi | Gurmukhi | Good | NLLB-200 from English |
| Punjabi Shahmukhi | — | Not supported | pnb_Arab token absent from NLLB distilled variants |

---

## Requirements

- Python 3.9+
- 8 GB RAM minimum
- FFmpeg installed and in PATH
- No GPU required

---

## Installation

```bash
mkdir punjabi_transcriber
cd punjabi_transcriber
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate

pip install faster-whisper transformers sentencepiece torch soundfile librosa
```

### Install FFmpeg (Windows)

Download from: https://github.com/BtbN/FFmpeg-Builds/releases

Download `ffmpeg-master-latest-win64-gpl.zip` (NOT the shared variant), extract, add `bin` folder to System PATH.

Verify:
```bash
ffmpeg -version
```

---

## Model Downloads

Downloaded automatically on first run and cached locally. All subsequent runs are 100% offline.

| Model | Size | Purpose |
|---|---|---|
| Whisper medium | ~1.5 GB | Audio transcription and English translation |
| NLLB-200 distilled 600M | ~2.4 GB | Text translation (English → Urdu, English → Punjabi) |

**Total: ~3.9 GB**

---

## Usage

1. Place your audio file in the project folder
2. Edit `transcribe.py` and set your filename:

```python
AUDIO_FILE = "your_audio.mp3"
```

3. Run:

```bash
python transcribe.py
```

Results are printed to terminal and saved to `results.txt`.

**Supported audio formats:** `.mp3` `.wav` `.m4a` `.ogg` `.flac` `.mp4`

---

## Configuration

```python
AUDIO_FILE   = "punjabi.mp3"   # Your audio file
DEVICE       = "cpu"           # Change to "cuda" for GPU
COMPUTE_TYPE = "int8"          # "int8" for CPU, "float16" for GPU
```

### Enable GPU (optional)

```python
DEVICE       = "cuda"
COMPUTE_TYPE = "float16"
```

Verify GPU is detected:
```bash
python -c "import torch; print(torch.cuda.is_available())"
```

---

## Sample Output

**Input (spoken):** Hello ki hall ay, theek ho, ki karday pay ho, baki sb da ki hall ay

```
ENGLISH:
Hello, how are you? What are you doing? How are the rest of the people?

URDU:
ہیلو، آپ کیسے ہیں؟ آپ کیا کر رہے ہیں؟ باقی سب کیسے ہیں؟

PUNJABI (Gurmukhi):
ਹੈਲੋ, ਤੁਸੀਂ ਕਿਵੇਂ ਹੋ? ਤੁਸੀਂ ਕੀ ਕਰ ਰਹੇ ਹੋ? ਬਾਕੀ ਸਾਰੇ ਕਿਵੇਂ ਹਨ?
```

---

## Key Findings

- **NLLB-200 Shahmukhi limitation:** Both the 600M and 1.3B distilled variants are missing the `pnb_Arab` token for Punjabi Shahmukhi despite Meta's documentation claiming support. Confirmed by downloading and inspecting the tokenizer before committing to the full model download.
- **Formal output tone:** Because translation goes through English, the Urdu output has a formal translated feel rather than natural colloquial phrasing.
- **Best English output** of all three phases.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ffmpeg not found` | Add FFmpeg to PATH, open a new terminal |
| `Module not found` | Make sure venv is activated |
| Script appears frozen | Model is downloading silently — wait for 3.9 GB |
| Poor Urdu accuracy | Expected — use Phase 2 (SeamlessM4T) for better Urdu |

---

## License

| Component | License |
|---|---|
| Whisper (faster-whisper) | MIT |
| NLLB-200 | CC-BY-NC 4.0 — non-commercial use only |
| PyTorch | BSD |

---

## Related

- [Phase 2 — SeamlessM4T v2](../seamless_transcriber/README.md) — better Urdu and native Shahmukhi support
- [Phase 3 — MMS + Whisper](../mms_transcriber/README.md) — lightest model, best for low-spec hardware
