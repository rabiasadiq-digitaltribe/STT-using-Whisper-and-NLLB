import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

from faster_whisper import WhisperModel
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

AUDIO_FILE   = "pan.mp3"
DEVICE       = "cpu"
COMPUTE_TYPE = "int8"

def transcribe(model, audio_path, lang, task="transcribe"):
    segments, info = model.transcribe(
        audio_path,
        language=lang,
        task=task,
        beam_size=5,
        best_of=5,
        temperature=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=500),
        condition_on_previous_text=False,
        no_speech_threshold=0.3,
        compression_ratio_threshold=2.4,
    )
    return list(segments), info

def translate_with_nllb(text, src_lang, tgt_lang, label):
    print(f"\n  Translating → {label}...")
    model_name = "facebook/nllb-200-distilled-600M"
    tokenizer  = AutoTokenizer.from_pretrained(model_name)
    nllb       = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    nllb.eval()

    tokenizer.src_lang = src_lang
    inputs = tokenizer(
        text,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512,
    )
    tgt_id = tokenizer.convert_tokens_to_ids(tgt_lang)
    with torch.no_grad():
        out = nllb.generate(
            **inputs,
            forced_bos_token_id=tgt_id,
            max_length=512,
            num_beams=4,
        )
    return tokenizer.batch_decode(out, skip_special_tokens=True)[0]

def main():
    if not os.path.exists(AUDIO_FILE):
        print(f"ERROR: '{AUDIO_FILE}' not found.")
        return

    print("=" * 55)
    print("  OFFLINE TRANSCRIPTION & TRANSLATION")
    print("=" * 55)

    print("\nLoading Whisper medium...")
    whisper = WhisperModel("medium", device=DEVICE, compute_type=COMPUTE_TYPE)
    print("✓ Whisper loaded.")

    # ── Step 1: Get English (most accurate output from Whisper) ──
    print("\n[1/3] Translating audio → English (most reliable)...")
    segs, _ = transcribe(whisper, AUDIO_FILE, lang="ur", task="translate")
    english_text = " ".join(s.text.strip() for s in segs)
    print(f"  ✓ English: {english_text}")

    # ── Step 2: English → Urdu via NLLB ──
    print("\n[2/3] Translating English → Urdu via NLLB...")
    urdu_text = translate_with_nllb(
        english_text,
        src_lang="eng_Latn",
        tgt_lang="urd_Arab",
        label="Urdu"
    )
    print(f"  ✓ Urdu: {urdu_text}")

    # ── Step 3: English → Punjabi Gurmukhi via NLLB ──
    print("\n[3/3] Translating English → Punjabi (Gurmukhi) via NLLB...")
    punjabi_text = translate_with_nllb(
        english_text,
        src_lang="eng_Latn",
        tgt_lang="pan_Guru",
        label="Punjabi Gurmukhi"
    )
    print(f"  ✓ Punjabi: {punjabi_text}")

    # ── Results ──
    print("\n" + "=" * 55)
    print("FINAL RESULTS")
    print("=" * 55)
    print(f"\n🟢 ENGLISH:\n{english_text}\n")
    print(f"🔵 URDU:\n{urdu_text}\n")
    print(f"🟣 PUNJABI (Gurmukhi):\n{punjabi_text}\n")

    with open("results.txt", "w", encoding="utf-8") as f:
        f.write(f"ENGLISH:\n{english_text}\n\n")
        f.write(f"URDU:\n{urdu_text}\n\n")
        f.write(f"PUNJABI (Gurmukhi):\n{punjabi_text}\n")
    print("✓ Saved to results.txt")

if __name__ == "__main__":
    main()