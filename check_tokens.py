import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M")
all_tokens = tokenizer.all_special_tokens

# Print ALL tokens containing common Punjabi-related strings
searches = ["pun", "pnb", "pan", "lah", "sha", "pak"]
for s in searches:
    found = [t for t in all_tokens if s in t.lower()]
    print(f"'{s}': {found}")

# Also print all _Arab tokens so we can see the full list
arab_tokens = sorted([t for t in all_tokens if "_Arab" in t])
print(f"\nAll _Arab tokens ({len(arab_tokens)} total):")
for t in arab_tokens:
    print(f"  {t}  →  ID: {tokenizer.convert_tokens_to_ids(t)}")