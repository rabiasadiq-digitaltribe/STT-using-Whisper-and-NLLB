from transformers import AutoTokenizer

print("Checking 1.3B tokenizer...")
tok = AutoTokenizer.from_pretrained(
    "facebook/nllb-200-1.3B",
    use_fast=False
)

all_tokens = tok.all_special_tokens
pnb = [t for t in all_tokens if "pnb" in t.lower()]
print(f"Punjabi Shahmukhi tokens: {pnb}")

# Also check
tok_id = tok.convert_tokens_to_ids("pnb_Arab")
print(f"pnb_Arab token ID: {tok_id}")
print(f"unk_token_id: {tok.unk_token_id}")

if tok_id != tok.unk_token_id:
    print("✅ CONFIRMED - pnb_Arab exists! Safe to download full model.")
else:
    print("❌ NOT FOUND - pnb_Arab missing even in 1.3B tokenizer.")