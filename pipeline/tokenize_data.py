import json
import numpy as np
from pathlib import Path
from transformers import AutoTokenizer
from tqdm import tqdm

CLEANED_DIR = "/mnt/training-data/cleaned"
OUTPUT_DIR = "/mnt/training-data/tokenized"
TOKENIZER_DIR = "/mnt/training-data/tokenizer"
CHUNK_SIZE = 100000  # Save every 100k tokens

Path(OUTPUT_DIR).mkdir(exist_ok=True)

tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR)
print(f"Loaded tokenizer, vocab size: {tokenizer.vocab_size}")

for jsonl_file in Path(CLEANED_DIR).glob("*.jsonl"):
    name = jsonl_file.stem
    output_file = Path(OUTPUT_DIR) / f"{name}.bin"

    if output_file.exists():
        print(f"Skipping {name} (already tokenized)")
        continue

    print(f"Tokenizing {name}...")
    buffer = []
    total = 0

    with open(jsonl_file) as f, open(output_file, 'ab') as out:
        for line in tqdm(f):
            try:
                text = json.loads(line)["text"]
                tokens = tokenizer.encode(text, add_special_tokens=False)
                buffer.extend(tokens)
                buffer.append(tokenizer.eos_token_id)

                if len(buffer) >= CHUNK_SIZE:
                    arr = np.array(buffer, dtype=np.uint16)
                    arr.tofile(out)
                    total += len(buffer)
                    buffer = []
            except:
                continue

        # Write remaining
        if buffer:
            arr = np.array(buffer, dtype=np.uint16)
            arr.tofile(out)
            total += len(buffer)

    print(f"Saved {total:,} tokens to {output_file}")

print("Done!")

