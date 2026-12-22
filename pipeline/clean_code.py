import os
import json
import pyarrow.parquet as pq
from pathlib import Path
from tqdm import tqdm

DATASETS = {
    "/mnt/ai-datasets/raw-data/github-code": "code",
    "/mnt/ai-datasets/raw-data/the-stack": "content",
    "/mnt/ai-datasets/raw-data/starcoderdata": "content",
}

OUTPUT_DIR = "/mnt/training-data/cleaned"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def clean_code(text):
    if not isinstance(text, str):
        return None
    text = text.strip()
    # Skip very short files
    if len(text) < 50:
        return None
    # Skip files that are mostly whitespace
    if len(text.replace('\n', '').replace(' ', '')) < 30:
        return None
    return text

for dataset_path, text_field in DATASETS.items():
    name = Path(dataset_path).name
    output_file = f"{OUTPUT_DIR}/{name}.jsonl"
    print(f"\nProcessing {name}...")
    
    parquet_files = list(Path(dataset_path).rglob("*.parquet"))
    print(f"Found {len(parquet_files)} parquet files")
    
    written = 0
    with open(output_file, 'w') as out:
        for pf in tqdm(parquet_files):
            try:
                table = pq.read_table(pf, columns=[text_field])
                for text in table[text_field].to_pylist():
                    cleaned = clean_code(str(text))
                    if cleaned:
                        out.write(json.dumps({"text": cleaned, "source": name}) + '\n')
                        written += 1
            except Exception as e:
                print(f"Error {pf}: {e}")
    
    print(f"Written {written} examples to {output_file}")

