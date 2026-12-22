import re
import json
import tarfile
from tqdm import tqdm
from multiprocessing import Pool, cpu_count

TAR_FILE = "/mnt/ai-datasets/allice-research.tar.gz"
OUTPUT_FILE = "/mnt/training-data/cleaned/obsidian.jsonl"

def clean_note(text):
    text = re.sub(r'^---\n.*?\n---\n', '', text, flags=re.DOTALL)
    text = re.sub(r'\[\[([^\]]+)\]\]', r'\1', text)
    text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)
    text = re.sub(r'This article is issued from Wikipedia.*$', '', text, flags=re.DOTALL)
    text = re.sub(r'\*{1,3}([^\*]+)\*{1,3}', r'\1', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()

print("Processing tar file directly...")
written = 0
skipped = 0

with tarfile.open(TAR_FILE, 'r:gz') as tar:
    members = [m for m in tar.getmembers() if m.name.endswith('.md')]
    print(f"Found {len(members)} markdown files")
    
    with open(OUTPUT_FILE, 'w') as out:
        for member in tqdm(members):
            try:
                f = tar.extractfile(member)
                if f is None:
                    continue
                text = f.read().decode('utf-8', errors='ignore')
                cleaned = clean_note(text)
                if len(cleaned) < 100:
                    skipped += 1
                    continue
                out.write(json.dumps({"text": cleaned, "source": "obsidian"}) + '\n')
                written += 1
            except:
                skipped += 1

print(f"Written: {written}, Skipped: {skipped}")

