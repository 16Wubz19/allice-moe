def text_iterator():
    files = [
        Path(CLEANED_DIR) / "obsidian.jsonl",
        Path(CLEANED_DIR) / "fineweb.jsonl",
    ]
    for f in files:
        print(f"Reading {f.name}...")
        with open(f) as fp:
            for i, line in enumerate(fp):
                if i > 500000:  # Only first 500k lines per file
                    break
                try:
                    yield json.loads(line)["text"]
                except:
                    continue

