"""
Downloads GoEmotions using HuggingFace datasets library.
Bypasses URL blocking — works even when raw GitHub/HF URLs are blocked.

Run:
    py -m pip install datasets
    py data/download_hf.py
"""

import os
import csv
import random
from collections import defaultdict, Counter

random.seed(42)

OUT_SAMP = "data/real_data_sample.csv"
OUT_FULL = "data/real_data_full.csv"
SAMPLE_PER_CLASS = 1000  # 6k balanced sample

EKMAN_MAP = {
    "admiration":"joy","amusement":"joy","approval":"joy","caring":"joy",
    "desire":"joy","excitement":"joy","gratitude":"joy","joy":"joy",
    "love":"joy","optimism":"joy","pride":"joy","relief":"joy",
    "disappointment":"sadness","grief":"sadness","remorse":"sadness","sadness":"sadness",
    "anger":"anger","annoyance":"anger","disapproval":"anger",
    "fear":"fear","nervousness":"fear",
    "confusion":"surprise","curiosity":"surprise","realization":"surprise","surprise":"surprise",
    "disgust":"disgust","embarrassment":"disgust",
}

def download_and_save():
    print("\n── Downloading GoEmotions via HuggingFace library ───")
    print("  (This bypasses URL blocks — uses Python API instead)\n")

    try:
        from datasets import load_dataset
    except ImportError:
        print("  ERROR: datasets library not installed.")
        print("  Run:  py -m pip install datasets")
        return

    print("  Loading dataset... (may take 1-2 minutes first time)")
    ds = load_dataset("google-research-datasets/go_emotions", "simplified")
    print(f"  Downloaded! Splits: {list(ds.keys())}")

    # Get label names
    label_names = ds["train"].features["labels"].feature.names
    print(f"  Labels ({len(label_names)}): {label_names[:5]}...")

    # Parse all splits
    all_rows = []
    for split in ["train", "validation", "test"]:
        if split not in ds:
            continue
        for item in ds[split]:
            text   = item["text"].strip()
            labels = item["labels"]
            if not text or not labels:
                continue
            # Map first non-neutral label to Ekman
            for lid in labels:
                label = label_names[lid]
                if label in EKMAN_MAP:
                    all_rows.append({"text": text, "mood": EKMAN_MAP[label]})
                    break

    print(f"\n  Total rows parsed: {len(all_rows):,}")
    dist = Counter(r["mood"] for r in all_rows)
    for mood, cnt in sorted(dist.items()):
        print(f"    {mood:<10} {cnt:,}")

    # Save full dataset
    os.makedirs("data", exist_ok=True)
    random.shuffle(all_rows)
    with open(OUT_FULL, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["text_id","text","mood"])
        writer.writeheader()
        for i, r in enumerate(all_rows, 1):
            writer.writerow({"text_id":i, "text":r["text"], "mood":r["mood"]})
    print(f"\n  Full dataset saved: {OUT_FULL}  ({len(all_rows):,} rows)")

    # Save balanced sample
    by_class = defaultdict(list)
    for r in all_rows:
        by_class[r["mood"]].append(r)

    sampled = []
    print(f"\n  Balanced sample ({SAMPLE_PER_CLASS} per class):")
    for mood, items in sorted(by_class.items()):
        random.shuffle(items)
        take = items[:SAMPLE_PER_CLASS]
        sampled.extend(take)
        print(f"    {mood:<10} {len(take):,}  (available: {len(items):,})")

    random.shuffle(sampled)
    with open(OUT_SAMP, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["text_id","text","mood"])
        writer.writeheader()
        for i, r in enumerate(sampled, 1):
            writer.writerow({"text_id":i, "text":r["text"], "mood":r["mood"]})

    print(f"\n  Balanced sample saved: {OUT_SAMP}  ({len(sampled):,} rows)")
    print("\n  Done! Now run:  py -m streamlit run app.py")
    print("  The app will auto-retrain on the real GoEmotions data.")

if __name__ == "__main__":
    download_and_save()
