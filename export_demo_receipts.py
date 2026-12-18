from datasets import load_from_disk

ds = load_from_disk("data/raw/cord-v2")["validation"]
for i in range(10):
    ds[i]["image"].convert("RGB").save(f"demo_receipts/cord_val_{i}.jpg")
print("done")
