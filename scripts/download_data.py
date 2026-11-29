"""Download datasets into data/raw (git-ignored).

Usage:
    python scripts/download_data.py                 # CORD v2 (CC BY 4.0), default
    python scripts/download_data.py --docbank-txt   # DocBank annotation archive only (~3.2 GB, no images)
"""

import argparse
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORD_OUT = ROOT / "data" / "raw" / "cord-v2"
DOCBANK_DIR = ROOT / "data" / "raw" / "docbank"


def download_cord() -> None:
    from datasets import load_dataset, load_from_disk

    if CORD_OUT.exists():
        print(f"CORD already present at {CORD_OUT} (delete the folder to re-download).")
    else:
        ds = load_dataset("naver-clova-ix/cord-v2")  # train 800 / validation 100 / test 100
        ds.save_to_disk(str(CORD_OUT))
        print({split: len(d) for split, d in ds.items()})

    ds = load_from_disk(str(CORD_OUT))
    sample = ds["train"][0]
    gt = json.loads(sample["ground_truth"])
    print("columns:", ds["train"].column_names)
    print("image size:", sample["image"].size)
    print("ground_truth keys:", list(gt.keys()))
    print("first valid_line:", json.dumps(gt["valid_line"][0], ensure_ascii=False)[:500])


def download_docbank_txt() -> None:
    from huggingface_hub import hf_hub_download

    DOCBANK_DIR.mkdir(parents=True, exist_ok=True)
    path = hf_hub_download(
        repo_id="liminghao1630/DocBank",
        filename="DocBank_500K_txt.zip",
        repo_type="dataset",
        local_dir=str(DOCBANK_DIR),
    )
    print("downloaded:", path)

    # Inspect the archive without extracting it.
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
        print("entries:", len(names))
        print("first entries:", names[:5])
        first_txt = next(n for n in names if n.endswith(".txt"))
        with zf.open(first_txt) as f:
            lines = f.read().decode("utf8").splitlines()
        print("sample file:", first_txt, "| lines:", len(lines))
        for line in lines[:5]:
            print(repr(line))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--docbank-txt", action="store_true", help="download DocBank annotations")
    args = parser.parse_args()
    if args.docbank_txt:
        download_docbank_txt()
    else:
        download_cord()


if __name__ == "__main__":
    main()