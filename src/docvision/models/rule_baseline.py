"""B0: a deterministic keyword, column and visual-row tagger."""

import re

from docvision.postprocess.decode import parse_amount

KEYWORDS = (
    (r"\bsub\s*total\b", "SUBTOTAL"),
    (r"\b(tax|ppn|pb1)\b", "TAX"),
    (r"\b(service|layanan)\b", "SERVICE"),
    (r"\b(discount|diskon|potongan)\b", "DISCOUNT"),
    (r"\b(total|jumlah)\b", "TOTAL"),
)


def predict(words, boxes, image=None):
    rows = []
    for i in sorted(range(len(words)), key=lambda i: boxes[i][1] + boxes[i][3]):
        box = boxes[i]
        center = (box[1] + box[3]) / 2
        if not rows or abs(center - rows[-1][0]) > max(1, (box[3] - box[1]) * 0.65):
            rows.append((center, []))
        rows[-1][1].append(i)
    tags = ["O"] * len(words)
    for _, row in rows:
        row.sort(key=lambda i: boxes[i][0])
        numbers = [i for i in row if parse_amount(words[i]) is not None]
        if not numbers:
            continue
        text = " ".join(words[i].casefold() for i in row)
        kind = next((kind for regex, kind in KEYWORDS if re.search(regex, text)), None)
        if kind:
            tags[numbers[-1]] = "B-" + kind
            continue
        names = [
            i for i in row if i not in numbers and any(c.isalpha() for c in words[i])
        ]
        if names:
            for k, i in enumerate(names):
                tags[i] = ("I-" if k and names[k - 1] == i - 1 else "B-") + "ITEM_NAME"
            tags[numbers[-1]] = "B-PRICE"
            if len(numbers) >= 2:
                tags[numbers[0]] = "B-QTY"
            if len(numbers) >= 3:
                tags[numbers[-2]] = "B-UNIT_PRICE"
    return {"labels": tags, "probs": [0.55 if label != "O" else 0.0 for label in tags]}
