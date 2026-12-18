"""Count what a reviewer changed. Shared by the dashboard and the review-effort metric."""

from __future__ import annotations

from itertools import zip_longest
from typing import Any

ITEM_FIELDS = ("name", "qty", "unit_price", "price")
TOTAL_FIELDS = ("subtotal", "tax", "service", "discount", "total")


def field_text(value: Any) -> str:
    if isinstance(value, dict):
        value = value.get("text")
    return str(value).strip() if value is not None else ""


def changed_fields(prediction: dict[str, Any], correction: dict[str, Any]) -> list[str]:
    """Return the paths of added, edited and removed fields, e.g. ``menu[0].price``."""
    changed = []
    items = zip_longest(prediction.get("menu") or [], correction.get("menu") or [])
    for index, (before, after) in enumerate(items):
        before = before if isinstance(before, dict) else {}
        after = after if isinstance(after, dict) else {}
        changed += [
            f"menu[{index}].{key}"
            for key in ITEM_FIELDS
            if field_text(before.get(key)) != field_text(after.get(key))
        ]
    changed += [
        key
        for key in TOTAL_FIELDS
        if field_text(prediction.get(key)) != field_text(correction.get(key))
    ]
    return changed
