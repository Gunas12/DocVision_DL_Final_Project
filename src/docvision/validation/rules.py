"""Review routing. Prices are extended amounts; unit prices are per unit."""

from math import isclose


def validate(document, confidence_threshold=0.8, validation_options=None):
    options = validation_options or {}
    result = dict(document)
    # Problems found while reading the page cannot be recomputed from the fields.
    flags = [dict(warning) for warning in result.get("extraction_warnings", [])]

    def flag(kind, path, message):
        if options.get(
            {
                "format": "formats",
                "missing_field": "missing_fields",
                "low_confidence": "confidence",
            }.get(kind, kind),
            True,
        ):
            flags.append({"kind": kind, "field": path, "message": message})

    def check(field, path, numeric=True, required=False):
        if field is None:
            if required:
                flag("missing_field", path, "A required field is missing.")
            return None
        if field["confidence"] < confidence_threshold:
            flag(
                "low_confidence",
                path,
                "Field confidence is below the review threshold.",
            )
        value = field.get("value")
        if numeric and value is None:
            flag("format", path, "Check the numeric format.")
        return value

    def compare(expected, actual, path, message):
        if actual is not None and not isclose(
            expected, actual, abs_tol=0.020000001, rel_tol=0
        ):
            flag("arithmetic", path, message)

    values = {
        k: check(result.get(k), k.upper(), required=k == "total")
        for k in ("subtotal", "tax", "service", "discount", "total")
    }
    amounts = []
    for i, item in enumerate(result.get("menu", [])):
        path = f"menu[{i}]."
        check(item.get("name"), path + "name", numeric=False, required=True)
        qty = check(item.get("qty"), path + "qty")
        unit = check(item.get("unit_price"), path + "unit_price")
        price = check(
            item.get("price"), path + "price", required=qty is None or unit is None
        )
        if qty is not None and unit is not None:
            compare(
                qty * unit,
                price,
                path + "price",
                "Quantity times unit price differs from line price.",
            )
            if price is None:
                price = qty * unit
        amounts.append(price)
    if amounts and None not in amounts:
        compare(
            sum(amounts),
            values["subtotal"],
            "SUBTOTAL",
            "Line amounts differ from subtotal.",
        )
    adjustments = [
        values[k] if result.get(k) else 0 for k in ("tax", "service", "discount")
    ]
    base, message = (
        values["subtotal"],
        "Subtotal plus tax and service minus discount differs from total.",
    )
    if result.get("subtotal") is None and amounts and None not in amounts:
        # No printed subtotal: the line amounts are the only evidence for the total.
        base = sum(amounts)
        message = "Line amounts plus tax and service minus discount differ from total."
    if base is not None and None not in adjustments:
        tax, service, discount = adjustments
        compare(
            base + tax + service - abs(discount), values["total"], "TOTAL", message
        )
    result.update(review_flags=flags, needs_review=bool(flags))
    return result
