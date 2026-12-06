"""All counts are pooled before division. Undefined ratios serialize as null."""


def scores(tp, fp, fn):
    def ratio(a, b):
        return a / b if b else None

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
    }


def ece(observations, bins=10):
    """Each observation is (confidence, exact typed-span match)."""
    buckets = [[] for _ in range(bins)]
    for confidence, correct in observations:
        buckets[min(int(confidence * bins), bins - 1)].append(confidence - int(correct))
    n = sum(map(len, buckets))
    return sum(abs(sum(bucket)) for bucket in buckets) / n if n else None


def select_review_cutoff(by_cutoff):
    """Maximize receipt-level flag F1; break ties by false alarms, then cutoff."""
    return max(
        by_cutoff, key=lambda t: (by_cutoff[t]["f1"] or 0, -by_cutoff[t]["fp"], -t)
    )
