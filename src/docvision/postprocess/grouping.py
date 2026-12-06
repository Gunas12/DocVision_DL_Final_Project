"""Merge strongest compatible links first, preserving each field once per item."""

from itertools import combinations


def candidates(spans):
    return [
        (i, j)
        for i, j in combinations(range(len(spans)), 2)
        if spans[i].kind != spans[j].kind
    ]


def row_distance(left, right):
    a, b = left.field.box, right.field.box
    return abs(a[1] + a[3] - b[1] - b[3]) / (2 * max(1, min(a[3] - a[1], b[3] - b[1])))


def group_items(spans, hidden=None, head=None, row_threshold=0.3):
    pairs = candidates(spans)
    if head is None:
        edges = [(1 - row_distance(spans[i], spans[j]), i, j) for i, j in pairs]
        threshold = row_threshold
    else:
        scores = head.score(spans, hidden, pairs)
        edges = [(score, i, j) for score, (i, j) in zip(scores, pairs)]
        threshold = head.threshold
    owner = list(range(len(spans)))
    members = {i: [i] for i in owner}
    for score, i, j in sorted(edges, key=lambda edge: (-edge[0], edge[1], edge[2])):
        if score < threshold:
            break
        a, b = owner[i], owner[j]
        if a == b or {spans[k].kind for k in members[a]} & {
            spans[k].kind for k in members[b]
        }:
            continue
        for k in members[b]:
            owner[k] = a
        members[a].extend(members.pop(b))
    return [
        [spans[k] for k in sorted(row)] for row in sorted(members.values(), key=min)
    ]
