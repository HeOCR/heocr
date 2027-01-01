"""Keep the two candidates at the line reader's decision, before later repairs."""

from difflib import SequenceMatcher


def joined(row):
    """Join only complete pairs whose differing pieces kept the same reader."""
    if len(row) == 1:
        return row[0].comparison
    pairs = [line.comparison for line in row]
    if not all(pairs):
        return None
    choices = {won for first, second, won, _ in pairs if first.split() != second.split()}
    if len(choices) != 1 or any(not a.strip() or not b.strip() for a, b, _, _ in pairs):
        return None
    return (" ".join(a for a, _, _, _ in pairs), " ".join(b for _, b, _, _ in pairs),
            choices.pop(), [word for _, _, _, words in pairs for word in words])


def place(line, original, placed):
    """A photo piece was already read twice. A whole-page line will be read next."""
    if original.comparison is None:
        line._comparison_words = tuple((w.text, w.confidence, placed(w.bbox)) for w in original.words)
    else:
        first, second, chosen, words = original.comparison
        line.ocr_readings = compare(first, second, chosen, [(w.text, w.confidence, placed(w.bbox)) for w in words])


def compare(first, second, chosen, words):
    """Half-open word ranges in the two logical strings. Never force splits into pairs."""
    left, right = first.split(), second.split()
    if not left or not right or left == right:
        return None
    differences = []
    for tag, i, j, k, end in SequenceMatcher(None, left, right, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        if j - i == end - k:
            differences.extend({"tesseract": [a, a + 1], "crnn": [b, b + 1]} for a, b in zip(range(i, j), range(k, end)))
        else:
            differences.append({"tesseract": [i, j], "crnn": [k, end]})
    pair = {"tesseract": first, "crnn": second, "selected": "crnn" if chosen else "tesseract",
            "differences": differences}
    if [text for text, _, _ in words] == left:
        pair["words"] = [{"bbox": [round(x, 2) for x in box],
                          **({"confidence": round(score, 2)} if 0 <= score <= 100 else {})}
                         for _, score, box in words]
    return pair
