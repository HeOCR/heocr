"""Choose between the two existing readings of a Hebrew print line."""

import re


def _spaces(text: str) -> set[int]:
    """Number of non-space characters before each space."""
    return {space.start() - i for i, space in enumerate(re.finditer(" ", text))}


def keep_spaces(first: str, second: str, image, box=None) -> bool:
    """Keep Tesseract's word breaks only when every break is visible in the line.

    A long Hebrew run can be several words. Require plain Hebrew throughout,
    except for a final punctuation mark, and agreement on every character.
    """
    if (len(first) <= len(second) or not re.search("[א-ת]{8}", second)
            or not re.fullmatch(r"[א-ת]+(?: [א-ת]+)*[.,!?]?", second)
            or not re.fullmatch(r"[א-ת]{2,}(?: [א-ת]{2,})+[.,!?]?", first)
            or first.replace(" ", "") != second.replace(" ", "")):
        return False
    proposed = _spaces(first)
    if not _spaces(second) < proposed:
        return False

    import numpy as np

    gray = (image.crop(box) if box is not None else image).convert("L")
    if not gray.width or not gray.height:
        return False
    dark, paper = gray.getextrema()
    if paper - dark < 50:
        return False
    columns = np.flatnonzero((np.asarray(gray) < (dark + paper) / 2).any(axis=0))
    gaps = np.diff(columns) - 1
    # A single run of ink per character lets us locate the proposed spaces
    # exactly. Abstain on touching letters, broken strokes or ambiguous gaps.
    between = gaps[gaps > 0][::-1]  # Hebrew starts at the right
    if len(between) + 1 != len(first) - len(proposed):
        return False
    wide = between >= 0.15 * gray.height
    if set(np.flatnonzero(wide) + 1) != proposed or between[wide].min() < 2 * between[~wide].max():
        return False
    # Reject specks and fragments that happen to give the right run count.
    groups = np.split(columns, np.flatnonzero(gaps >= 0.15 * gray.height) + 1)
    pitches = [(g[-1] - g[0] + 1) / len(word) for g, word in zip(reversed(groups), first.split(), strict=True)]
    return bool(max(pitches) <= 1.8 * min(pitches))
