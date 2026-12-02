import re

# ---- Scoring settings (you can change these) -------------------------------------------
# True : a correct sign signed in the wrong place still counts as correct.
#        (forgiving: the learner may sign in a slightly different order)
# False: signs must come in the gloss order.
ALLOW_OUT_OF_ORDER = True
# ---------------------------------------------------------------------------------------

try:
    from passages import ALTERNATES
except ImportError:
    ALTERNATES = {}


def normalize(text):
    return re.findall(r"[\wñÑ'-]+", text.lower())


def _same(target_word, got_word):
    """A recognized sign matches a target sign if equal, or an accepted alternate."""
    if got_word == target_word:
        return True
    return got_word in ALTERNATES.get(target_word, [])


def _collapse(got, target):
    """The model can repeat a sign across neighbouring video windows (go go go).
    Merge runs of the same sign, unless the target itself repeats that sign back to back."""
    doubled = {target[i] for i in range(len(target) - 1) if target[i] == target[i + 1]}
    out = []
    for w in got:
        if out and out[-1] == w and w not in doubled:
            continue
        out.append(w)
    return out


def _align(target, got):
    """Best in-order match between target signs and recognized signs.
    One missed or extra sign does NOT spoil the signs after it.
    Returns match[i] = index in `got` matched to target[i] (equal), or None."""
    n, m = len(target), len(got)
    # cost[i][j] = cheapest way to align target[:i] with got[:j]
    cost = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        cost[i][0] = i
    for j in range(1, m + 1):
        cost[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            diff = 0 if _same(target[i - 1], got[j - 1]) else 1
            cost[i][j] = min(
                cost[i - 1][j - 1] + diff,  # match / replace
                cost[i - 1][j] + 1,         # target sign skipped
                cost[i][j - 1] + 1,         # extra sign
            )
    # walk back to see which target sign matched which recognized sign
    match = [None] * n
    pair = [None] * n  # recognized sign that replaced it (for "unrecognized")
    i, j = n, m
    while i > 0 and j > 0:
        diff = 0 if _same(target[i - 1], got[j - 1]) else 1
        if cost[i][j] == cost[i - 1][j - 1] + diff:
            if diff == 0:
                match[i - 1] = j - 1
            else:
                pair[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif cost[i][j] == cost[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return match, pair


def compare_passage(passage_id, passage_text, recognized, gloss=None):
    """
    passage_text : the English passage (only used if no gloss is given)
    recognized   : [{"word": "...", "confidence": 0.9}, ...] from the AI
    gloss        : list of ASL signs the learner must sign, in order (from passages.py)
    """
    if gloss:
        display_words = [g.capitalize() for g in gloss]
        target = [g.lower() for g in gloss]
    else:  # old behaviour: score the English words
        display_words = passage_text.split()
        target = [normalize(w)[0] if normalize(w) else "" for w in display_words]

    got = _collapse([r["word"].lower() for r in recognized], target)

    status = ["incorrect"] * len(target)  # default: missed/wrong
    match, pair = _align(target, got)
    used = set()
    for i, j in enumerate(match):
        if j is not None:
            status[i] = "correct"
            used.add(j)
        elif pair[i] is not None and got[pair[i]] == "<unk>":
            status[i] = "unrecognized"

    # Forgiving: a sign that was recognized but out of place still counts.
    if ALLOW_OUT_OF_ORDER:
        for i, t in enumerate(target):
            if status[i] == "correct":
                continue
            for j, g in enumerate(got):
                if j not in used and _same(t, g):
                    status[i] = "correct"
                    used.add(j)
                    break

    words = [{"word": w, "status": s} for w, s in zip(display_words, status)]
    correct = sum(1 for s in status if s == "correct")
    accuracy = (correct / len(target) * 100) if target else 0.0
    return {"passage_id": passage_id, "accuracy": accuracy, "words": words}