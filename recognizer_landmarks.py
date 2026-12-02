"""
CAMPAS recognizer using the landmark model trained on PopSign (+ your own clips).
Same interface as the other recognizers:  recognize_fsl(video_path) -> [{"word": ..., "confidence": ...}, ...]
To use it in the server, change main.py to:   from recognizer_landmarks import recognize_fsl
"""
import os, glob
import numpy as np
import torch
import torch.nn as nn
import segmenter
from landmarks import FEATURES, extract_video, resample, mirror, hand_speed

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------- settings ----------------
WEIGHTS_GLOB   = os.path.join(HERE, "weights", "campas_landmark*.pt")   # one or several model files
OTHER_LABEL    = "_other"
CONF_THRESHOLD = 0.50
TTA_FLIP       = True      # also look at a mirrored copy and average (handles mirrored selfie video / left-handed signers)
FLIP_HORIZONTAL = False    # True if app videos come out mirrored compared with training
SEGMENT_MODE   = True
STILL_SPEED    = 0.012     # pause detection in shoulder-widths per frame; tune with test_landmarks.py
WINDOW         = 45        # fallback window length (frames)
WINDOW_STEP    = 15
MIN_HANDS_RATIO = 0.3
DEBUG          = True
# ------------------------------------------

class Net(nn.Module):                                   # must match train_landmarks.py
    def __init__(self, n_classes, feat=FEATURES, hid=128):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(feat * 2, hid), nn.ReLU(), nn.Dropout(0.2))
        self.gru = nn.GRU(hid, hid, num_layers=2, batch_first=True, bidirectional=True, dropout=0.3)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(hid * 4, n_classes))
    def forward(self, x):
        d = torch.zeros_like(x); d[:, 1:] = x[:, 1:] - x[:, :-1]
        o, _ = self.gru(self.inp(torch.cat([x, d], dim=-1)))
        return self.head(torch.cat([o.mean(1), o.max(1)[0]], dim=-1))

# Every file named weights/campas_landmark*.pt is loaded, e.g.
#   campas_landmark_1.pt, campas_landmark_2.pt, campas_landmark_3.pt
# Each one can know DIFFERENT words; their answers are combined in _combine().
_models = []                      # list of (model, labels, frames)
for _path in sorted(glob.glob(WEIGHTS_GLOB)):
    _ck = torch.load(_path, map_location="cpu")
    _m = Net(len(_ck["labels"]))
    _m.load_state_dict(_ck["state"])
    _m.eval()
    _models.append((_m, _ck["labels"], _ck["frames"]))
    print(f"[LM] loaded {os.path.basename(_path)}: {len([l for l in _ck['labels'] if l != OTHER_LABEL])} words")
if not _models:
    raise FileNotFoundError(f"No model files found: {WEIGHTS_GLOB}")
GLOSSES = sorted({l for _, labs, _ in _models for l in labs if l != OTHER_LABEL})
print(f"[LM] {len(_models)} model(s), {len(GLOSSES)} words in total")

try:
    from passages import PASSAGES
    _missing = sorted({w for t in PASSAGES.values() for w in t.lower().split()} - set(GLOSSES))
    if _missing:
        print("[LM] WARNING: these passage words are not in the model's vocabulary:", _missing)
except Exception:
    pass

def _combine(per_model):
    """per_model: for each model, a list of (label, probability) sorted high to low.
    A model only 'speaks' if its best guess is a real word (not _other).
    The most confident speaking model wins. If nobody speaks, the sign is unknown.
    Returns (confidence, label, top guesses)."""
    best = None
    for top in per_model:
        label, p = top[0]
        if label != OTHER_LABEL and (best is None or p > best[0]):
            best = (p, label)
    guess = sorted((g for top in per_model for g in top[:2]), key=lambda g: -g[1])[:5]
    guess = [(l, round(p, 2)) for l, p in guess]
    if best is None:
        return max(top[0][1] for top in per_model), OTHER_LABEL, guess
    return best[0], best[1], guess

def _classify(seq):
    per_model = []
    for model, labels, frames in _models:
        clip = resample(seq, frames)
        x = torch.from_numpy(clip[None]).float()
        with torch.no_grad():
            probs = torch.softmax(model(x), dim=1)[0]
            if TTA_FLIP:
                xm = torch.from_numpy(mirror(clip)[None]).float()
                probs = (probs + torch.softmax(model(xm), dim=1)[0]) / 2
        top = torch.topk(probs, min(3, len(labels)))
        per_model.append([(labels[int(i)], float(p)) for p, i in zip(top.values, top.indices)])
    return _combine(per_model)

def _to_word(conf, label):
    return label if (label != OTHER_LABEL and conf >= CONF_THRESHOLD) else "<unk>"

def recognize_fsl(video_path):
    feats = extract_video(video_path)
    if len(feats) == 0:
        return []
    if FLIP_HORIZONTAL:
        feats = mirror(feats)
    present, speed = hand_speed(feats)

    if SEGMENT_MODE:
        segs, _ = segmenter.segments_from_signal(present, speed, STILL_SPEED)
        if DEBUG:
            print(f"[LM] segments found: {segs}", flush=True)
        if segs:
            words = []
            for a, b in segs:
                conf, label, guess = _classify(feats[a:b])
                if DEBUG:
                    print(f"[LM] segment {a}-{b}: {guess}", flush=True)
                words.append({"word": _to_word(conf, label), "confidence": round(conf, 3)})
            return words
        if DEBUG:
            print("[LM] no hand segments found, using sliding windows", flush=True)

    words = []
    for s in range(0, max(1, len(feats) - WINDOW + 1), WINDOW_STEP):
        seg = feats[s:s + WINDOW]
        if present[s:s + WINDOW].mean() < MIN_HANDS_RATIO:
            continue
        conf, label, guess = _classify(seg)
        if DEBUG:
            print(f"[LM] frames {s}-{s + len(seg)}: {guess}", flush=True)
        if label == OTHER_LABEL:
            continue
        word = _to_word(conf, label)
        if words and words[-1]["word"] == word:
            words[-1]["confidence"] = max(words[-1]["confidence"], round(conf, 3))
        else:
            words.append({"word": word, "confidence": round(conf, 3)})
    return words