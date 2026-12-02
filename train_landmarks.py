"""
Train the landmark classifier on landmark_data/ (made by build_popsign_dataset.py). Runs fine on a normal CPU.
Run: python train_landmarks.py
Makes: weights/campas_landmark.pt   (model + word list)
"""
import os, sys, glob, random, collections
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from landmarks import FEATURES, mirror, resample

DATA = "landmark_data"
OUT = os.path.join("weights", "campas_landmark.pt")
FRAMES = 32
EPOCHS = 40
BATCH = 32
LR = 2e-3
SEED = 0
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

def load(split):
    X, y = [], []
    base = os.path.join(DATA, split)
    for label in sorted(os.listdir(base)):
        for f in sorted(glob.glob(os.path.join(base, label, "*.npy"))):
            X.append(np.load(f)); y.append(label)
    return X, y

Xtr, ytr = load("train"); Xva, yva = load("val")
Xte, yte = load("test") if os.path.isdir(os.path.join(DATA, "test")) else ([], [])
labels = sorted(set(ytr))
assert len(labels) >= 2, "Need at least 2 words in landmark_data/train"
assert set(yva) <= set(labels), f"val has words not in train: {set(yva) - set(labels)}"
l2i = {l: i for i, l in enumerate(labels)}
print("words:", labels)
print("clips  train/val/test:", len(Xtr), len(Xva), len(Xte))
for l in labels:
    print(f"  {l:14s} train={ytr.count(l):4d} val={yva.count(l):3d} test={yte.count(l):3d}")

def augment(seq):
    n = len(seq)
    frac = random.uniform(0.8, 1.0)                       # random part of the sign (timing variation)
    m = max(10, int(n * frac)); s0 = random.randint(0, n - m)
    seq = seq[s0:s0 + m]
    if random.random() < 0.5:
        seq = mirror(seq)                                  # left/right (also covers mirrored selfie video)
    seq = resample(seq, FRAMES).copy()
    nz = seq != 0
    seq = seq * random.uniform(0.9, 1.1)
    seq = seq + np.random.normal(0, 0.01, seq.shape).astype(np.float32) * nz
    return seq

def plain(seq):
    return resample(seq, FRAMES)

class Net(nn.Module):
    def __init__(self, n_classes, feat=FEATURES, hid=128):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(feat * 2, hid), nn.ReLU(), nn.Dropout(0.2))
        self.gru = nn.GRU(hid, hid, num_layers=2, batch_first=True, bidirectional=True, dropout=0.3)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(hid * 4, n_classes))
    def forward(self, x):                                  # x: (batch, frames, 140)
        d = torch.zeros_like(x); d[:, 1:] = x[:, 1:] - x[:, :-1]          # movement between frames
        o, _ = self.gru(self.inp(torch.cat([x, d], dim=-1)))
        return self.head(torch.cat([o.mean(1), o.max(1)[0]], dim=-1))

def batch(X, y, idx, aug):
    f = augment if aug else plain
    xb = torch.from_numpy(np.stack([f(X[i]) for i in idx])).float()
    yb = torch.tensor([l2i[y[i]] for i in idx])
    return xb, yb

def evaluate(model, X, y):
    model.eval(); preds = []
    with torch.no_grad():
        for k in range(0, len(X), 64):
            xb, _ = batch(X, y, list(range(k, min(k + 64, len(X)))), False)
            preds += model(xb).argmax(1).tolist()
    acc = float(np.mean([labels[p] == t for p, t in zip(preds, y)])) if y else 0.0
    return acc, preds

model = Net(len(labels))
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
best = -1.0
os.makedirs("weights", exist_ok=True)
for ep in range(1, EPOCHS + 1):
    model.train()
    order = list(range(len(Xtr))); random.shuffle(order); tot = 0.0
    for k in range(0, len(order), BATCH):
        xb, yb = batch(Xtr, ytr, order[k:k + BATCH], True)
        loss = F.cross_entropy(model(xb), yb, label_smoothing=0.1)
        opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(yb)
    sched.step()
    acc, _ = evaluate(model, Xva, yva)
    print(f"epoch {ep:2d}  loss {tot/len(order):.3f}  val accuracy {acc:.0%}", flush=True)
    if acc >= best:
        best = acc
        torch.save({"state": model.state_dict(), "labels": labels, "frames": FRAMES, "features": FEATURES}, OUT)
print(f"\nbest validation accuracy {best:.0%}  -> saved {OUT}")

ck = torch.load(OUT, map_location="cpu")
model.load_state_dict(ck["state"])
if Xte:
    acc, preds = evaluate(model, Xte, yte); name = "TEST (signers never seen in training or validation)"
else:
    acc, preds = evaluate(model, Xva, yva); name = "VALIDATION"
y_used = yte if Xte else yva
print(f"\nFinal accuracy on {name}: {acc:.0%}")
print("per word:")
for l in labels:
    idx = [i for i, t in enumerate(y_used) if t == l]
    if idx:
        print(f"  {l:14s} {np.mean([labels[preds[i]] == l for i in idx]):.0%}  ({len(idx)} clips)")
conf = collections.Counter((t, labels[p]) for t, p in zip(y_used, preds) if labels[p] != t)
print("most common mistakes (signed -> heard):", conf.most_common(8))
