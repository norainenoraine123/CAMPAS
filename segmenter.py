"""
Finds where signs happen in a video, using MediaPipe Hands.
Used by recognizer.py. Test on its own:  python segmenter.py video.mp4
"""
import sys
import numpy as np
import cv2

try:
    import mediapipe as mp
    _hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2, model_complexity=0,
                                      min_detection_confidence=0.5, min_tracking_confidence=0.5)
    AVAILABLE = True
except Exception as e:                      # mediapipe missing or broken: recognizer falls back to sliding windows
    print("[SEG] MediaPipe unavailable:", e)
    AVAILABLE = False

# ---------------- settings you may tune (frames are at 25 per second) ----------------
GAP = 8               # hands lost for up to this many frames inside a sign still count as one sign
MIN_SEG = 10          # ignore anything shorter than this (0.4 s)
PAD = 5               # frames of extra context added before and after each segment
SPLIT_AT_PAUSES = True    # cut a long hand-up stretch into several signs at short pauses
PAUSE = 8             # a pause is this many nearly-still frames in a row (0.32 s)
STILL_SPEED = 0.006   # movement below this per frame counts as still (raise it if signs are split too much)
# --------------------------------------------------------------------------------------

def hand_signal(rgb_frames):
    """Per frame: are hands visible, and how fast are they moving."""
    present, speed, prev = [], [], None
    for f in rgb_frames:
        res = _hands.process(f)
        if res.multi_hand_landmarks:
            pts = np.array([[p.x, p.y] for h in res.multi_hand_landmarks for p in h.landmark])
            c = pts.mean(axis=0)
            shape = pts - c
            present.append(True)
            if prev is not None and prev[1].shape == shape.shape:
                speed.append(float(np.linalg.norm(c - prev[0]) + np.abs(shape - prev[1]).mean()))
            else:
                speed.append(1.0)           # number of hands changed: treat as movement
            prev = (c, shape)
        else:
            present.append(False)
            speed.append(0.0)
            prev = None
    return np.array(present, dtype=bool), np.array(speed, dtype=float)

def _fill_gaps(mask, gap):
    a, n, i = mask.copy(), len(mask), 0
    while i < n:
        if not a[i]:
            j = i
            while j < n and not a[j]:
                j += 1
            if i > 0 and j < n and (j - i) <= gap:
                a[i:j] = True
            i = j
        else:
            i += 1
    return a

def _runs(mask):
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out

def _split_at_pauses(s, e, speed, still_speed=None):
    thr = STILL_SPEED if still_speed is None else still_speed
    still = speed[s:e] < thr
    cuts, i = [], 0
    while i < len(still):
        if still[i]:
            j = i
            while j < len(still) and still[j]:
                j += 1
            if (j - i) >= PAUSE and i > 0 and j < len(still):
                cuts.append(s + (i + j) // 2)
            i = j
        else:
            i += 1
    pieces, start = [], s
    for c in cuts:
        if c - start >= MIN_SEG and e - c >= MIN_SEG:
            pieces.append((start, c))
            start = c
    pieces.append((start, e))
    return pieces

def segments_from_signal(present, speed, still_speed=None):
    """Same logic as find_segments, but from a ready-made (hands present, speed) signal. Returns (segments, active)."""
    active = _fill_gaps(present, GAP)
    n = len(active)
    segs = []
    for s, e in _runs(active):
        if e - s < MIN_SEG:
            continue
        pieces = _split_at_pauses(s, e, speed, still_speed) if SPLIT_AT_PAUSES else [(s, e)]
        for a, b in pieces:
            segs.append((max(0, a - PAD), min(n, b + PAD)))
    return segs, active

def find_segments(rgb_frames, return_signal=False):
    """Returns [(start, end), ...] frame ranges (end exclusive), one per sign."""
    present, speed = hand_signal(rgb_frames)
    segs, active = segments_from_signal(present, speed)
    return (segs, active, speed) if return_signal else segs

if __name__ == "__main__":
    cap = cv2.VideoCapture(sys.argv[1])
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps < 1 or fps > 240:
        fps = 25.0
    step, i, nxt, frames = max(1.0, fps / 25.0), 0, 0.0, []
    while len(frames) < 600:
        ok, bgr = cap.read()
        if not ok:
            break
        if i >= nxt:
            h, w = bgr.shape[:2]
            frames.append(cv2.cvtColor(cv2.resize(bgr, (320, int(round(h * 320 / w)))), cv2.COLOR_BGR2RGB))
            nxt += step
        i += 1
    cap.release()
    segs, active, speed = find_segments(frames, return_signal=True)
    print(f"{len(frames)} frames at 25 fps = {len(frames) / 25:.1f} s")
    print("hands active ('#') per frame:")
    line = "".join("#" if a else "." for a in active)
    for k in range(0, len(line), 50):
        print(f"{k:4d} {line[k:k + 50]}")
    print("speed percentiles (10/50/90):", np.round(np.percentile(speed[active], [10, 50, 90]), 4) if active.any() else "no hands found")
    print("segments:")
    for a, b in segs:
        print(f"  frames {a}-{b}  ({a / 25:.1f}s to {b / 25:.1f}s)")
    if not segs:
        print("  none found -> recognizer will fall back to sliding windows")
