"""
Test one video:  python test_landmarks.py clip.mp4
Prints the hand-activity timeline and speeds (to tune STILL_SPEED), then the recognised words.
"""
import sys
import numpy as np
from landmarks import extract_video, hand_speed
import recognizer_landmarks as r

feats = extract_video(sys.argv[1])
present, speed = hand_speed(feats)
print(f"{len(feats)} frames = {len(feats)/25:.1f} s")
line = "".join("#" if p else "." for p in present)
for k in range(0, len(line), 50):
    print(f"{k:4d} {line[k:k+50]}")
if present.any():
    print("hand speed percentiles 10/50/90 (shoulder-widths per frame):", np.round(np.percentile(speed[present], [10, 50, 90]), 4))
print("recognised:", r.recognize_fsl(sys.argv[1]))
