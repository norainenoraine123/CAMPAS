"""
Shared landmark features for CAMPAS (used for building the dataset, training, and live recognition).
One frame = 140 numbers:  upper-body pose (7 points x,y) + left hand (21 x,y,z) + right hand (21 x,y,z),
all centred on the middle of the shoulders and divided by the shoulder width, so camera distance and position stop mattering.
Missing hands/pose are all zeros.
"""
import numpy as np
import cv2

POSE_KEEP = [0, 11, 12, 13, 14, 15, 16]      # nose, shoulders, elbows, wrists  (MediaPipe pose indices)
N_POSE = len(POSE_KEEP)
POSE_END = N_POSE * 2                         # 14
LH = POSE_END                                 # left hand block starts here  (63 numbers)
RH = LH + 63                                  # right hand block starts here (63 numbers)
FEATURES = RH + 63                            # 140

def frame_features(res):
    """MediaPipe Holistic result -> 140 numbers."""
    out = np.zeros(FEATURES, np.float32)
    if res.pose_landmarks is None:
        return out
    p = res.pose_landmarks.landmark
    l, r = p[11], p[12]
    cx, cy = (l.x + r.x) / 2.0, (l.y + r.y) / 2.0
    scale = max(((l.x - r.x) ** 2 + (l.y - r.y) ** 2) ** 0.5, 1e-3)
    for k, idx in enumerate(POSE_KEEP):
        out[2 * k] = (p[idx].x - cx) / scale
        out[2 * k + 1] = (p[idx].y - cy) / scale
    for off, hand in ((LH, res.left_hand_landmarks), (RH, res.right_hand_landmarks)):
        if hand is not None:
            for j, lm in enumerate(hand.landmark):
                out[off + 3 * j] = (lm.x - cx) / scale
                out[off + 3 * j + 1] = (lm.y - cy) / scale
                out[off + 3 * j + 2] = lm.z / scale
    return out

def open_video(path):
    """Open a video and return (cap, rotate_code). Phone videos are often stored sideways with a
    'rotation' flag; OpenCV does not always apply it. Call fix_frame(frame, rotate_code) on every frame."""
    cap = cv2.VideoCapture(path)
    meta = 0
    try:
        meta = int(round(cap.get(cv2.CAP_PROP_ORIENTATION_META) or 0)) % 360
    except Exception:
        pass
    manual = False
    try:
        manual = bool(cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0))   # we rotate ourselves, never twice
    except Exception:
        pass
    code = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(meta)
    if code is not None and not manual and meta in (90, 270):
        # Could not switch auto-rotation off: look at the first frame to see if it was already turned upright.
        ok, fr = cap.read()
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        if ok and fr.shape[0] >= fr.shape[1]:
            code = None
    elif code is not None and not manual:
        code = None
    return cap, code

def fix_frame(frame, code):
    return cv2.rotate(frame, code) if code is not None else frame

def extract_video(path, target_fps=25.0, max_frames=600, width=360):
    """Video file -> (T, 140) array at about 25 frames per second."""
    import mediapipe as mp
    cap, rot = open_video(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps < 1 or fps > 240:
        fps = target_fps
    step = max(1.0, fps / target_fps)
    holistic = mp.solutions.holistic.Holistic(static_image_mode=False, model_complexity=0, smooth_landmarks=True,
                                              min_detection_confidence=0.5, min_tracking_confidence=0.5)
    feats, i, nxt = [], 0, 0.0
    try:
        while len(feats) < max_frames:
            ok, bgr = cap.read()
            if not ok:
                break
            if i >= nxt:
                bgr = fix_frame(bgr, rot)
                h, w = bgr.shape[:2]
                small = cv2.resize(bgr, (width, int(round(h * width / w))))
                feats.append(frame_features(holistic.process(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))))
                nxt += step
            i += 1
    finally:
        cap.release()
        holistic.close()
    return np.array(feats, dtype=np.float32) if feats else np.zeros((0, FEATURES), np.float32)

def resample(seq, n):
    """Pick n frames spread evenly over the sequence."""
    idx = np.round(np.linspace(0, len(seq) - 1, n)).astype(int)
    return seq[idx]

def mirror(feats):
    """Left-right mirrored copy (swaps the hands and pose sides). Used for training augmentation and optional flip at test time."""
    f = np.array(feats, dtype=np.float32, copy=True)
    pose = f[:, :POSE_END].reshape(-1, N_POSE, 2).copy()
    pose[:, :, 0] *= -1
    for a, b in ((1, 2), (3, 4), (5, 6)):                 # shoulders, elbows, wrists
        pose[:, [a, b]] = pose[:, [b, a]]
    lh = f[:, LH:RH].reshape(-1, 21, 3).copy()
    rh = f[:, RH:FEATURES].reshape(-1, 21, 3).copy()
    lh[:, :, 0] *= -1
    rh[:, :, 0] *= -1
    f[:, :POSE_END] = pose.reshape(-1, POSE_END)
    f[:, LH:RH] = rh.reshape(-1, 63)
    f[:, RH:FEATURES] = lh.reshape(-1, 63)
    return f

def hands_present(feats):
    return np.abs(feats[:, LH:]).sum(axis=1) > 0

def hand_speed(feats):
    """How fast the hands move between frames (in shoulder-widths). A hand appearing/disappearing counts as movement."""
    n = len(feats)
    speed = np.zeros(n, dtype=float)
    present = hands_present(feats)
    for t in range(n):
        if not present[t]:
            continue
        if t > 0 and present[t - 1]:
            speed[t] = float(np.abs(feats[t, LH:] - feats[t - 1, LH:]).mean())
        else:
            speed[t] = 1.0
    return present, speed
