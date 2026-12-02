"""
Download PopSign signs one at a time, turn each video into landmark features, delete the video.
Only a small sample of clips per sign is used (spread across signers), so you never need the whole 1.1 TB.

Example:
  python build_popsign_dataset.py --signs book,drink,eat,help,mother,more,milk,dog --other-signs cat,bird,hat,water
Output:  landmark_data/<split>/<sign>/<clip>.npy      (split = train / val / test, split by PopSign signers)
Safe to stop and run again: finished signs are skipped.
"""
import os, sys, math, time, shutil, random, argparse, tarfile, collections, subprocess, urllib.request, urllib.error
import numpy as np
from landmarks import extract_video

BASE = "https://signdata.cc.gatech.edu/data"
DATASET, CATEGORY = "popsign_v1_0", "game"
VIDEO_EXT = (".mp4", ".mov", ".webm", ".mkv", ".avi")

ap = argparse.ArgumentParser()
ap.add_argument("--signs", required=True, help="comma-separated sign names, exactly as the .tar files are named on the PopSign site")
ap.add_argument("--other-signs", default="", help="extra signs used as the 'not one of ours' class (_other)")
ap.add_argument("--out", default="landmark_data")
ap.add_argument("--train-max", type=int, default=150, help="clips per sign for training")
ap.add_argument("--val-max", type=int, default=40)
ap.add_argument("--test-max", type=int, default=40)
ap.add_argument("--tmp", default="_popsign_tmp")
args = ap.parse_args()

signs = [s.strip() for s in args.signs.split(",") if s.strip()]
others = [s.strip() for s in args.other_signs.split(",") if s.strip()]
limits = {"train": args.train_max, "val": args.val_max, "test": args.test_max}
os.makedirs(args.tmp, exist_ok=True)

def _download_curl(curl, url, dest, tries):
    """curl.exe comes with Windows 10/11 and uses the Windows certificate store, so it copes with the certificate error Python hits."""
    probe = subprocess.run([curl, "-s", "-L", "-o", os.devnull, "-w", "%{http_code}", "-r", "0-0", url],
                           capture_output=True, text=True).stdout.strip()
    if probe == "404":
        return False
    if probe in ("401", "403"):
        raise RuntimeError(f"access denied (HTTP {probe}) for {url}")
    for attempt in range(1, tries + 1):
        rc = subprocess.run([curl, "-L", "--fail", "--progress-bar", "-C", "-", "-o", dest, url]).returncode
        if rc == 0:
            return True
        if rc == 33 and os.path.exists(dest):          # server refused to resume: start the file again
            os.remove(dest)
        print(f"    curl error {rc}, try {attempt}/{tries}")
        time.sleep(3)
    raise RuntimeError("download failed: " + url)

def download(url, dest, tries=3):
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if curl:
        return _download_curl(curl, url, dest, tries)
    for attempt in range(1, tries + 1):                 # fallback without curl
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(dest, "wb") as f:
                total = int(r.headers.get("Content-Length") or 0)
                done, last = 0, time.time()
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    if time.time() - last > 10:
                        print(f"    {done/1e6:,.0f} MB" + (f" of {total/1e6:,.0f} MB" if total else ""), flush=True)
                        last = time.time()
            return True
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return False
            print(f"    download error {e}, try {attempt}/{tries}")
        except Exception as e:
            print(f"    download error {e}, try {attempt}/{tries}")
        time.sleep(3)
    raise RuntimeError("download failed: " + url)

def signer_key(name):
    return os.path.basename(name).split("-")[0]       # file names start with the participant id

def pick(names, max_n, seed=0):
    """Take clips round-robin across signers so no single person dominates."""
    rng = random.Random(seed)
    groups = collections.defaultdict(list)
    for n in sorted(names):
        groups[signer_key(n)].append(n)
    for g in groups.values():
        rng.shuffle(g)
    keys, out = sorted(groups), []
    while len(out) < max_n and any(groups.values()):
        for k in keys:
            if groups[k] and len(out) < max_n:
                out.append(groups[k].pop())
    return out

def process(sign, label, split, max_n):
    outdir = os.path.join(args.out, split, label)
    marker = os.path.join(outdir, f"_done_{sign}")
    if os.path.exists(marker):
        print(f"[{split}] {sign}: already done")
        return
    os.makedirs(outdir, exist_ok=True)
    url = f"{BASE}/{DATASET}/{CATEGORY}/{split}/{sign}.tar"
    tar_path = os.path.join(args.tmp, f"{split}_{sign}.tar")
    print(f"[{split}] {sign}: downloading {url}", flush=True)
    if not download(url, tar_path):
        print(f"    NOT FOUND (404). Check the sign name on {BASE}/{DATASET}/{CATEGORY}/{split}/")
        return
    saved = 0
    try:
        with tarfile.open(tar_path) as tf:
            members = {m.name: m for m in tf.getmembers() if m.isfile() and m.name.lower().endswith(VIDEO_EXT)}
            chosen = pick(list(members), max_n)
            print(f"    {len(members)} videos in the file, using {len(chosen)}", flush=True)
            for k, name in enumerate(chosen, 1):
                stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in os.path.splitext(os.path.basename(name))[0])
                npy = os.path.join(outdir, f"{sign}_{stem}.npy")
                if os.path.exists(npy):
                    saved += 1
                    continue
                tmp_video = os.path.join(args.tmp, "clip" + os.path.splitext(name)[1].lower())
                with tf.extractfile(members[name]) as src, open(tmp_video, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                feats = extract_video(tmp_video)
                os.remove(tmp_video)
                if len(feats) >= 10 and (np.abs(feats[:, 14:]).sum() > 0):     # skip clips where no hand was ever found
                    np.save(npy, feats)
                    saved += 1
                if k % 20 == 0:
                    print(f"    {k}/{len(chosen)} processed", flush=True)
    finally:
        if os.path.exists(tar_path):
            os.remove(tar_path)
    open(marker, "w").write(str(saved))
    print(f"    saved {saved} clips for {label} ({split})", flush=True)

for split, mx in limits.items():
    for sign in signs:
        process(sign, sign, split, mx)
    if others:
        per_other = max(5, math.ceil(mx / len(others)))
        for sign in others:
            process(sign, "_other", split, per_other)
print("\nDone. Next: python train_landmarks.py")