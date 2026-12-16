"""Join the frames of one episode side by side, at the recorded resolution (nothing is scaled):

    join_video.py <video dir> <out.mp4> [--left third] [--right head] [--speed 1] [--crf 14]

<video dir> = run_episode.py --video: <cam>/00000.png ... + frames.json. A thin bar above the pictures names the views
and shows the simulation time; the pictures themselves stay untouched. Views of unequal height are padded, not resized."""
import argparse
import glob
import json
import os
import subprocess
from pathlib import Path

BAR = 48
TITLE = {"third": "Third-person view", "head": "Robot head camera", "hand": "Hand follow view", "right_wrist": "Right wrist camera"}


def ffmpeg_env():
    """the geniesim rootfs ffmpeg needs three more library folders on the path"""
    env = dict(os.environ)
    root = env.get("SIM", "")
    extra = [p for n in ("pulseaudio", "blas", "lapack") for p in glob.glob(f"{root}/rootfs/usr/lib/x86_64-linux-gnu/{n}")] if root else []
    if extra:
        env["LD_LIBRARY_PATH"] = ":".join([*extra, env.get("LD_LIBRARY_PATH", "")])
    return env


def main():
    from PIL import Image, ImageDraw, ImageFont
    ap = argparse.ArgumentParser()
    ap.add_argument("video_dir")
    ap.add_argument("out")
    ap.add_argument("--left", default="third")
    ap.add_argument("--right", default="head")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--crf", type=int, default=14, help="14: no visible loss")
    a = ap.parse_args()
    d = Path(a.video_dir)
    meta = json.loads((d / "frames.json").read_text())
    n = min(len(list((d / c).glob("*.png"))) for c in (a.left, a.right))
    first = [Image.open(d / c / "00000.png") for c in (a.left, a.right)]
    H = max(i.height for i in first)
    W = sum(i.width for i in first)
    W, HH = W + W % 2, H + BAR + (H + BAR) % 2
    font = ImageFont.load_default(26)
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{HH}",
                          "-r", f"{meta['fps'] * a.speed:g}", "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", str(a.crf),
                          "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out], stdin=subprocess.PIPE, env=ffmpeg_env())
    for k in range(n):
        im = Image.new("RGB", (W, HH))
        dr, x = ImageDraw.Draw(im), 0
        for c in (a.left, a.right):
            f = Image.open(d / c / f"{k:05d}.png").convert("RGB")
            im.paste(f, (x, BAR))
            dr.text((x + 12, 8), TITLE.get(c, c), fill=(255, 255, 255), font=font)
            x += f.width
        t = f"t = {meta['t'][k]:.1f} s" + (f"   {a.speed:g}x" if a.speed != 1 else "")
        dr.text((W - 12 - dr.textlength(t, font=font), 8), t, fill=(255, 255, 255), font=font)
        p.stdin.write(im.tobytes())
    p.stdin.close()
    if p.wait():
        raise SystemExit("ffmpeg failed")
    print(f"[join_video] {n} frames {W}x{HH} {meta['fps'] * a.speed:g} fps -> {a.out} ({os.path.getsize(a.out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
