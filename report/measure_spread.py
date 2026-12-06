"""Measure projected garment width in the published fixed-camera spread clip."""
import argparse
import csv
import io
import math
import subprocess
from pathlib import Path

CLIP = Path(__file__).resolve().parents[1] / "media/bimanual_spread_20261204_175332.mp4"
CUTOFFS = (12, 20, 28)


def decode_frames(path, ffmpeg):
    """Read consecutive RGB frames, keeping the published crop and frame order."""
    proc = subprocess.run(
        [ffmpeg, "-nostdin", "-v", "error", "-i", str(path), "-map", "0:v:0",
         "-vsync", "0", "-pix_fmt", "rgb24", "-c:v", "ppm", "-f", "image2pipe", "-"],
        stdout=subprocess.PIPE, check=True,
    )
    stream = io.BytesIO(proc.stdout)
    while magic := stream.readline():
        if magic.strip() != b"P6":
            raise ValueError("Expected a binary RGB frame from FFmpeg")
        width, height = map(int, stream.readline().split())
        if stream.readline().strip() != b"255":
            raise ValueError("Expected 8-bit channels")
        data = stream.read(3 * width * height)
        if len(data) != 3 * width * height:
            raise ValueError("Incomplete RGB frame")
        yield width, data


def horizontal_quantile(counts, fraction):
    """Nearest-rank quantile of the horizontal pixel coordinates."""
    rank = math.ceil(fraction * sum(counts))
    if rank == 0:
        raise ValueError("No pixels passed the color threshold")
    cumulative = 0
    for x, n in enumerate(counts):
        cumulative += n
        if cumulative >= rank:
            return x


def measure_frame(width, data):
    columns = {cutoff: [0] * width for cutoff in CUTOFFS}
    for index in range(0, len(data), 3):
        red, green, blue = data[index:index + 3]
        difference = blue - max(red, green)
        if blue < 36 or difference < CUTOFFS[0]:
            continue
        x = (index // 3) % width
        for cutoff, counts in columns.items():
            if difference >= cutoff:
                counts[x] += 1
    for cutoff, counts in columns.items():
        left = horizontal_quantile(counts, 0.05)
        right = horizontal_quantile(counts, 0.95)
        yield cutoff, sum(counts), left, right, right - left


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", type=Path, default=CLIP)
    parser.add_argument("--ffmpeg", default="ffmpeg", help="FFmpeg executable")
    parser.add_argument("--csv", type=Path, help="Optional output of per-frame measurements")
    args = parser.parse_args()
    rows = []
    for frame, (width, rgb) in enumerate(decode_frames(args.clip, args.ffmpeg)):
        rows.extend((frame, *values) for values in measure_frame(width, rgb))
    if not rows:
        raise ValueError("Clip contained no video frames")
    if args.csv:
        with args.csv.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["frame", "cutoff", "pixel_count", "x05_px", "x95_px", "span_px"])
            writer.writerows(rows)
    print("frames:", rows[-1][0] + 1)
    print("blue cutoff   first span (px)   last span (px)   change (px)")
    for cutoff in CUTOFFS:
        spans = [row[-1] for row in rows if row[1] == cutoff]
        print(f"{cutoff:11} {spans[0]:17} {spans[-1]:16} {spans[-1]-spans[0]:13}")


if __name__ == "__main__":
    main()
