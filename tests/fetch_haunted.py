"""Fetch the 480p House on Haunted Hill (1959, PD) 60s sample for the 4x test."""
import subprocess
import urllib.request
from pathlib import Path

OUT = Path(__file__).parent / "samples"
OUT.mkdir(parents=True, exist_ok=True)

# stream-download first 60s without pulling the full 804MB
url = "https://archive.org/download/house_on_haunted_hill_ipod/house_on_haunted_hill.mp4"
dest = OUT / "haunted_full.mp4"
if not dest.exists():
    print("streaming first 60s from the 804MB print (no full download)...")
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-y", "-v", "error",
         "-ss", "120", "-i", url,  # start at 2min = title scene with faces
         "-t", "60", "-c:v", "libx264", "-crf", "16", "-c:a", "aac",
         str(dest)],
        check=True)
print("OK:", dest, dest.stat().st_size // 1048576, "MB")
