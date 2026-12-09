"""Fetch a short public-domain sample clip for a real-source pipeline test.

Targets: archive.org PD films first (most reliable, no bot-walls),
YouTube PD uploads as fallback. Keeps the smallest format that is still
a real SD source (>=240p), capped at ~60s.
"""
from __future__ import annotations

import sys
from pathlib import Path

OUT = Path(__file__).parent / "samples"

# Charade (1963) trailer — PD in the US (missing copyright notice), classic
# grain/grading; archive.org direct files as the primary route.
CANDIDATES = [
    ("https://www.youtube.com/watch?v=BL2JaW4RhLA", "charade_trailer"),   # PD trailer upload
]
ARCHIVE_TARGETS = [
    ("The_Strangler_1963", "strangler_sample"),     # 304p h.264 sample ~4MB, live
    ("hometown_story", "hometown_sample"),          # 240p 512kb mp4, live
]


def fetch_youtube(url: str, name: str, seconds: int = 45) -> Path | None:
    import yt_dlp
    OUT.mkdir(parents=True, exist_ok=True)
    outtmpl = str(OUT / f"{name}.%(ext)s")
    opts = {
        "format": "worst[height>=234]/worst",  # genuinely bad SD source
        "download_sections": [f"*0-{seconds}"],
        "outtmpl": outtmpl,
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
    }
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([url])
        hits = sorted(OUT.glob(f"{name}.*"))
        return hits[0] if hits else None
    except Exception as e:
        print(f"  youtube failed: {type(e).__name__}: {str(e)[:160]}")
        return None


def fetch_archive(identifier: str, name: str, seconds: int = 45) -> Path | None:
    """Direct-file route from archive.org (metadata API -> smallest mp4)."""
    import json as _json
    import urllib.request

    meta_url = f"https://archive.org/metadata/{identifier}"
    try:
        with urllib.request.urlopen(meta_url, timeout=30) as r:
            meta = _json.load(r)
        files = [f for f in meta.get("files", [])
                 if f.get("name", "").lower().endswith((".mp4", ".avi", ".ogv", ".mkv"))
                 and not f.get("name", "").startswith(("__ia_thumb", "thumbs/"))]
        if not files:
            print("  no mp4-family files in metadata")
            return None
        smallest = min(files, key=lambda f: int(f.get("size", 0)))
        dl = f"https://archive.org/download/{identifier}/{urllib.parse.quote(smallest['name'])}"
        dest = OUT / f"{name}.mp4"
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"  downloading {smallest['name']} ({int(smallest.get('size', 0))//1048576}MB)...")
        urllib.request.urlretrieve(dl, dest)
        return dest
    except Exception as e:
        print(f"  archive.org failed: {type(e).__name__}: {str(e)[:160]}")
        return None


import urllib.parse  # noqa: E402  (used above)

if __name__ == "__main__":
    for url, name in CANDIDATES[:1]:
        print(f"trying {name} ...")
        got = fetch_youtube(url, name)
        if got:
            print(f"OK: {got} ({got.stat().st_size // 1024}KB)")
            sys.exit(0)
    for ident, name in ARCHIVE_TARGETS:
        print(f"trying {ident} ...")
        got = fetch_archive(ident, name)
        if got:
            print(f"OK: {got} ({got.stat().st_size // 1048576}MB)")
            sys.exit(0)
    print("ALL SOURCES FAILED")
    sys.exit(1)
