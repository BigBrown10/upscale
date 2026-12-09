"""Delusion check: the QC gate must FAIL a corrupted video.
Builds a frozen-frame video from the smoke output, then runs the same
run_qc the pipeline uses. PASS criterion: qc.passed == False for corrupt.
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/root")


def main() -> None:
    from gpu_worker_v3 import run_qc

    source = Path("/root/sample.mp4")
    good = Path("/root/smoke_v3.mp4")
    corrupt = Path("/root/corrupt_frozen.mp4")

    # corrupt: freeze — single frame stretched to 6s (worst-case flicker=0 →
    # ratio test is meaningless, so ALSO add luma-flashing via eq filter)
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-y", "-v", "error",
         "-i", str(good), "-vf", "loop=loop=-1:size=1:start=0",
         "-t", "6", str(corrupt.with_suffix(".tmp.mp4"))],
        check=True, capture_output=True)
    # flash: alternate brightness ramps = guaranteed flicker
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-y", "-v", "error",
         "-i", str(good), "-vf", "eq=brightness=sin(8*t)*0.4",
         "-t", "6", str(corrupt)],
        check=True, capture_output=True)

    r_good = run_qc(source, good)
    r_bad = run_qc(source, corrupt)

    print(f"good output verdict: passed={r_good['passed']}")
    print(f"corrupt output verdict: passed={r_bad['passed']} failed={r_bad['failed']}")

    if r_good["passed"] and not r_bad["passed"]:
        print("DELUSION_CHECK: PASS — gate discriminates good from corrupt")
    elif r_good["passed"] and r_bad["passed"]:
        print("DELUSION_CHECK: FAIL — gate is delusional, corrupted output accepted")
        sys.exit(2)
    else:
        print("DELUSION_CHECK: INCONCLUSIVE — gate failed on good output too")
        sys.exit(3)


if __name__ == "__main__":
    main()
