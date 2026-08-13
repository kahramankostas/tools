import os
import subprocess
import sys
from pathlib import Path


def burn_subtitle(video, subtitle, output=None):
    video = Path(video)
    subtitle = Path(subtitle)

    if not video.exists():
        print("Video bulunamadı.")
        return

    if not subtitle.exists():
        print("SRT bulunamadı.")
        return

    if output is None:
        output = video.with_name(video.stem + "_altyazili.mp4")

    # Windows yolu için
    subtitle_path = subtitle.resolve().as_posix().replace(":", "\\:")

    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(video),
        "-vf",
        f"subtitles='{subtitle_path}'",
        "-c:a",
        "copy",
        str(output)
    ]

    subprocess.run(command)

    print("\nTamamlandı.")
    print(output)


if __name__ == "__main__":

    if len(sys.argv) < 3:
        print("Kullanım:")
        print("python burn_subtitle.py video.mp4 altyazi.srt")
        sys.exit()

    burn_subtitle(sys.argv[1], sys.argv[2])