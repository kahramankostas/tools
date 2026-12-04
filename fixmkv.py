
from pathlib import Path
import subprocess
import shutil

# Islenecek klasor
klasor = Path("./")

# FFmpeg kontrolu
if shutil.which("ffmpeg") is None:
    print("HATA: FFmpeg bulunamadi! PATH ayarini kontrol edin.")
    raise SystemExit(1)

# MKV dosyalarini bul
dosyalar = sorted(klasor.glob("*.mkv"))

if not dosyalar:
    print("Klasorde MKV dosyasi bulunamadi.")
    raise SystemExit(0)

print(f"\nToplam {len(dosyalar)} video bulundu.\n")

basarili = 0
atlanan = 0
hatali = 0

for sira, dosya in enumerate(dosyalar, start=1):

    cikti = dosya.with_suffix(".mp4")

    print(f"\n[{sira}/{len(dosyalar)}] Isleniyor: {dosya.name}")

    # Mevcut MP4 dosyasinin uzerine yazma
    if cikti.exists():
        print("ATLANDI: MP4 dosyasi zaten mevcut.")
        atlanan += 1
        continue

    komut = [
        "ffmpeg",
        "-i", str(dosya),
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-movflags", "+faststart",
        str(cikti)
    ]

    try:
        sonuc = subprocess.run(
            komut,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace"
        )

        if sonuc.returncode == 0:
            print(f"BASARILI: {cikti.name}")
            basarili += 1
        else:
            print(f"HATA: {dosya.name}")
            print(sonuc.stderr[-1000:])
            hatali += 1

    except Exception as e:
        print(f"ISLEM HATASI: {e}")
        hatali += 1

print("\n" + "=" * 45)
print("DONUSTURME ISLEMI TAMAMLANDI")
print("=" * 45)
print(f"Toplam dosya : {len(dosyalar)}")
print(f"Basarili     : {basarili}")
print(f"Atlanan      : {atlanan}")
print(f"Hatali       : {hatali}")
print("=" * 45)
