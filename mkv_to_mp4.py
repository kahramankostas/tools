from pathlib import Path
import subprocess
import shutil
import re

# tqdm kontrolu ve ice aktarimi
try:
    from tqdm import tqdm
except ImportError:
    print("HATA: 'tqdm' kutuphanesi bulunamadi. Lutfen su komutla yukleyin: pip install tqdm")
    raise SystemExit(1)

def sureyi_saniyeye_cevir(zaman_str: str) -> float:
    """HH:MM:SS.ms formatindaki FFmpeg zaman bilgisini saniyeye cevirir."""
    saat, dakika, saniye = zaman_str.split(":")
    return int(saat) * 3600 + int(dakika) * 60 + float(saniye)

def video_suresini_al(dosya_yolu: Path) -> float:
    """ffprobe (veya ffmpeg) kullanarak videonun toplam suresini saniye cinsinden dondurur."""
    # Oncelikle ffprobe ile kesin sureyi almayi dene
    if shutil.which("ffprobe"):
        komut = [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(dosya_yolu)
        ]
        sonuc = subprocess.run(komut, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        try:
            return float(sonuc.stdout.strip())
        except ValueError:
            pass

    # ffprobe yoksa veya basarisiz olursa ffmpeg bilgisinden cek
    komut = ["ffmpeg", "-i", str(dosya_yolu)]
    sonuc = subprocess.run(komut, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    eslesme = re.search(r"Duration:\s*(\d+:\d+:\d+\.\d+)", sonuc.stderr)
    if eslesme:
        return sureyi_saniyeye_cevir(eslesme.group(1))
    return 0.0

# Islenecek klasor
klasor = Path("./TheOutsider")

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

# FFmpeg ciktisindaki anlik zamani yakalamak icin regex
zaman_deseni = re.compile(r"time=(\d+:\d+:\d+\.\d+)")

for sira, dosya in enumerate(dosyalar, start=1):

    cikti = dosya.with_suffix(".mp4")

    print(f"[{sira}/{len(dosyalar)}] Isleniyor: {dosya.name}")

    # Mevcut MP4 dosyasinin uzerine yazma
    if cikti.exists():
        print(" -> ATLANDI: MP4 dosyasi zaten mevcut.\n")
        atlanan += 1
        continue

    toplam_sure = video_suresini_al(dosya)

    komut = [
        "ffmpeg",
        "-y",  # Olası sorularda takilmamasi icin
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
        # FFmpeg ciktisini anlik okuyabilmek icin Popen kullaniyoruz
        surec = subprocess.Popen(
            komut,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace"
        )

        hata_loglari = []
        
        # Eger video suresi alindiysa yuzdelik bar goster, alinamazsa sadece gecen sureyi goster
        bar_format = "{l_bar}{bar}| {n:.1f}/{total:.1f}sn [{elapsed}<{remaining}, {rate_fmt}]" if toplam_sure > 0 else "{desc}: {n:.1f}sn islendi [{elapsed}]"
        
        with tqdm(
            total=round(toplam_sure, 1) if toplam_sure > 0 else None,
            unit="sn",
            desc="Dönüştürülüyor",
            bar_format=bar_format,
            ncols=85
        ) as pbar:
            
            # FFmpeg satir sonlarini \r ile guncelledigi icin stderr satirlarini anlik okuyoruz
            for satir in surec.stderr:
                hata_loglari.append(satir)
                # Bellek sismemesi icin sadece son 30 satiri tut
                if len(hata_loglari) > 30:
                    hata_loglari.pop(0)

                eslesme = zaman_deseni.search(satir)
                if eslesme:
                    gecen_sure = sureyi_saniyeye_cevir(eslesme.group(1))
                    if toplam_sure > 0:
                        # Bar'in %100'u gecmesini onle
                        guncel_deger = min(round(gecen_sure, 1), pbar.total)
                        pbar.n = guncel_deger
                        pbar.refresh()
                    else:
                        pbar.n = round(gecen_sure, 1)
                        pbar.refresh()

            surec.wait()

            # Islem basarili bittiyse bari tam %100'e tamamla
            if surec.returncode == 0 and toplam_sure > 0:
                pbar.n = pbar.total
                pbar.refresh()

        if surec.returncode == 0:
            print(f" -> BASARILI: {cikti.name}\n")
            basarili += 1
        else:
            print(f" -> HATA: {dosya.name}")
            print("".join(hata_loglari))
            print()
            # Yarim kalan bozuk cikti dosyasini temizle
            if cikti.exists():
                cikti.unlink()
            hatali += 1

    except KeyboardInterrupt:
        print("\n\nISLEM KULLANICI TARAFINDAN IPTAL EDILDI!")
        surec.kill()
        if cikti.exists():
            cikti.unlink()
        raise SystemExit(1)
    except Exception as e:
        print(f" -> ISLEM HATASI: {e}\n")
        hatali += 1

print("=" * 45)
print("DONUSTURME ISLEMI TAMAMLANDI")
print("=" * 45)
print(f"Toplam dosya : {len(dosyalar)}")
print(f"Basarili     : {basarili}")
print(f"Atlanan      : {atlanan}")
print(f"Hatali       : {hatali}")
print("=" * 45)