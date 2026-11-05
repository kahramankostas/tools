#!/usr/bin/env python3
"""
PDF Küçültücü
-------------
PDF içindeki resimleri yeniden sıkıştırır/küçültür, içerik akışlarını sıkıştırır
ve tekrar eden nesneleri birleştirir.

Kurulum:
    pip install pypdf pillow

Kullanım:
    python pdf_kucult.py girdi.pdf
    python pdf_kucult.py girdi.pdf -o cikti.pdf
    python pdf_kucult.py girdi.pdf --seviye yuksek
    python pdf_kucult.py girdi.pdf --kalite 50 --max-boyut 1200
    python pdf_kucult.py klasor/            (klasördeki tüm PDF'ler)
"""

import argparse
import sys
from pathlib import Path

from PIL import Image
from pypdf import PdfReader, PdfWriter

# Hazır seviyeler: (JPEG kalitesi, resmin en uzun kenarı için piksel sınırı)
SEVIYELER = {
    "dusuk": (85, 2400),   # az küçültme, yüksek kalite
    "orta": (70, 1600),    # dengeli (varsayılan)
    "yuksek": (50, 1100),  # güçlü küçültme, ekranda okunur kalite
}


def boyut_str(bayt: int) -> str:
    for birim in ("B", "KB", "MB", "GB"):
        if bayt < 1024:
            return f"{bayt:.1f} {birim}"
        bayt /= 1024
    return f"{bayt:.1f} TB"


def resmi_hazirla(img: Image.Image, max_boyut: int) -> Image.Image | None:
    """Resmi JPEG'e uygun hale getirir ve gerekirse küçültür.
    Şeffaflık içeren resimler için None döner (bozulmasın diye atlanır)."""
    if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
        return None
    if img.mode == "P":
        img = img.convert("RGB")
    elif img.mode == "CMYK":
        img = img.convert("RGB")
    elif img.mode not in ("RGB", "L"):
        img = img.convert("RGB")

    if max(img.size) > max_boyut:
        img = img.copy()
        img.thumbnail((max_boyut, max_boyut), Image.LANCZOS)
    return img


def pdf_kucult(girdi: Path, cikti: Path, kalite: int, max_boyut: int,
               metadata_sil: bool = False) -> tuple[int, int]:
    reader = PdfReader(girdi)
    if reader.is_encrypted:
        reader.decrypt("")  # şifresiz-açılabilen PDF'ler için

    writer = PdfWriter(clone_from=reader)

    islenen, atlanan = 0, 0
    for sayfa_no, sayfa in enumerate(writer.pages, start=1):
        try:
            resimler = list(sayfa.images)
        except Exception:
            resimler = []
        for resim in resimler:
            try:
                yeni = resmi_hazirla(resim.image, max_boyut)
                if yeni is None:
                    atlanan += 1
                    continue
                resim.replace(yeni, quality=kalite)
                islenen += 1
            except Exception as e:
                atlanan += 1
                print(f"  ! Sayfa {sayfa_no}: bir resim atlandı ({e})", file=sys.stderr)

        # Sayfa içerik akışını sıkıştır
        try:
            sayfa.compress_content_streams(level=9)
        except Exception:
            pass

    # Aynı olan nesneleri birleştir, kullanılmayanları at
    writer.compress_identical_objects(remove_identicals=True, remove_orphans=True)

    if metadata_sil:
        writer.metadata = None

    with open(cikti, "wb") as f:
        writer.write(f)

    print(f"  Resim: {islenen} sıkıştırıldı, {atlanan} atlandı")
    return girdi.stat().st_size, cikti.stat().st_size


def main():
    p = argparse.ArgumentParser(description="PDF dosyalarını küçültür.")
    p.add_argument("girdi", type=Path, help="PDF dosyası veya PDF içeren klasör")
    p.add_argument("-o", "--cikti", type=Path,
                   help="Çıktı dosyası (varsayılan: <ad>_kucuk.pdf)")
    p.add_argument("-s", "--seviye", choices=SEVIYELER, default="orta",
                   help="Sıkıştırma seviyesi (varsayılan: orta)")
    p.add_argument("-k", "--kalite", type=int,
                   help="JPEG kalitesi 1-95 (seviyeyi geçersiz kılar)")
    p.add_argument("-m", "--max-boyut", type=int,
                   help="Resimlerin en uzun kenarı, piksel (seviyeyi geçersiz kılar)")
    p.add_argument("--metadata-sil", action="store_true",
                   help="Yazar, başlık vb. bilgileri kaldır")
    args = p.parse_args()

    kalite, max_boyut = SEVIYELER[args.seviye]
    if args.kalite:
        kalite = max(1, min(95, args.kalite))
    if args.max_boyut:
        max_boyut = args.max_boyut

    if args.girdi.is_dir():
        dosyalar = sorted(f for f in args.girdi.glob("*.pdf")
                          if not f.stem.endswith("_kucuk"))
        if args.cikti:
            print("Klasör modunda -o kullanılamaz.", file=sys.stderr)
            sys.exit(1)
    elif args.girdi.is_file():
        dosyalar = [args.girdi]
    else:
        print(f"Bulunamadı: {args.girdi}", file=sys.stderr)
        sys.exit(1)

    for dosya in dosyalar:
        cikti = args.cikti or dosya.with_name(f"{dosya.stem}_kucuk.pdf")
        print(f"→ {dosya.name}  (kalite={kalite}, max={max_boyut}px)")
        try:
            once, sonra = pdf_kucult(dosya, cikti, kalite, max_boyut, args.metadata_sil)
        except Exception as e:
            print(f"  HATA: {e}", file=sys.stderr)
            continue

        if sonra >= once:
            # Küçülmediyse orijinali koru
            cikti.write_bytes(dosya.read_bytes())
            print(f"  Küçültülemedi, orijinal kopyalandı ({boyut_str(once)})")
        else:
            oran = (1 - sonra / once) * 100
            print(f"  {boyut_str(once)} → {boyut_str(sonra)}  (%{oran:.0f} küçüldü)")
            print(f"  Kaydedildi: {cikti}")


if __name__ == "__main__":
    main()
