#!/usr/bin/env python3
"""
Bir klasördeki akademik makale PDF'lerini, makale başlığını dosya adı yapacak
şekilde yeniden adlandırır.

Başlık şu sırayla aranır:
  1. İlk sayfalarda DOI bulunursa Crossref'ten resmi başlık (en güvenilir yöntem)
  2. PDF meta verisindeki "Title" alanı (anlamlı görünüyorsa)
  3. İlk sayfadaki en büyük yazı tipiyle yazılmış satırlar

Kurulum:
    pip install pdfplumber pypdf

Kullanım:
    python pdf_baslik_adlandir.py "C:/Makalelerim"            # sadece önizleme
    python pdf_baslik_adlandir.py "C:/Makalelerim" --uygula   # gerçekten adlandırır
    python pdf_baslik_adlandir.py "C:/Makalelerim" --uygula --cevrimdisi  # Crossref kullanma
"""

import argparse
import csv
import json
import re
import sys
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path

import pdfplumber
from pypdf import PdfReader

MAKS_UZUNLUK = 150  # dosya adı için en fazla karakter
DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s\"<>]+)", re.IGNORECASE)
GECERSIZ_META = ("untitled", "microsoft word", ".doc", ".pdf", ".tex",
                 "layout", "template", "manuscript", "article", "paper")


# ---------------------------------------------------------------- yardımcılar
def temizle_dosya_adi(baslik: str) -> str:
    """Başlığı Windows/macOS/Linux'ta geçerli bir dosya adına çevirir."""
    baslik = unicodedata.normalize("NFC", baslik)
    baslik = re.sub(r"[\r\n\t]+", " ", baslik)
    baslik = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", baslik)  # yasak karakterler
    baslik = re.sub(r"\s+", " ", baslik).strip(" .")
    if len(baslik) > MAKS_UZUNLUK:
        baslik = baslik[:MAKS_UZUNLUK].rsplit(" ", 1)[0]
    return baslik


def anlamli_mi(baslik: str | None) -> bool:
    if not baslik:
        return False
    b = baslik.strip().lower()
    if len(b) < 10 or len(b.split()) < 2:
        return False
    return not any(k in b for k in GECERSIZ_META)


# ------------------------------------------------------------ 1) DOI + Crossref
def doi_bul(pdf_yolu: Path) -> str | None:
    try:
        with pdfplumber.open(pdf_yolu) as pdf:
            for sayfa in pdf.pages[:2]:
                metin = sayfa.extract_text() or ""
                m = DOI_RE.search(metin)
                if m:
                    return m.group(1).rstrip(".,;)]")
    except Exception:
        pass
    return None


def crossref_baslik(doi: str) -> str | None:
    url = "https://api.crossref.org/works/" + urllib.parse.quote(doi)
    istek = urllib.request.Request(
        url, headers={"User-Agent": "pdf-baslik-adlandir/1.0 (mailto:ornek@ornek.com)"}
    )
    try:
        with urllib.request.urlopen(istek, timeout=10) as yanit:
            veri = json.load(yanit)
        basliklar = veri["message"].get("title") or []
        return basliklar[0] if basliklar else None
    except Exception:
        return None


# ------------------------------------------------------------ 2) meta veri
def meta_baslik(pdf_yolu: Path) -> str | None:
    try:
        meta = PdfReader(pdf_yolu).metadata
        return meta.title if meta else None
    except Exception:
        return None


# ------------------------------------------------------------ 3) yazı boyutu
def font_baslik(pdf_yolu: Path) -> str | None:
    """İlk sayfada en büyük punto ile yazılmış satırları başlık kabul eder."""
    try:
        with pdfplumber.open(pdf_yolu) as pdf:
            sayfa = pdf.pages[0]
            kelimeler = sayfa.extract_words(extra_attrs=["size"], keep_blank_chars=False)
    except Exception:
        return None
    if not kelimeler:
        return None  # muhtemelen taranmış (resim) PDF

    # Sayfanın alt yarısındaki ve çok kısa olan şeyleri (logo, dergi adı) ele
    boyutlar = sorted({round(k["size"], 1) for k in kelimeler}, reverse=True)
    for boyut in boyutlar[:3]:
        secilen = [k for k in kelimeler if abs(round(k["size"], 1) - boyut) < 0.3]
        metin = " ".join(k["text"] for k in sorted(secilen, key=lambda k: (round(k["top"]), k["x0"])))
        if len(metin) >= 15 and len(metin.split()) >= 3:
            return metin
    return None


# ------------------------------------------------------------ ana akış
def baslik_bul(pdf_yolu: Path, cevrimici: bool) -> tuple[str | None, str]:
    if cevrimici:
        doi = doi_bul(pdf_yolu)
        if doi:
            b = crossref_baslik(doi)
            if anlamli_mi(b):
                return b, "crossref"
    b = meta_baslik(pdf_yolu)
    if anlamli_mi(b):
        return b, "meta"
    b = font_baslik(pdf_yolu)
    if anlamli_mi(b):
        return b, "font"
    return None, "bulunamadi"


def benzersiz_yol(hedef: Path) -> Path:
    if not hedef.exists():
        return hedef
    i = 2
    while True:
        aday = hedef.with_name(f"{hedef.stem} ({i}){hedef.suffix}")
        if not aday.exists():
            return aday
        i += 1


def main():
    ap = argparse.ArgumentParser(description="PDF'leri makale başlığıyla yeniden adlandır")
    ap.add_argument("klasor", help="PDF'lerin bulunduğu klasör")
    ap.add_argument("--uygula", action="store_true", help="Gerçekten yeniden adlandır (yoksa sadece önizleme)")
    ap.add_argument("--cevrimdisi", action="store_true", help="Crossref'e bağlanma")
    ap.add_argument("--alt-klasorler", action="store_true", help="Alt klasörlerdeki PDF'leri de işle")
    args = ap.parse_args()

    klasor = Path(args.klasor)
    if not klasor.is_dir():
        sys.exit(f"Klasör bulunamadı: {klasor}")

    desen = "**/*.pdf" if args.alt_klasorler else "*.pdf"
    pdfler = sorted(p for p in klasor.glob(desen) if p.suffix.lower() == ".pdf")
    if not pdfler:
        pdfler = sorted(klasor.glob(desen.replace(".pdf", ".PDF")))
    print(f"{len(pdfler)} PDF bulundu.\n")

    kayit = []
    for pdf in pdfler:
        baslik, kaynak = baslik_bul(pdf, cevrimici=not args.cevrimdisi)
        if not baslik:
            print(f"[ATLANDI] {pdf.name}  (başlık bulunamadı)")
            kayit.append([pdf.name, "", kaynak])
            continue

        yeni_ad = temizle_dosya_adi(baslik) + ".pdf"
        if yeni_ad == pdf.name:
            continue
        hedef = benzersiz_yol(pdf.with_name(yeni_ad))
        print(f"[{kaynak:8}] {pdf.name}\n           -> {hedef.name}")
        if args.uygula:
            pdf.rename(hedef)
        kayit.append([pdf.name, hedef.name, kaynak])

    # Geri almak gerekirse diye eski/yeni adların listesi
    log = klasor / "adlandirma_kaydi.csv"
    with open(log, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["eski_ad", "yeni_ad", "kaynak"])
        w.writerows(kayit)

    if args.uygula:
        print(f"\nTamamlandı. Kayıt: {log}")
    else:
        print(f"\nBu bir ÖNİZLEMEYDİ, hiçbir dosya değişmedi. "
              f"Uygulamak için sonuna --uygula ekleyin.\nÖnizleme kaydı: {log}")


if __name__ == "__main__":
    main()
