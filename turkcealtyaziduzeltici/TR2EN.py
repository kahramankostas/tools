import os

klasor = "./"

karakterler = str.maketrans({
    "ç": "c",
    "Ç": "C",
    "ğ": "g",
    "Ğ": "G",
    "ı": "i",
    "İ": "I",
    "ö": "o",
    "Ö": "O",
    "ş": "s",
    "Ş": "S",
    "ü": "u",
    "Ü": "U"
})

for dosya in os.listdir(klasor):
    if dosya.lower().endswith(".srt"):
        dosya_yolu = os.path.join(klasor, dosya)

        try:
            with open(dosya_yolu, "r", encoding="utf-8") as f:
                icerik = f.read()

            yeni_icerik = icerik.translate(karakterler)

            with open(dosya_yolu, "w", encoding="utf-8") as f:
                f.write(yeni_icerik)

            print(f"Düzeltildi: {dosya}")

        except Exception as e:
            print(f"HATA: {dosya} -> {e}")

print("İşlem tamamlandı.")