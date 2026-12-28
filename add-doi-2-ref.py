import re

def convert_doi_to_note_href(input_file, output_file):
    with open(input_file, 'r', encoding='utf-8') as f:
        content = f.read()

    # 1. Zaten note={doi: ...} veya note={doi:...} şeklinde olanları dönüştür
    # (Dosyanızdaki son kısımda yer alan Aralık 2026 eklemeleri için)
    pattern_note_doi = re.compile(
        r'(note\s*=\s*\{\s*doi:\s*)([^\s\}]+)(\s*\})',
        re.IGNORECASE
    )
    content = pattern_note_doi.sub(
        lambda m: f'note = {{doi: \\href{{https://doi.org/{m.group(2)}}}{{{m.group(2)}}}}}',
        content
    )

    # 2. Standart doi = {...} veya doi = "..." satırlarını dönüştür
    pattern_doi = re.compile(
        r'(\bdoi\s*=\s*[\{\"]\s*)([^\s\}\"]+)(\s*[\}\"])',
        re.IGNORECASE
    )
    content = pattern_doi.sub(
        lambda m: f'note = {{doi: \\href{{https://doi.org/{m.group(2)}}}{{{m.group(2)}}}}}',
        content
    )

    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(content)

    print(f"Dönüştürme tamamlandı! Çıktı: {output_file}")

if __name__ == "__main__":
    # Orijinal dosyanın bozulmaması için yeni bir isimle kaydeder
    convert_doi_to_note_href('simple.bib', 'simple_href.bib')