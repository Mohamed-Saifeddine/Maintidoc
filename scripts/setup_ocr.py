"""Télécharge le modèle français de Tesseract (Apache 2.0) dans data/tessdata."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

URL = "https://github.com/tesseract-ocr/tessdata_fast/raw/4.1.0/fra.traineddata"
SHA256 = "ced037562e8c80c13122dece28dd477d399af80911a28791a66a63ac1e3445ca"
TARGET = Path(__file__).resolve().parents[1] / "data" / "tessdata" / "fra.traineddata"


def main() -> None:
    if TARGET.exists() and hashlib.sha256(TARGET.read_bytes()).hexdigest() == SHA256:
        print("Modèle OCR français déjà présent.")
        return
    with urllib.request.urlopen(URL, timeout=60) as response:
        content = response.read()
    if hashlib.sha256(content).hexdigest() != SHA256:
        raise RuntimeError("Empreinte inattendue du modèle OCR : fichier refusé.")
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_bytes(content)
    print(f"Modèle OCR installé dans {TARGET}")


if __name__ == "__main__":
    main()
