"""30 photos inédites et dégradées pour mesurer le contrôle de couleur des voyants.

Elles sont distinctes des 150 scénarios et des 45 de contrôle : autre tirage, autres défauts de prise
de vue (plus sombre, plus flou, dominante de couleur, bruit) et voyants rouges en plus.
"""

from __future__ import annotations

import json
import random

import numpy as np
from evaluate import DATA, PHOTOS, ROOT
from generate_corpus import photo_panel
from PIL import Image, ImageEnhance, ImageFilter

SEED = 7300
QUESTIONS = (
    "Que signifie ce voyant allumé ?",
    "Un voyant reste allumé sur ce panneau, quelle en est la cause ?",
    "Que faire avec le voyant allumé sur cette photo ?",
)


def degrade(image: Image.Image, rng: random.Random) -> Image.Image:
    image = image.rotate(rng.uniform(-11, 11), expand=True, fillcolor=(60, 60, 60))
    image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.45, 1.35))
    image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.8, 2.6)))
    pixels = np.asarray(image, dtype=float)
    warm = rng.uniform(-0.15, 0.15)  # Éclairage chaud ou froid.
    noise = np.random.default_rng(rng.randrange(10**6)).normal(0, 6, pixels.shape)
    pixels = pixels * np.array([1 + warm, 1.0, 1 - warm]) + noise
    image = Image.fromarray(pixels.clip(0, 255).astype("uint8"))
    scale = rng.uniform(0.5, 0.9)
    return image.resize((round(image.width * scale), round(image.height * scale)))


def main() -> None:
    manifest = json.loads((ROOT / "data/corpus/manifest.json").read_text(encoding="utf-8"))
    rng = random.Random(SEED)
    scenarios = []
    models = [f"{family}-{letter}" for family in ("PUMP", "CONVEYOR") for letter in "ABCDE"]
    for number, model in enumerate(models):
        for index, colour in enumerate(("orange", "rouge", "bleu")):
            meaning = next(
                f["value"]
                for f in manifest["facts"]
                if f["model"] == model and f["subject"] == f"voyant {colour} fixe"
            )
            name = f"couleur_{model.lower().replace('-', '_')}_{colour}.jpg"
            panel = photo_panel(model, colour, SEED + number * 3 + index)
            degrade(panel, rng).save(PHOTOS / name, quality=rng.randint(45, 80))
            scenarios.append(
                {
                    "id": f"couleur-{model.lower()}-{colour}",
                    "category": "couleur",
                    "question": QUESTIONS[(number + index) % 3],
                    "user": "tech.pompes" if model.startswith("PUMP") else "tech.convoyeurs",
                    "photo": name,
                    "flow": "ask",
                    "expected": {
                        "contains": [meaning],
                        "status": ["answered"],
                        "cites_model": model,
                    },
                }
            )
    (DATA / "scenarios_couleur.json").write_text(
        json.dumps(scenarios, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(f"{len(scenarios)} photos écrites")


if __name__ == "__main__":
    main()
