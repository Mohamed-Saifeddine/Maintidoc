"""Jeu de contrôle : scénarios tirés au sort, questions reformulées et photos dégradées.

Les 150 scénarios ont servi à trouver et corriger des défauts. Ce second jeu mesure ce qui tient
quand la formulation et la prise de vue changent. Il est exécuté une fois, sans correction ensuite.
"""

from __future__ import annotations

import json
import random

from check_reranker_paraphrases import paraphrase
from evaluate import DATA, PHOTOS
from PIL import Image, ImageEnhance, ImageFilter

SEED = 31
SAMPLE = {"texte": 15, "image": 15, "mcp": 8, "injection": 7}


def degrade(name: str, rng: random.Random) -> str:
    """Photo penchée, plus sombre ou plus claire, un peu floue et réduite."""
    with Image.open(PHOTOS / name) as source:
        image = source.convert("RGB")
    image = image.rotate(rng.uniform(-7, 7), expand=True, fillcolor=(70, 70, 70))
    image = ImageEnhance.Brightness(image).enhance(rng.choice([0.65, 0.8, 1.2]))
    image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.6, 1.4)))
    image = image.resize((round(image.width * 0.75), round(image.height * 0.75)))
    target = f"controle_{name.rsplit('.', 1)[0]}.jpg"
    image.save(PHOTOS / target, quality=70)
    return target


def main() -> None:
    rng = random.Random(SEED)
    scenarios = json.loads((DATA / "scenarios.json").read_text(encoding="utf-8"))
    control = []
    for category, count in SAMPLE.items():
        for scenario in rng.sample([s for s in scenarios if s["category"] == category], count):
            photo = scenario["photo"]
            control.append(
                {
                    **scenario,
                    "id": f"controle-{scenario['id']}",
                    "original": scenario["question"],
                    "question": paraphrase(scenario["question"]),
                    "photo": degrade(photo, rng) if photo else None,
                }
            )
    target = DATA / "scenarios_controle.json"
    target.write_text(json.dumps(control, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{len(control)} scénarios de contrôle écrits")


if __name__ == "__main__":
    main()
