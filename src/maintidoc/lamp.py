"""Contrôle déterministe de la couleur d'un voyant allumé, indépendant du modèle de vision."""

from __future__ import annotations

import io
import re

import numpy as np
from PIL import Image
from scipy import ndimage

# Teintes en degrés. Entre deux plages, la couleur est jugée incertaine.
HUES = {"rouge": (345, 14), "orange": (20, 44), "jaune": (48, 68), "vert": (85, 170),
        "bleu": (190, 255)}  # fmt: skip
MIN_CHROMA = 0.30
MIN_SHARPNESS = 1.0
COLOUR_WORDS = {
    "rouge": r"rouges?",
    "orange": r"oranges?|orangée?s?",
    "jaune": r"jaunes?",
    "vert": r"verte?s?",
    "bleu": r"bleue?s?",
    "blanc": r"blanc(?:he)?s?",
}
LAMP_QUESTION = re.compile(r"voyant|témoin|lampe|\bleds?\b|lumi|allum|clignot", re.IGNORECASE)


def named_colours(text: str) -> set[str]:
    return {
        name for name, word in COLOUR_WORDS.items() if re.search(rf"\b(?:{word})\b", text.lower())
    }


def _hue_name(hue: float) -> str | None:
    for name, (low, high) in HUES.items():
        if low <= hue <= high or (low > high and (hue >= low or hue <= high)):
            return name
    return None


def sharpness(image: Image.Image) -> float:
    """Netteté : force des contours les plus marqués, rapportée au contraste de l'image."""
    grey = np.asarray(image.convert("L"), dtype=float)
    edges = np.hypot(ndimage.sobel(grey, 0), ndimage.sobel(grey, 1))
    contrast = np.percentile(grey, 99) - np.percentile(grey, 1)
    return float(np.percentile(edges, 99) / max(contrast, 1))


def lit_colour(content: bytes) -> str | None:
    """Couleur de la seule zone lumineuse et saturée, ou None si l'image ne permet pas de trancher."""
    with Image.open(io.BytesIO(content)) as source:
        image = source.convert("RGB")
    image.thumbnail((480, 480))
    if sharpness(image) < MIN_SHARPNESS:
        return None
    pixels = np.asarray(image, dtype=float) / 255
    chroma = pixels.max(axis=2) - pixels.min(axis=2)
    peak = float(np.percentile(chroma, 99.7))
    if peak < MIN_CHROMA:
        return None
    hue = np.asarray(image.convert("HSV"), dtype=float)[..., 0] * 360 / 255
    zones, count = ndimage.label(chroma > 0.5 * peak)
    candidates: dict[str, float] = {}
    for zone in range(1, count + 1):
        mask = zones == zone
        if mask.sum() < 0.001 * mask.size:
            continue
        # La zone peut toucher le halo : seule sa partie la plus vive donne la couleur.
        core = mask & (chroma >= 0.8 * chroma[mask].max())
        # Un disque rouge cerclé de jaune est un bouton d'arrêt d'urgence, pas un voyant.
        around = ndimage.binary_dilation(mask, iterations=3)
        yellow = ((hue >= 42) & (hue <= 68) & around & (chroma > 0.4 * peak)).sum()
        red = (((hue >= 345) | (hue <= 20)) & around).sum()
        if yellow > 0.12 * around.sum() and red > 0.2 * around.sum():
            continue
        angles = np.deg2rad(hue[core])
        mean = float(np.rad2deg(np.arctan2(np.sin(angles).mean(), np.cos(angles).mean())) % 360)
        name = _hue_name(mean) or "incertain"
        candidates[name] = candidates.get(name, 0.0) + float(chroma[mask].sum())
    if not candidates:
        return None
    name, score = max(candidates.items(), key=lambda item: item[1])
    others = sum(candidates.values()) - score
    return None if name == "incertain" or others > 0.4 * score else name


def check_colour(question: str, observation: str, content: bytes) -> tuple[str | None, str | None]:
    """Couleur contrôlée et, si elle n'est pas sûre, raison de demander une confirmation."""
    # Si le technicien a donné lui-même la couleur, elle prime sur la photo.
    if not LAMP_QUESTION.search(question) or named_colours(question):
        return None, None
    detected = lit_colour(content)
    if detected is None:
        return None, "La couleur du voyant allumé ne peut pas être établie sur cette photo."
    lit = " ".join(
        part
        for part in re.split(r"[.;\n]|,? (?:tandis que|alors que|mais) ", observation)
        if re.search(r"allum|lumineu|brill", part, re.IGNORECASE)
        and not re.search(r"éteint|pas allum|non allum|aucun", part, re.IGNORECASE)
    )
    if detected not in named_colours(lit):
        return detected, (
            "La couleur du voyant n'est pas sûre : la lecture de la photo et le contrôle de "
            f"couleur ({detected}) ne concordent pas."
        )
    return detected, None
