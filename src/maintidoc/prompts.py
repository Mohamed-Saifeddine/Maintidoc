from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

# Version active de chaque prompt : revenir en arrière consiste à changer ce numéro.
ACTIVE = {
    "router": "v1",
    "answer": "v2",
    "visual_analysis": "v2",
    "evidence_check": "v1",
    "ticket_draft": "v1",
}


@dataclass(frozen=True)
class Prompt:
    name: str
    version: str
    system: str
    user: str = "{question}"
    correction: str = ""


def load_prompts(directory: Path) -> dict[str, Prompt]:
    prompts = {}
    for name, version in ACTIVE.items():
        content = yaml.safe_load((directory / f"{name}_{version}.yaml").read_text("utf-8"))
        prompt = Prompt(**content)
        if (prompt.name, prompt.version) != (name, version):
            raise ValueError(f"Le prompt {name}_{version}.yaml annonce une autre version.")
        prompts[name] = prompt
    return prompts
