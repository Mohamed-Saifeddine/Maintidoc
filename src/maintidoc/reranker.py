from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from threading import Lock

MODEL_ID = "jinaai/jina-reranker-v2-base-multilingual"
MODEL_REVISION = "9cfeff2df7d40d1b78e75e5e9cebec92a99813c9"


class JinaReranker:
    def __init__(self, checkpoint: Path | None = None, device: str = "cpu") -> None:
        import torch
        from transformers import AutoTokenizer, XLMRobertaForSequenceClassification

        self.torch = torch
        self.device = device
        source = str(checkpoint.resolve()) if checkpoint else MODEL_ID
        kwargs = {"local_files_only": True} if checkpoint else {"revision": MODEL_REVISION}
        self.tokenizer = AutoTokenizer.from_pretrained(source, **kwargs)
        self.model = XLMRobertaForSequenceClassification.from_pretrained(
            source, dtype=torch.float32, **kwargs
        ).to(device)
        self.model.eval()
        self.lock = Lock()

    def logits(self, questions: list[str], passages: list[str]):
        inputs = self.tokenizer(
            questions, passages, padding=True, truncation="longest_first",
            max_length=512, return_tensors="pt",
        ).to(self.device)
        return self.model(**inputs).logits.flatten()

    def scores(self, question: str, passages: list[str]) -> list[float]:
        scores = []
        with self.lock, self.torch.inference_mode():
            for start in range(0, len(passages), 4):
                batch = passages[start : start + 4]
                scores.extend(self.logits([question] * len(batch), batch).cpu().tolist())
        return scores


@lru_cache(maxsize=2)
def get_reranker(checkpoint: Path | None) -> JinaReranker:
    return JinaReranker(checkpoint)
