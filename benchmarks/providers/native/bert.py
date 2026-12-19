"""Native BERT representation using Hugging Face and PyTorch public APIs.

The encoder owns model loading, tokenization, placement and CLS extraction.
The detector is supplied independently by the native composition factory.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import torch
from transformers import AutoModel, AutoTokenizer


class NativeBertEmbedding:
    """Pretrained CLS representation with truncation to max_length."""

    def __init__(
        self,
        *,
        model_name: str,
        batch_size: int = 32,
        max_length: int = 512,
        device: str = "cpu",
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = torch.device(device)
        self.tokenizer: Any = None
        self.model: Any = None

    @property
    def backend_model(self) -> Any:
        """Expose the fitted transformer to the benchmark workload."""
        return self.model

    def fit_transform(self, texts: list[str]) -> npt.NDArray[Any]:
        load_tokenizer = cast(Callable[[str], Any], AutoTokenizer.from_pretrained)
        self.tokenizer = load_tokenizer(self.model_name)
        self.model = AutoModel.from_pretrained(self.model_name)
        self.model.eval()
        self.model.to(self.device)
        return self.transform(texts)

    def transform(self, texts: list[str]) -> npt.NDArray[Any]:
        embeddings = []
        with torch.no_grad():
            for start in range(0, len(texts), self.batch_size):
                inputs = self.tokenizer(
                    texts[start : start + self.batch_size],
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(self.device)
                hidden = self.model(**inputs).last_hidden_state
                embeddings.append(hidden[:, 0, :].cpu().numpy())
        return np.concatenate(embeddings, axis=0)
