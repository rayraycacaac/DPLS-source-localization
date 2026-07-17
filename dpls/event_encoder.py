import hashlib
import re
from typing import Iterable, List, Optional, Sequence

import torch
from torch import nn

from .config import DPLSConfig


def sanitize_event_text(text: str) -> str:
    sanitized = text
    patterns = [
        r"https?://\S+",
        r"www\.\S+",
        r"@\w+",
        r"\buser[_\- ]?id[:# ]*\w+\b",
        r"\buid[:# ]*\w+\b",
        r"\broot[_\- ]?(post|user|account|node|id)?[:# ]*\w*\b",
        r"\bsource[_\- ]?node[:# ]*\d+\b",
        r"\bsource[_\- ]?index[:# ]*\d+\b",
        r"\brt\s+@\w+",
        r"\bfrom\s+@\w+",
        r"\bforward(ed)?\s+from\s+\w+\b",
    ]
    for pattern in patterns:
        sanitized = re.sub(pattern, " ", sanitized, flags=re.IGNORECASE)
    sanitized = re.sub(r"\s+", " ", sanitized).strip()
    return sanitized


class _FrozenHashTextBackend(nn.Module):
    def __init__(self, embedding_dim: int, vocab_size: int = 4096) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        self.embedding.weight.requires_grad_(False)
        self.vocab_size = vocab_size

    def forward(self, texts: Sequence[str]) -> torch.Tensor:
        rows: List[torch.Tensor] = []
        device = self.embedding.weight.device
        for text in texts:
            tokens = text.split()
            if not tokens:
                rows.append(torch.zeros(self.embedding.embedding_dim, device=device))
                continue
            token_ids = []
            for token in tokens:
                digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
                token_ids.append(int(digest[:8], 16) % self.vocab_size)
            token_tensor = torch.tensor(token_ids, dtype=torch.long, device=device)
            rows.append(self.embedding(token_tensor).mean(dim=0))
        return torch.stack(rows, dim=0)


class FrozenEventEncoder(nn.Module):
    def __init__(self, config: DPLSConfig) -> None:
        super().__init__()
        self.config = config
        backend = config.event_encoder_backend.lower()
        self.backend_name = backend
        self.backend = self._build_backend(backend, config)
        self.projection = nn.Linear(config.cached_event_embedding_dim, config.hidden_dim)

    def _build_backend(self, backend: str, config: DPLSConfig) -> nn.Module:
        if backend == "cached":
            return nn.Identity()
        if backend == "sentence_transformer":
            return _FrozenHashTextBackend(embedding_dim=config.cached_event_embedding_dim)
        if backend == "qwen":
            try:
                from transformers import AutoModel, AutoTokenizer
            except ImportError as exc:
                raise RuntimeError("transformers is required for qwen backend") from exc
            tokenizer = AutoTokenizer.from_pretrained(config.event_encoder_name, local_files_only=True)
            model = AutoModel.from_pretrained(config.event_encoder_name, local_files_only=True)
            model.eval()
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            wrapper = nn.Module()
            wrapper.tokenizer = tokenizer
            wrapper.model = model
            return wrapper
        raise ValueError("unsupported event encoder backend")

    def _sanitize_batch_text(self, event_text: object, batch_size: int) -> List[str]:
        if event_text is None:
            return [""] * batch_size
        if isinstance(event_text, str):
            return [sanitize_event_text(event_text)]
        if isinstance(event_text, dict):
            raw_text = event_text.get("text")
            if isinstance(raw_text, str):
                return [sanitize_event_text(raw_text)] * batch_size
            if isinstance(raw_text, Sequence):
                return [sanitize_event_text(str(item)) for item in raw_text]
        if isinstance(event_text, Sequence):
            return [sanitize_event_text(str(item)) for item in event_text]
        return [sanitize_event_text(str(event_text))] * batch_size

    def _encode_qwen(self, sanitized_texts: Sequence[str]) -> torch.Tensor:
        tokenizer = getattr(self.backend, "tokenizer")
        model = getattr(self.backend, "model")
        encoded = tokenizer(
            list(sanitized_texts),
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        encoded = {key: value.to(self.projection.weight.device) for key, value in encoded.items()}
        with torch.no_grad():
            outputs = model(**encoded)
        last_hidden = outputs.last_hidden_state
        attention_mask = encoded["attention_mask"].unsqueeze(-1)
        pooled = (last_hidden * attention_mask).sum(dim=1) / attention_mask.sum(dim=1).clamp_min(1)
        return pooled[:, : self.config.cached_event_embedding_dim]

    def forward(self, event_embedding: Optional[torch.Tensor], event_text: Optional[object] = None) -> torch.Tensor:
        # event_embedding: [batch_size, event_embedding_dim]
        if event_embedding is not None:
            base_embedding = event_embedding
        elif self.backend_name == "cached":
            raise ValueError("cached backend requires precomputed event_embedding")
        else:
            batch_size = 1 if event_text is None else len(self._sanitize_batch_text(event_text, 1))
            sanitized_texts = self._sanitize_batch_text(event_text, batch_size)
            if self.backend_name == "sentence_transformer":
                with torch.no_grad():
                    base_embedding = self.backend(sanitized_texts)
            else:
                base_embedding = self._encode_qwen(sanitized_texts)

        if base_embedding.dim() != 2:
            raise ValueError("event_embedding must have shape [batch_size, event_embedding_dim]")
        if base_embedding.shape[1] != self.projection.in_features:
            raise ValueError("event_embedding dimension does not match config.cached_event_embedding_dim")
        return self.projection(base_embedding.to(self.projection.weight.device))
