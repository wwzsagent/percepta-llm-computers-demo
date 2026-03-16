"""Lightweight PyTorch adapter prototype for VM-trace to retrieval integration.

This module demonstrates integration points between:
1) tokenized VM execution traces, and
2) a retrieval backend (toy HullKV / linear lookup path).

Assumptions (待验证):
- 待验证: real Percepta trace-token embeddings are learned and tied to model internals.
- 待验证: query generation from VM outputs is likely richer than this direct integer mapping.
- 待验证: production retrieval adapter supports broader key/query families and batching paths.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

from hull_kv import HullKVCache, lookup_values


def _token_bucket(tok: str) -> str:
    if tok.startswith("commit("):
        return "commit"
    if tok.startswith("out("):
        return "out"
    if tok.startswith("call("):
        return "call"
    if tok.startswith("ret"):
        return "ret"
    if tok.startswith("j"):
        return "jump"
    if tok.startswith("local["):
        return "local"
    if tok == "halt":
        return "halt"
    if len(tok) == 8:
        return "hex"
    return "other"


@dataclass
class AdapterOutput:
    trace_embedding_shape: tuple[int, int]
    query_indices: List[int]
    retrieved_values: List[int]


class TraceRetrievalAdapter:
    def __init__(self, d_model: int = 16) -> None:
        self.d_model = d_model
        self.vocab: Dict[str, int] = {
            "commit": 0,
            "out": 1,
            "call": 2,
            "ret": 3,
            "jump": 4,
            "local": 5,
            "halt": 6,
            "hex": 7,
            "other": 8,
        }

    def embed_trace(self, trace_tokens: Sequence[str]):
        """Return [T, d_model] torch tensor if torch is available.

        Falls back to nested python lists if torch is unavailable, keeping this demo runnable.
        """
        ids = [self.vocab[_token_bucket(t)] for t in trace_tokens]
        try:
            import torch

            table = torch.arange(len(self.vocab) * self.d_model, dtype=torch.float32).reshape(
                len(self.vocab), self.d_model
            )
            emb = table[torch.tensor(ids, dtype=torch.long)]
            # Mild normalization for stable numeric range.
            emb = emb / (len(self.vocab) * self.d_model)
            return emb
        except ModuleNotFoundError:
            table = [
                [float(i * self.d_model + j) / float(len(self.vocab) * self.d_model) for j in range(self.d_model)]
                for i in range(len(self.vocab))
            ]
            return [table[i] for i in ids]

    def outputs_to_queries(self, vm_outputs: Sequence[int], n_keys: int) -> List[int]:
        if n_keys <= 0:
            raise ValueError("n_keys must be > 0")
        return [int(v) % n_keys for v in vm_outputs]

    def retrieve(self, values: Sequence[int], query_indices: Sequence[int]) -> List[int]:
        return lookup_values(HullKVCache(), values, query_indices)

    def forward(self, trace_tokens: Sequence[str], vm_outputs: Sequence[int], values: Sequence[int]) -> AdapterOutput:
        emb = self.embed_trace(trace_tokens)
        q_idx = self.outputs_to_queries(vm_outputs, len(values))
        retrieved = self.retrieve(values, q_idx)

        if hasattr(emb, "shape"):
            shape = (int(emb.shape[0]), int(emb.shape[1]))
        else:
            shape = (len(emb), len(emb[0]) if emb else self.d_model)

        return AdapterOutput(
            trace_embedding_shape=shape,
            query_indices=q_idx,
            retrieved_values=retrieved,
        )
