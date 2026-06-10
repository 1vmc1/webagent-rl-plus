"""webagent_rl_plus/executor/policy.py
Нейросетевая политика π(a | h, subgoal) для low-level исполнителя.

Архитектура v2:
  - DOM-кандидаты → эмбеддинг (DOMEncoder: DeBERTa-v3-small или hash-trick)
  - Подцель → текстовый эмбеддинг (тот же энкодер)
  - 2-layer Transformer encoder over DOM elements (d=256, 4 heads)
  - Pointer attention head для выбора элемента
  - Отдельный MLP value network (не shared с actor)
  - GRU (256 dim) для step-level memory
"""

from __future__ import annotations

from typing import Optional

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class DOMEncoder(nn.Module):
    """
    Энкодер DOM-элементов.
    Режим 'deberta': загружает microsoft/deberta-v3-small (768 dim).
    Режим 'simple': обучаемый Embedding на символьном/токенном уровне.
    """

    def __init__(self, mode: str = "simple", model_name: str = "microsoft/deberta-v3-small",
                 unfreeze_layers: int = 0) -> None:
        super().__init__()
        self.mode = mode
        self.unfreeze_layers = unfreeze_layers
        self.out_dim: int

        if mode == "deberta":
            from transformers import AutoModel, AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(model_name)
            self._backbone = AutoModel.from_pretrained(model_name)
            self._backbone.eval()
            # Freeze everything first.
            for p in self._backbone.parameters():
                p.requires_grad = False
            # v23.3: optionally unfreeze the top-N transformer layers so the
            # encoder can adapt its DOM representations during RL. The lower
            # layers stay frozen (cheap, stable). Backward only flows through
            # the unfrozen layers — see _deberta_forward.
            if unfreeze_layers > 0:
                try:
                    enc_layers = self._backbone.encoder.layer  # DeBERTa-v3 layer list
                    n = len(enc_layers)
                    for layer in enc_layers[max(0, n - unfreeze_layers):]:
                        for p in layer.parameters():
                            p.requires_grad = True
                except AttributeError:
                    # Layer path differs for this backbone — leave fully frozen.
                    pass
            self.out_dim = 768
        else:
            self._vocab_size = 8192
            self._embed_dim = 128
            self._proj = nn.Linear(self._embed_dim, 256)
            self._embedding = nn.EmbeddingBag(self._vocab_size, self._embed_dim, mode="mean")
            self.out_dim = 256

    def forward(self, texts: list[str]) -> torch.Tensor:
        if self.mode == "deberta":
            return self._deberta_forward(texts)
        else:
            return self._simple_forward(texts)

    def _deberta_forward(self, texts: list[str]) -> torch.Tensor:
        device = next(self._backbone.parameters()).device
        enc = self._tokenizer(
            texts, return_tensors="pt", padding=True,
            truncation=True, max_length=64,
        ).to(device)
        # v23.3: if top layers are unfrozen, let gradients flow; otherwise keep
        # the cheap no_grad path (pure feature extractor).
        if self.unfreeze_layers > 0:
            out = self._backbone(**enc)
        else:
            with torch.no_grad():
                out = self._backbone(**enc)
        return out.last_hidden_state[:, 0, :]

    @staticmethod
    def _stable_hash(s: str) -> int:
        """Deterministic hash, stable across processes/runs.

        v23: the builtin hash() is salted by PYTHONHASHSEED, so the same word
        mapped to different embedding rows on every process start. A checkpoint
        trained in one process then indexed garbage rows after restart. zlib.crc32
        is fast and fully deterministic.
        """
        import zlib
        return zlib.crc32(s.encode("utf-8"))

    def _simple_forward(self, texts: list[str]) -> torch.Tensor:
        """Word-level hash embedding with bigrams for order sensitivity."""
        device = next(self._proj.parameters()).device
        indices_list = []
        offsets = [0]
        for text in texts:
            words = text.lower().split()[:16]
            # Unigram hashes (deterministic)
            hashes = [self._stable_hash(w) % self._vocab_size for w in words] if words else [0]
            # Bigram hashes for word order
            for i in range(len(words) - 1):
                hashes.append(self._stable_hash(words[i] + " " + words[i+1]) % self._vocab_size)
            indices_list.extend(hashes)
            offsets.append(offsets[-1] + len(hashes))
        indices = torch.tensor(indices_list, dtype=torch.long, device=device)
        offsets_t = torch.tensor(offsets[:-1], dtype=torch.long, device=device)
        emb = self._embedding(indices, offsets_t)
        return F.relu(self._proj(emb))


class ExecutorPolicy(nn.Module):
    """
    Actor-Critic политика исполнителя v2.

    Изменения vs v1:
      - 2-layer Transformer encoder вместо простого mean-pooling
      - Pointer attention для выбора элемента (вместо линейного скоринга)
      - Отдельный MLP value network (не shared head)
      - GRU 256 dim для step memory (легче, меньше overfit)
    """

    def __init__(
        self,
        dom_embed_dim: int = 256,
        hidden_dim: int = 256,
        n_action_types: int = 4,
        encoder_mode: str = "simple",
        encoder_model: str = "microsoft/deberta-v3-small",
        n_transformer_layers: int = 2,
        n_heads: int = 4,
        encoder_unfreeze_layers: int = 0,
    ) -> None:
        super().__init__()

        self.dom_encoder = DOMEncoder(mode=encoder_mode, model_name=encoder_model,
                                      unfreeze_layers=encoder_unfreeze_layers)
        actual_embed = self.dom_encoder.out_dim

        # Project DOM embeddings to hidden_dim if needed
        self.input_proj = nn.Linear(actual_embed, hidden_dim) if actual_embed != hidden_dim else nn.Identity()

        # 2-layer Transformer encoder over DOM elements
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_transformer_layers)

        # GRU for step-level memory
        self.gru = nn.GRU(
            input_size=hidden_dim * 2,  # [subgoal_emb | context_emb]
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )

        # Actor heads
        self.actor_type = nn.Linear(hidden_dim, n_action_types)

        # Pointer head for element selection: query from GRU hidden state
        self.pointer_query = nn.Linear(hidden_dim, hidden_dim)
        self.pointer_key = nn.Linear(hidden_dim, hidden_dim)
        self.pointer_temp = nn.Parameter(torch.ones(1) * 0.5)  # learnable temperature

        # Separate value network (MLP, not shared with actor)
        self.value_net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        self.hidden_dim = hidden_dim
        self.n_action_types = n_action_types

    def forward(
        self,
        dom_texts: list[str],
        subgoal_text: str,
        hidden: Optional[torch.Tensor] = None,
    ) -> dict:
        device = next(self.parameters()).device

        # 1. Encode DOM + subgoal
        all_texts = dom_texts + [subgoal_text]
        raw_embs = self.dom_encoder(all_texts)  # [N+1, raw_dim]
        embs = self.input_proj(raw_embs)         # [N+1, hidden_dim]

        dom_embs = embs[:-1]                     # [N, hidden_dim]
        subgoal_emb = embs[-1:]                  # [1, hidden_dim]

        # 2. Transformer over DOM elements (with subgoal prepended as context)
        if dom_embs.shape[0] > 0:
            # Prepend subgoal as first token
            seq = torch.cat([subgoal_emb, dom_embs], dim=0).unsqueeze(0)  # [1, N+1, hidden_dim]
            transformed = self.transformer(seq).squeeze(0)                 # [N+1, hidden_dim]
            context = transformed[0:1]  # subgoal context after attention  # [1, hidden_dim]
            dom_transformed = transformed[1:]                               # [N, hidden_dim]
        else:
            context = subgoal_emb
            dom_transformed = torch.zeros(1, self.hidden_dim, device=device)

        # 3. GRU step memory
        mean_dom = dom_transformed.mean(dim=0, keepdim=True)              # [1, hidden_dim]
        gru_input = torch.cat([context, mean_dom], dim=-1).unsqueeze(0)   # [1, 1, 2*hidden_dim]

        if hidden is None:
            hidden = torch.zeros(1, 1, self.hidden_dim, device=device)

        gru_out, new_hidden = self.gru(gru_input, hidden)
        h = gru_out.squeeze(0)  # [1, hidden_dim]

        # 4. Action type head
        action_type_logits = self.actor_type(h).squeeze(0)  # [n_action_types]

        # 5. Pointer attention for element selection
        query = self.pointer_query(h)                       # [1, hidden_dim]
        keys = self.pointer_key(dom_transformed)            # [N, hidden_dim]
        if dom_transformed.shape[0] > 0:
            scale = math.sqrt(self.hidden_dim) * self.pointer_temp.clamp(min=0.1, max=2.0)
            element_logits = (keys @ query.T).squeeze(-1) / scale  # [N]
        else:
            element_logits = torch.zeros(1, device=device)

        # 6. Separate value network
        value = self.value_net(h).squeeze()

        return {
            "action_type_logits": action_type_logits,
            "element_logits": element_logits,
            "value": value,
            "new_hidden": new_hidden,
        }

    def act(
        self,
        dom_texts: list[str],
        subgoal_text: str,
        hidden: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> dict:
        out = self.forward(dom_texts, subgoal_text, hidden)

        type_logits = out["action_type_logits"]
        elem_logits = out["element_logits"]

        device = type_logits.device
        if deterministic:
            action_type = type_logits.argmax().item()
            element_idx = elem_logits.argmax().item()
            log_prob = torch.tensor(0.0, device=device)
        else:
            type_dist = torch.distributions.Categorical(logits=type_logits)
            elem_dist = torch.distributions.Categorical(logits=elem_logits)

            action_type_t = type_dist.sample()
            element_idx_t = elem_dist.sample()

            log_prob = type_dist.log_prob(action_type_t) + elem_dist.log_prob(element_idx_t)
            action_type = action_type_t.item()
            element_idx = element_idx_t.item()

        return {
            "action_type": int(action_type),
            "element_idx": int(element_idx),
            "log_prob": log_prob,
            "value": out["value"],
            "new_hidden": out["new_hidden"],
        }

    def evaluate_actions(
        self,
        dom_texts: list[str],
        subgoal_text: str,
        action_type: torch.Tensor,
        element_idx: torch.Tensor,
        hidden: Optional[torch.Tensor] = None,
    ) -> dict:
        out = self.forward(dom_texts, subgoal_text, hidden)

        type_dist = torch.distributions.Categorical(logits=out["action_type_logits"])
        elem_dist = torch.distributions.Categorical(logits=out["element_logits"])

        log_prob = type_dist.log_prob(action_type) + elem_dist.log_prob(element_idx)
        entropy = type_dist.entropy() + elem_dist.entropy()

        return {
            "log_prob": log_prob,
            "entropy": entropy,
            "value": out["value"],
        }

    def init_hidden(self, device: torch.device) -> torch.Tensor:
        return torch.zeros(1, 1, self.hidden_dim, device=device)
