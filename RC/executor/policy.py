"""webagent_rl_plus/executor/policy.py
Нейросетевая политика π(a | h, subgoal) для low-level исполнителя.

Архитектура:
  - DOM-кандидаты → эмбеддинг (DOMEncoder, DeBERTa-v3-small или fallback TF-IDF)
  - Подцель → текстовый эмбеддинг (тот же энкодер)
  - GRU (512 dim) хранит историю шагов
  - Attention-голова: выбор элемента × тип действия
  - Critic: V(h) для PPO
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class DOMEncoder(nn.Module):
    """
    Энкодер DOM-элементов.
    Режим 'deberta': загружает microsoft/deberta-v3-small (768 dim).
    Режим 'simple': обучаемый Embedding на символьном/токенном уровне (быстрый fallback).
    """

    def __init__(self, mode: str = "simple", model_name: str = "microsoft/deberta-v3-small") -> None:
        super().__init__()
        self.mode = mode
        self.out_dim: int

        if mode == "deberta":
            from transformers import AutoModel, AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(model_name)
            self._backbone = AutoModel.from_pretrained(model_name)
            self._backbone.eval()
            # Замораживаем — используем как feature extractor
            for p in self._backbone.parameters():
                p.requires_grad = False
            self.out_dim = 768
        else:
            # Simple: hash-trick embedding → линейный слой
            self._vocab_size = 8192
            self._embed_dim = 128
            self._proj = nn.Linear(self._embed_dim, 256)
            self._embedding = nn.EmbeddingBag(self._vocab_size, self._embed_dim, mode="mean")
            self.out_dim = 256

    def forward(self, texts: list[str]) -> torch.Tensor:
        """
        Args:
            texts: список текстовых представлений DOM-элементов или подцели.

        Returns:
            Tensor [len(texts), out_dim]
        """
        if self.mode == "deberta":
            return self._deberta_forward(texts)
        else:
            return self._simple_forward(texts)

    def _deberta_forward(self, texts: list[str]) -> torch.Tensor:
        device = next(self._backbone.parameters()).device
        enc = self._tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=64,
        ).to(device)
        with torch.no_grad():
            out = self._backbone(**enc)
        # CLS-токен
        return out.last_hidden_state[:, 0, :]

    def _simple_forward(self, texts: list[str]) -> torch.Tensor:
        """Hash-trick: каждый символ хешируется в индекс словаря."""
        device = next(self._proj.parameters()).device
        indices_list = []
        offsets = [0]
        for text in texts:
            hashes = [hash(c) % self._vocab_size for c in text[:64]] or [0]
            indices_list.extend(hashes)
            offsets.append(offsets[-1] + len(hashes))

        indices = torch.tensor(indices_list, dtype=torch.long, device=device)
        offsets_t = torch.tensor(offsets[:-1], dtype=torch.long, device=device)
        emb = self._embedding(indices, offsets_t)   # [N, embed_dim]
        return F.relu(self._proj(emb))              # [N, 256]


class ExecutorPolicy(nn.Module):
    """
    Actor-Critic политика исполнителя.

    Вход:
      - dom_texts: список текстов DOM-кандидатов (до dom_candidates_k)
      - subgoal_text: текстовая подцель от планера
      - hidden: скрытое состояние GRU [1, 1, hidden_dim]

    Выход:
      - action_type_logits: [n_action_types]
      - element_logits: [n_candidates]
      - value: скаляр V(h)
      - new_hidden: обновлённое скрытое состояние GRU
    """

    def __init__(
        self,
        dom_embed_dim: int = 256,
        hidden_dim: int = 512,
        n_action_types: int = 4,
        encoder_mode: str = "simple",
        encoder_model: str = "microsoft/deberta-v3-small",
    ) -> None:
        super().__init__()

        self.dom_encoder = DOMEncoder(mode=encoder_mode, model_name=encoder_model)
        actual_embed = self.dom_encoder.out_dim

        # GRU принимает: [subgoal_emb | mean_dom_emb]
        self.gru = nn.GRU(
            input_size=actual_embed * 2,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )

        # Attention над DOM-кандидатами
        self.attn_query = nn.Linear(hidden_dim, actual_embed)

        # Головы
        self.actor_type = nn.Linear(hidden_dim, n_action_types)
        self.actor_element = nn.Linear(actual_embed, 1)   # score per element
        self.critic = nn.Linear(hidden_dim, 1)

        self.hidden_dim = hidden_dim
        self.n_action_types = n_action_types

    def forward(
        self,
        dom_texts: list[str],
        subgoal_text: str,
        hidden: Optional[torch.Tensor] = None,
    ) -> dict:
        device = next(self.parameters()).device

        # 1. Кодируем DOM-кандидатов и подцель
        all_texts = dom_texts + [subgoal_text]
        embs = self.dom_encoder(all_texts)      # [N+1, E]

        dom_embs = embs[:-1]                    # [N, E]
        subgoal_emb = embs[-1:]                 # [1, E]

        # 2. Среднее по DOM + подцель → вход GRU
        if dom_embs.shape[0] > 0:
            mean_dom = dom_embs.mean(dim=0, keepdim=True)  # [1, E]
        else:
            mean_dom = torch.zeros(1, subgoal_emb.shape[-1], device=device)

        gru_input = torch.cat([subgoal_emb, mean_dom], dim=-1).unsqueeze(0)  # [1, 1, 2E]

        if hidden is None:
            hidden = torch.zeros(1, 1, self.hidden_dim, device=device)

        gru_out, new_hidden = self.gru(gru_input, hidden)
        h = gru_out.squeeze(0)  # [1, hidden_dim]

        # 3. Action-type голова
        action_type_logits = self.actor_type(h).squeeze(0)  # [n_action_types]

        # 4. Element-attention
        query = self.attn_query(h)                          # [1, E]
        if dom_embs.shape[0] > 0:
            # dot-product attention
            scores = (dom_embs * query).sum(dim=-1)        # [N]
            element_logits = scores
        else:
            element_logits = torch.zeros(1, device=device)

        # 5. Critic
        value = self.critic(h).squeeze()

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
        """
        Семплирует действие из политики.

        Returns dict с ключами: action_type, element_idx, log_prob, value, new_hidden.
        """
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
        """
        Вычисляет log_prob и энтропию для уже совершённых действий (нужно для PPO).
        """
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

