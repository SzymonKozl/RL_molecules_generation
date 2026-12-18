"""Stack-Augmented GRU generator for sequential SMILES token generation.

Inspired by MoleGuLAR (Goel et al.) and ReLeaSE (Popova et al.), this module
implements a differentiable pushdown stack coupled to a multi-layer GRU to
capture long-range syntactic dependencies such as ring closures and branching
parentheses in SMILES strings.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


class StackAugmentedGRU(nn.Module):
    """Autoregressive Stack-Augmented GRU for sequential SMILES generation.

    When ``has_stack=True``, the model maintains a continuous, differentiable
    pushdown stack of shape ``(batch_size, stack_depth, stack_width)`` where
    index ``0`` is the top of the stack. At each step, the top of the stack is
    concatenated with the input token embedding before entering the GRU, and
    the top-layer GRU hidden state predicts both vocabulary logits and soft
    stack control probabilities ``[PUSH, POP, NO-OP]`` plus a candidate push
    vector.

    Args:
        vocab_size: Number of tokens in the SMILES vocabulary.
        emb_dim: Dimension of the token embedding vectors.
        hidden_size: Hidden state size of the GRU (scalable up to 1500+ as in
            MoleGuLAR).
        has_stack: Whether to enable the differentiable pushdown stack. Set to
            ``False`` for standard GRU ablation/baseline runs.
        stack_width: Width of each stack memory slot. If ``None``, defaults to
            ``hidden_size``.
        stack_depth: Maximum depth of the differentiable stack.
        num_layers: Number of stacked GRU layers.
        dropout: Dropout probability applied between GRU layers (when
            ``num_layers > 1``) and before the vocabulary output projection.
        pad_idx: Vocabulary index of the padding token.
        bos_idx: Vocabulary index of the beginning-of-sequence token.
        eos_idx: Vocabulary index of the end-of-sequence token.
        stack_activation: Activation applied to the candidate push vector;
            must be ``"sigmoid"`` or ``"tanh"``.
    """

    def __init__(
        self,
        vocab_size: int,
        emb_dim: int = 128,
        hidden_size: int = 512,
        has_stack: bool = True,
        stack_width: int | None = None,
        stack_depth: int = 200,
        num_layers: int = 1,
        dropout: float = 0.0,
        pad_idx: int = 0,
        bos_idx: int = 1,
        eos_idx: int = 2,
        stack_activation: str = "sigmoid",
    ) -> None:
        super().__init__()

        if vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {vocab_size}.")
        if emb_dim <= 0:
            raise ValueError(f"emb_dim must be positive, got {emb_dim}.")
        if hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive, got {hidden_size}.")
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}.")
        if stack_depth <= 0:
            raise ValueError(f"stack_depth must be positive, got {stack_depth}.")

        resolved_stack_width = hidden_size if stack_width is None else stack_width
        if resolved_stack_width <= 0:
            raise ValueError(
                f"stack_width must be positive, got {resolved_stack_width}."
            )
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}.")

        for name, idx in (("pad_idx", pad_idx), ("bos_idx", bos_idx), ("eos_idx", eos_idx)):
            if not (0 <= idx < vocab_size):
                raise ValueError(
                    f"{name} must be in [0, {vocab_size}), got {idx}."
                )

        if stack_activation not in ("sigmoid", "tanh"):
            raise ValueError(
                "stack_activation must be 'sigmoid' or 'tanh', "
                f"got {stack_activation!r}."
            )

        self.vocab_size = vocab_size
        self.emb_dim = emb_dim
        self.hidden_size = hidden_size
        self.has_stack = has_stack
        self.stack_width = resolved_stack_width
        self.stack_depth = stack_depth
        self.num_layers = num_layers
        self.dropout_p = dropout
        self.pad_idx = pad_idx
        self.bos_idx = bos_idx
        self.eos_idx = eos_idx
        self.stack_activation = stack_activation

        self.config: dict[str, Any] = {
            "vocab_size": vocab_size,
            "emb_dim": emb_dim,
            "hidden_size": hidden_size,
            "has_stack": has_stack,
            "stack_width": resolved_stack_width,
            "stack_depth": stack_depth,
            "num_layers": num_layers,
            "dropout": dropout,
            "pad_idx": pad_idx,
            "bos_idx": bos_idx,
            "eos_idx": eos_idx,
            "stack_activation": stack_activation,
        }

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=emb_dim,
            padding_idx=pad_idx,
        )

        gru_input_size = emb_dim + resolved_stack_width if has_stack else emb_dim
        self.gru = nn.GRU(
            input_size=gru_input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.out_dropout = nn.Dropout(dropout)
        self.fc_out = nn.Linear(hidden_size, vocab_size)

        if has_stack:
            # A: maps top-layer hidden state to [PUSH, POP, NO-OP] logits.
            self.stack_ctrl: nn.Linear | None = nn.Linear(hidden_size, 3)
            # D: maps top-layer hidden state to candidate push vector pre-activation.
            self.stack_input: nn.Linear | None = nn.Linear(
                hidden_size, resolved_stack_width
            )
            self.stack_act: nn.Module | None = (
                nn.Sigmoid() if stack_activation == "sigmoid" else nn.Tanh()
            )
        else:
            self.stack_ctrl = None
            self.stack_input = None
            self.stack_act = None

    def init_state(
        self,
        batch_size: int,
        device: torch.device | str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return zero-initialized recurrent hidden state and stack memory.

        Args:
            batch_size: Number of sequences in the batch.
            device: Target device for the tensors. If ``None``, inferred from
                the model's parameters.

        Returns:
            Tuple ``(h_0, stack_0)`` where ``h_0`` has shape
            ``(num_layers, batch_size, hidden_size)`` and ``stack_0`` has shape
            ``(batch_size, stack_depth, stack_width)`` if ``has_stack=True``,
            or ``None`` if ``has_stack=False``.
        """
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")

        ref_param = next(self.parameters())
        target_device = ref_param.device if device is None else torch.device(device)
        dtype = ref_param.dtype

        h_0 = torch.zeros(
            self.num_layers,
            batch_size,
            self.hidden_size,
            device=target_device,
            dtype=dtype,
        )
        stack_0: torch.Tensor | None = None
        if self.has_stack:
            stack_0 = torch.zeros(
                batch_size,
                self.stack_depth,
                self.stack_width,
                device=target_device,
                dtype=dtype,
            )
        return h_0, stack_0

    @staticmethod
    def update_stack(
        stack: torch.Tensor,
        controls: torch.Tensor,
        push_value: torch.Tensor,
    ) -> torch.Tensor:
        """Perform a vectorized differentiable pushdown stack update.

        Computes the convex combination over ``[PUSH, POP, NO-OP]`` across all
        stack depths without any Python loop over ``stack_depth``:
        - ``i = 0``: ``a_push * v_t + a_pop * s_{t-1}[:, 1] + a_noop * s_{t-1}[:, 0]``
        - ``i >= 1``: ``a_push * s_{t-1}[:, i - 1] + a_pop * s_{t-1}[:, i + 1] + a_noop * s_{t-1}[:, i]``
        with zero vectors shifted in from below the bottom of the stack on POP.

        Args:
            stack: Previous stack state of shape ``(B, stack_depth, stack_width)``.
            controls: Soft (or one-hot) action probabilities ``[PUSH, POP, NO-OP]``
                of shape ``(B, 3)``.
            push_value: Candidate vector to push onto the top of the stack of
                shape ``(B, stack_width)``.

        Returns:
            Updated stack tensor of shape ``(B, stack_depth, stack_width)``.
        """
        if stack.ndim != 3:
            raise ValueError(
                f"stack must be a 3D tensor (B, D, W), got shape {tuple(stack.shape)}."
            )
        if controls.ndim != 2 or controls.shape[-1] != 3:
            raise ValueError(
                f"controls must have shape (B, 3), got {tuple(controls.shape)}."
            )
        if push_value.ndim != 2 or push_value.shape != (stack.shape[0], stack.shape[2]):
            raise ValueError(
                f"push_value must have shape ({stack.shape[0]}, {stack.shape[2]}), "
                f"got {tuple(push_value.shape)}."
            )

        a_push = controls[:, 0].view(-1, 1, 1)
        a_pop = controls[:, 1].view(-1, 1, 1)
        a_noop = controls[:, 2].view(-1, 1, 1)

        pushed_stack = torch.cat([push_value.unsqueeze(1), stack[:, :-1, :]], dim=1)
        popped_stack = torch.cat(
            [stack[:, 1:, :], torch.zeros_like(stack[:, :1, :])],
            dim=1,
        )
        return a_push * pushed_stack + a_pop * popped_stack + a_noop * stack

    def _step_from_embedding(
        self,
        emb: torch.Tensor,
        h: torch.Tensor,
        stack: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Run a single recurrent + stack update from precomputed embeddings."""
        if self.has_stack:
            if stack is None:
                raise ValueError(
                    "stack tensor must not be None when has_stack=True."
                )
            gru_in = torch.cat([emb, stack[:, 0, :]], dim=-1).unsqueeze(1)
        else:
            gru_in = emb.unsqueeze(1)

        _, h_next = self.gru(gru_in, h)
        h_top = h_next[-1]
        logits = self.fc_out(self.out_dropout(h_top))

        if self.has_stack:
            assert self.stack_ctrl is not None
            assert self.stack_input is not None
            assert self.stack_act is not None
            controls = F.softmax(self.stack_ctrl(h_top), dim=-1)
            push_value = self.stack_act(self.stack_input(h_top))
            stack_next: torch.Tensor | None = self.update_stack(
                stack, controls, push_value
            )
        else:
            stack_next = None

        return logits, h_next, stack_next

    def step(
        self,
        x_t: torch.Tensor,
        h: torch.Tensor,
        stack: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Execute a single autoregressive decoding step.

        Args:
            x_t: Current token indices of shape ``(B,)``.
            h: Previous GRU hidden state of shape ``(num_layers, B, hidden_size)``.
            stack: Previous stack tensor of shape ``(B, stack_depth, stack_width)``
                when ``has_stack=True``, or ``None``.

        Returns:
            Tuple ``(logits, h_next, stack_next)`` where ``logits`` has shape
            ``(B, vocab_size)``.
        """
        if x_t.ndim != 1:
            raise ValueError(
                f"x_t must be a 1D tensor of shape (B,), got {tuple(x_t.shape)}."
            )
        emb = self.embedding(x_t)
        return self._step_from_embedding(emb, h, stack)

    def forward(
        self,
        seq: torch.Tensor,
        h: torch.Tensor | None = None,
        stack: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Run teacher-forced forward pass over a batch of token sequences.

        Args:
            seq: Input token index sequence of shape ``(B, T)``.
            h: Optional initial GRU hidden state of shape
                ``(num_layers, B, hidden_size)``. Zero-initialized if ``None``.
            stack: Optional initial stack tensor of shape
                ``(B, stack_depth, stack_width)``. Zero-initialized if ``None``
                and ``has_stack=True``.

        Returns:
            Tuple ``(logits, h_last, stack_last)`` where ``logits`` has shape
            ``(B, T, vocab_size)``, ``h_last`` has shape
            ``(num_layers, B, hidden_size)``, and ``stack_last`` has shape
            ``(B, stack_depth, stack_width)`` (or ``None`` if ``has_stack=False``).
        """
        if seq.ndim != 2:
            raise ValueError(
                f"seq must be a 2D tensor of shape (B, T), got {tuple(seq.shape)}."
            )

        batch_size, seq_len = seq.shape
        if h is None or (self.has_stack and stack is None):
            h_init, stack_init = self.init_state(batch_size, device=seq.device)
            if h is None:
                h = h_init
            if self.has_stack and stack is None:
                stack = stack_init

        if not self.has_stack:
            stack = None

        if seq_len == 0:
            empty_logits = torch.empty(
                batch_size,
                0,
                self.vocab_size,
                device=seq.device,
                dtype=h.dtype,
            )
            return empty_logits, h, stack

        emb_seq = self.embedding(seq)

        if not self.has_stack:
            gru_out, h_last = self.gru(emb_seq, h)
            logits = self.fc_out(self.out_dropout(gru_out))
            return logits, h_last, None

        logits_steps: list[torch.Tensor] = []
        for t in range(seq_len):
            logits_t, h, stack = self._step_from_embedding(emb_seq[:, t, :], h, stack)
            logits_steps.append(logits_t)

        logits = torch.stack(logits_steps, dim=1)
        return logits, h, stack

    def sample(
        self,
        batch_size: int,
        max_len: int = 120,
        temperature: float = 1.0,
        device: torch.device | None = None,
        ref_net: StackAugmentedGRU | None = None
    ) -> dict[str, torch.Tensor]:
        """Autoregressively sample token sequences starting from ``bos_idx``.

        Keeps autograd graph tracking intact on ``log_probs`` and ``entropies``
        so the returned tensors can be used directly for REINFORCE policy-gradient
        updates. Positions after ``eos_idx`` are masked out (``mask=False``),
        filled with ``pad_idx``, and assigned zero ``log_probs`` and ``entropies``.

        Args:
            batch_size: Number of sequences to sample in parallel.
            max_len: Maximum number of generated tokens (excluding initial BOS).
            temperature: Softmax sampling temperature (> 0).
            device: Target device. If ``None``, inferred from model parameters.
            ref_net: if not None, returns also log probs on reference network

        Returns:
            Dictionary containing:
                - ``tokens``: ``torch.long`` tensor of shape ``(B, T_gen)``.
                - ``log_probs``: ``torch.float`` tensor of shape ``(B, T_gen)``.
                - ``entropies``: ``torch.float`` tensor of shape ``(B, T_gen)``.
                - ``lengths``: ``torch.long`` tensor of shape ``(B,)`` counting
                  active (unmasked) steps up to and including ``eos_idx``.
                - ``mask``: ``torch.bool`` tensor of shape ``(B, T_gen)``.
                - ``log_probs_ref``: probabilities on reference network, if it is not None
        """
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")
        if max_len <= 0:
            raise ValueError(f"max_len must be positive, got {max_len}.")
        if temperature <= 0.0:
            raise ValueError(f"temperature must be positive, got {temperature}.")

        target_device = (
            next(self.parameters()).device if device is None else torch.device(device)
        )
        h, stack = self.init_state(batch_size, device=target_device)
        if ref_net is not None:
            h_ref, stack_ref = ref_net.init_state(batch_size, device=target_device)
        x_t = torch.full(
            (batch_size,), self.bos_idx, dtype=torch.long, device=target_device
        )
        finished = torch.zeros(batch_size, dtype=torch.bool, device=target_device)
        pad_tokens = torch.full(
            (batch_size,), self.pad_idx, dtype=torch.long, device=target_device
        )

        tokens_list: list[torch.Tensor] = []
        log_probs_list: list[torch.Tensor] = []
        log_probs_ref_list: list[torch.Tensor] = []
        entropies_list: list[torch.Tensor] = []
        mask_list: list[torch.Tensor] = []

        for _ in range(max_len):
            active = ~finished
            logits, h, stack = self.step(x_t, h, stack)
            scaled_logits = logits / temperature if temperature != 1.0 else logits
            dist = Categorical(logits=scaled_logits)
            sampled = dist.sample()
            step_log_prob = dist.log_prob(sampled)
            step_entropy = dist.entropy()

            if ref_net is not None:
                with torch.no_grad():
                    logits_ref, h_ref, stack_ref = ref_net.step(x_t, h_ref, stack_ref)
                scaled_logits_ref = logits_ref / temperature if temperature != 1.0 else logits_ref
                dist_ref = Categorical(logits=scaled_logits_ref)
                step_log_prob_ref = dist_ref.log_prob(sampled)

            token_t = torch.where(active, sampled, pad_tokens)
            zero_val = torch.zeros_like(step_log_prob)
            log_prob_t = torch.where(active, step_log_prob, zero_val)
            entropy_t = torch.where(active, step_entropy, zero_val)
            if ref_net is not None:
                log_prob_ref_t = torch.where(active, step_log_prob_ref, zero_val)
                log_probs_ref_list.append(log_prob_ref_t)

            tokens_list.append(token_t)
            log_probs_list.append(log_prob_t)
            entropies_list.append(entropy_t)
            mask_list.append(active)

            finished = finished | (token_t == self.eos_idx)
            x_t = token_t
            if finished.all():
                break

        tokens = torch.stack(tokens_list, dim=1)
        log_probs = torch.stack(log_probs_list, dim=1)
        entropies = torch.stack(entropies_list, dim=1)
        mask = torch.stack(mask_list, dim=1)
        lengths = mask.sum(dim=1, dtype=torch.long)

        res = {
            "tokens": tokens,
            "log_probs": log_probs,
            "entropies": entropies,
            "lengths": lengths,
            "mask": mask,
        }
        if ref_net is not None:
            res["log_probs_ref"] = torch.stack(log_probs_ref_list, dim=1)
        return res

    def save_checkpoint(self, path: str | Path) -> None:
        """Save model configuration and weights to a checkpoint file.

        Args:
            path: Destination file path for the serialized checkpoint.
        """
        ckpt_path = Path(path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"config": dict(self.config), "state_dict": self.state_dict()},
            ckpt_path,
        )

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        map_location: str | torch.device = "cpu",
    ) -> StackAugmentedGRU:
        """Load a ``StackAugmentedGRU`` instance from a saved checkpoint.

        Args:
            path: Path to the saved checkpoint file.
            map_location: Device mapping passed to ``torch.load`` and ``to()``.

        Returns:
            Restored ``StackAugmentedGRU`` instance with loaded weights.
        """
        checkpoint = torch.load(
            Path(path), map_location=map_location, weights_only=True
        )
        model = cls(**checkpoint["config"])
        model.load_state_dict(checkpoint["state_dict"])
        model.to(map_location)
        return model
