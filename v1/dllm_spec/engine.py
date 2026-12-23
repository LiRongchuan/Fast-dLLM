"""Block-wise speculative decoding on top of Fast-dLLM v1's KV cache.

Design notes
------------
Fast-dLLM decodes a dLLM semi-autoregressively: the generated suffix is split
into blocks, and each block is denoised left to right while the KV cache of the
already committed prefix is reused.  Our speculative decoders keep exactly that
structure and replace the per-round "commit the next batch of tokens" rule with
a draft/verify rule:

``native``
    Fast-dLLM's own decoder.  ``confidence`` ranking commits every masked
    position whose max probability passes ``threshold``.  ``entropy`` ranking
    reproduces Dream's MaskGIT schedule (``number_transfer_tokens`` per step).

``self_spec``
    Self Speculative Decoding (SSD, Algorithm 1 of "Self Speculative Decoding
    for Diffusion Large Language Models").  Each block starts from a
    full-canvas warmup that drafts the top-1 token and softmax confidence of
    every remaining position; ``max_spec_tokens`` positions of the current
    block are selected in confidence order, and a linear chain of N+1 nodes is
    verified in one batched dual-cache forward.  The chain's root decision is
    exactly the ``native`` top-1 (``threshold=None``) decision -- including
    Dream's "commit block-local position 0 first" rule -- so ``self_spec``
    commits the same tokens as top-1 decoding.  The stopping row's logits
    become the next round's draft; the cache is warmed once per block, exactly
    like Native's dual cache.

``traj_spec``
    Trajectory-level speculation (Pan et al., arXiv:2608.27514): decisions above
    ``traj_tau`` form a root block that commits outright; the remaining
    low-confidence positions get a W x D trajectory tree, verified in the same
    batched forward.  Each edge (position, token) is accepted iff its parent
    state's prediction at that position equals the token.

``chunk_spec``
    Confidence-partitioned CP-spec (SGLang ``algorithm/chunk_spec.py``):
    decisions above ``tau`` are verified level by level in chunks of
    ``high_chunk_size``; low decisions are cut into changepoint clusters, each
    verified as a one-decision chain, and a cross-validation vote decides which
    chain nodes commit.  Drafts from the verification batch seed the next round,
    so rounds after the first usually skip the draft forward.

The batched verification forward expands the cached prefix K/V to R rows.  Each
row therefore attends to the same prefix and to its own block, never to a
sibling's block: this is the framework-native equivalent of the blockwise
attention mask used by SGLang's cloned-request implementation.
"""

from __future__ import annotations

import inspect
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

Decision = Tuple[int, int, float]  # (block-local position, token id, confidence)


# --------------------------------------------------------------------------- #
# small tensor helpers
# --------------------------------------------------------------------------- #
def _top_k_filter(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    k = min(int(top_k), logits.size(-1))
    threshold = torch.topk(logits, k, dim=-1)[0][..., -1, None]
    return logits.masked_fill(logits < threshold, torch.finfo(logits.dtype).min)


def _top_p_filter(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
    to_remove = cumulative_probs > top_p
    to_remove[..., 1:] = to_remove[..., :-1].clone()
    to_remove[..., 0] = False
    mask = torch.zeros_like(logits, dtype=torch.bool)
    mask.scatter_(-1, sorted_indices, to_remove)
    return logits.masked_fill(mask, torch.finfo(logits.dtype).min)


def _truncate_past(past_key_values, length: int):
    """Keep the first ``length`` positions of a decoded KV cache."""
    if past_key_values is None:
        return None
    out = []
    for layer in past_key_values:
        kept = []
        for t in layer:
            if t.dim() == 4:  # [B, heads, seq, dim]
                kept.append(t[:, :, :length].contiguous())
            else:  # Dream stores [B, seq, heads*dim]
                kept.append(t[:, :length].contiguous())
        out.append(tuple(kept))
    return out


def _expand_past(past_key_values, rows: int):
    """Broadcast a batch-1 KV cache to ``rows`` identical rows (views)."""
    if past_key_values is None or rows == 1:
        return past_key_values
    return [
        tuple(t.expand(rows, *([-1] * (t.dim() - 1))) for t in layer)
        for layer in past_key_values
    ]


def _clone_past(past_key_values, rows: int):
    """Materialize ``rows`` independent copies of a batch-1 KV cache.

    Dual-cache verification updates each row's current-block K/V in place, so
    the rows cannot share storage (an ``expand`` view would alias, and
    in-place writes to expanded tensors are rejected by autograd anyway).
    """
    if past_key_values is None:
        return None
    return [
        tuple(
            t.repeat(rows, *([1] * (t.dim() - 1))).contiguous()
            for t in layer
        )
        for layer in past_key_values
    ]


@dataclass
class SpecConfig:
    """Knobs shared by native / self-spec / traj-spec decoding."""

    alg: str = "native"  # vanilla | native | self_spec | traj_spec | chunk_spec
    gen_length: int = 512
    block_length: int = 256
    # LLaDA sampling steps.  The official eval profile sets this to
    # ``gen_length // block_length`` (see ``v1/llada/eval_*.sh``).  Threshold
    # decoding is step-agnostic -- like ``generate``/``generate_with_prefix_cache``
    # in ``eval_llada.py`` it keeps going until the block is unmasked -- so the
    # value is recorded with the config rather than used as a round cap.
    steps: Optional[int] = None
    mask_id: int = 126336
    # Used for the "tokens per second" counting convention and, when
    # ``suppress_eos`` is set, removed from the sampling distribution.
    eos_id: Optional[int] = None
    # Exclude EOS from sampling so the model fills the whole generation canvas.
    # Needed to reproduce the reference Dream TPS/Steps when running the
    # Instruct checkpoint (which otherwise EOS-fills the tail of the canvas).
    suppress_eos: bool = False
    #   ``full``        - suppress EOS from the first block (highest accuracy
    #                     on GSM8K; the answer trajectory excludes EOS).
    #   ``after_block`` - decode normally until the model commits its own EOS,
    #                     then suppress EOS in the following blocks only.  The
    #                     answer/code block is untouched, so HumanEval accuracy
    #                     matches the unmodified sampler.
    eos_policy: str = "full"
    # Ranking / sampling.
    ranking: str = "confidence"  # confidence | entropy
    temperature: float = 0.0
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    # Native confidence decoder / trajectory root split.
    threshold: Optional[float] = 0.9
    # Native entropy decoder: MaskGIT schedule steps per block.
    schedule_steps: Optional[int] = None
    eps: float = 1e-3
    # SSD self-spec: number of draft decisions selected per round (the paper's
    # draft length N), and the cache refresh interval (0 -> ``block_length``).
    # SSD always warms the dual cache once per block, i.e. at the paper's
    # ``refresh_interval == block_length``; a mid-block refresh would change
    # the greedy decisions and break the top-1 alignment.
    max_spec_tokens: int = 4
    refresh_interval: int = 0
    # Trajectory tree.
    traj_tau: Optional[float] = None
    tree_width: int = 2
    tree_depth: int = 2
    cand_k: int = 3
    max_rows: int = 16
    verify_topk: int = 1
    # Trajectory verification: ``False`` accepts an edge when it is the
    # model's argmax at that position; ``True`` additionally requires it to be
    # the global top-1 among the positions still masked in the parent state
    # (the self-spec chain check).  The stricter check reduces trajectory
    # drift at the cost of fewer accepted tokens per round.
    traj_global_verify: bool = False
    # Chunk-spec (CP-spec, SGLang ``algorithm/chunk_spec.py``).  The names
    # follow that file: ``tau`` splits confident decisions from the rest,
    # ``high_chunk_size`` decisions share a verification level, ``cp_penalty``
    # is the changepoint penalty that cuts low decisions into chains,
    # ``min_conf_ratio`` is the floor a chain's best position must clear, and
    # ``promote_tau`` gates replacing a single-row draft with a pooled vote.
    tau: float = 0.95
    high_chunk_size: int = 1
    cp_penalty: float = 1.0
    min_conf_ratio: float = 0.9
    promote_tau: float = 1.0
    # Absolute confidence floor for *committing* a low (conf <= tau) decision.
    # Decisions below it are not verified or committed this round; they stay
    # masked and are re-drafted once the surrounding positions are committed
    # (their confidence rises with the improved context).  0 disables the
    # floor and restores the plain SGLang chunk-spec behaviour.
    low_commit_threshold: float = 0.0
    # Cap on verification rows (0 disables it).  Every low decision costs one
    # full-block row, so beyond the cap only the most confident low positions
    # are verified and the rest stay masked for later rounds.
    max_batch_size: int = 16
    # Diagnostic / accuracy knob: cap the decisions committed per round
    # (0 = uncapped, the SGLang behaviour).  Accepted high decisions are
    # independent (each verified on its own row) and kept by confidence;
    # low-chain tokens are kept only as prefixes and only when every accepted
    # high decision is kept.  Deferred decisions stay masked and are re-drafted
    # from the exact committed state next round.
    max_commits_per_round: int = 0
    # Cache policy.
    #   ``block``  - Fast-dLLM's block-prefix cache: warm the whole canvas once
    #                per block (includes future masks) and truncate to the
    #                current block.
    #   ``dual``   - Fast-dLLM's dual cache (the paper's "DC"): warm the whole
    #                canvas once per block, keep the future mask K/V in the
    #                cache, and replace only the current block's K/V every
    #                round. This is what the official LLaDA/Dream dual-cache
    #                generators do.
    #   ``prefix`` - cache the prompt and every committed block, forward only
    #                the current block (no future masks). Cheaper but changes
    #                the model distribution, especially for Dream.
    #   ``prompt`` - cache only the prompt and re-run the generated canvas
    #                every round (block_length must equal gen_length).
    cache_mode: str = "block"
    # Misc.
    max_rounds: int = 0  # 0 -> derived from the block size
    progress: bool = False

    def normalized(self) -> "SpecConfig":
        cfg = SpecConfig(**self.__dict__)
        if cfg.traj_tau is None:
            cfg.traj_tau = cfg.threshold if cfg.threshold is not None else 0.9
        if cfg.alg == "vanilla":
            # The official baselines run ``steps = gen_length`` full-canvas
            # forwards, one committed token per step (``eval_llada.py`` uses
            # steps=length; Dream's baseline uses diffusion_steps=length).
            if cfg.steps is None:
                cfg.steps = cfg.gen_length
            if cfg.max_rounds <= 0:
                cfg.max_rounds = cfg.gen_length
            return cfg
        if cfg.alg == "self_spec":
            # SCSD always runs on the dual cache: the initial/refresh
            # full-canvas forward keeps the future-mask K/V, and every
            # verification batch replaces only its window K/V in a per-row
            # copy of that cache.  ``block`` is accepted as the legacy
            # spelling of the same policy so old configs keep working.
            if cfg.cache_mode not in ("dual", "block"):
                raise ValueError(
                    "self_spec requires the dual cache; "
                    f"set cache_mode='dual' (got {cfg.cache_mode!r})"
                )
            cfg.cache_mode = "dual"
            # SSD runs one block at a time and warms the dual cache with a
            # full-canvas forward at every block start (the paper's
            # ``refresh_interval == block_length``).  ``refresh_interval`` is
            # accepted for config compatibility but is not used to schedule
            # mid-block refreshes: those would change the greedy decisions.
            if cfg.refresh_interval <= 0:
                cfg.refresh_interval = cfg.block_length
            if cfg.max_rounds <= 0:
                # Per-block round guard; every round commits >= 1 token.
                cfg.max_rounds = 2 * cfg.block_length + 8
            return cfg
        if cfg.steps is None and cfg.ranking == "confidence":
            # LLaDA profile: steps = length / block_length.
            cfg.steps = cfg.gen_length // cfg.block_length
        if cfg.max_rounds <= 0:
            cfg.max_rounds = 2 * cfg.block_length + 8
        return cfg


@dataclass
class GenerationResult:
    sequences: torch.LongTensor
    forwards: int
    emitted_tokens: int
    rounds: int
    accepted: List[int] = field(default_factory=list)
    per_block_rounds: List[int] = field(default_factory=list)
    elapsed_s: float = 0.0
    # Cost of producing the answer only: the first forward count / elapsed
    # time at which every position before the model's first EOS is committed.
    # The EOS-filled tail (``eos_policy`` without suppression) costs forwards
    # but contributes no valid tokens, so these give the answer-phase TPF/TPS.
    # For EOS-suppressed runs they equal the totals.
    answer_forwards: int = 0
    answer_seconds: float = 0.0
    answer_tokens: int = 0
    # Every committed generation position, EOS included. This is the
    # EOS-inclusive throughput convention: a padded EOS position still costs
    # a denoising decision, so it counts as a generated token.
    committed_tokens: int = 0

    @property
    def tokens_per_forward(self) -> float:
        return self.emitted_tokens / self.forwards if self.forwards else 0.0

    @property
    def tokens_per_forward_incl_eos(self) -> float:
        return (
            self.committed_tokens / self.forwards if self.forwards else 0.0
        )

    @property
    def tokens_per_second_incl_eos(self) -> float:
        return (
            self.committed_tokens / self.elapsed_s if self.elapsed_s else 0.0
        )

    @property
    def answer_tokens_per_forward(self) -> float:
        return (
            self.answer_tokens / self.answer_forwards
            if self.answer_forwards
            else self.tokens_per_forward
        )

    @property
    def answer_tokens_per_second(self) -> float:
        return (
            self.answer_tokens / self.answer_seconds
            if self.answer_seconds
            else 0.0
        )

    @property
    def mean_accepted(self) -> float:
        return sum(self.accepted) / len(self.accepted) if self.accepted else 0.0


class SpecDecoder:
    """Model-agnostic block-wise decoder with native/self-spec/traj-spec modes.

    ``model`` must accept ``(input_ids=..., past_key_values=..., use_cache=...)``
    and return an object with ``.logits`` (``[B, L, V]``) and
    ``.past_key_values``.  This is true for both ``LLaDAModelLM`` and
    ``DreamModel`` in ``v1/``.

    ``logit_shift`` is the model's prediction shift (Dream: 1, LLaDA: 0): the
    logits for block-local position ``p`` are ``raw[max(p - shift, 0)]``.
    """

    def __init__(self, model, config: SpecConfig, logit_shift: int = 0):
        self.model = model
        self.cfg = config.normalized()
        self.logit_shift = int(logit_shift)
        self.device = next(model.parameters()).device
        self.forwards = 0
        self._timesteps: Optional[torch.Tensor] = None
        # Set once the model commits its own EOS.  ``suppress_eos`` then
        # applies to the *following* blocks only, so the block that contains
        # the answer is decoded exactly as in normal (EOS-allowed) decoding
        # and only the EOS-padding blocks are turned into generated text.
        self._eos_seen = False
        self._suppress_now = False
        # Answer-end accounting (see ``GenerationResult``): the prompt length,
        # the first EOS position committed so far, and whether every position
        # before it is committed.
        self._prompt_len = 0
        self._gen_started = 0.0
        # Absolute index of the block whose (block-local) state is being
        # committed; 0 for decoders that commit into the full canvas.
        self._commit_offset = 0
        self._answer_pos: Optional[int] = None
        self._answer_done = False
        self.answer_forwards = 0
        self.answer_seconds = 0.0
        self.answer_tokens = 0
        # Dream's forward takes an explicit ``dual_cache`` flag; LLaDA's
        # infers it from ``replace_position`` alone.
        self._supports_dual_kwarg = (
            "dual_cache" in inspect.signature(model.forward).parameters
        )
        # Chunk-spec commit-source counters (diagnostics only; reset per
        # ``generate``).  ``contaminated`` counts low-chain tokens committed in
        # a round where some high level failed verification, i.e. whose
        # verification root still contained rejected high drafts.  ``multi``
        # counts tokens committed from >=2 independent chains in one round
        # (mutually unverified contexts).
        self.cs_stats: Dict[str, int] = {}

    # ------------------------------------------------------------------ forward
    def _model_forward(
        self,
        input_ids: torch.Tensor,
        past_key_values=None,
        use_cache: bool = False,
        replace_position: Optional[torch.Tensor] = None,
    ):
        kwargs = {
            "input_ids": input_ids,
            "past_key_values": past_key_values,
            "use_cache": use_cache,
        }
        if replace_position is not None:
            kwargs["replace_position"] = replace_position
            if self._supports_dual_kwarg:
                kwargs["dual_cache"] = True
        out = self.model(**kwargs)
        self.forwards += 1
        return out.logits, out.past_key_values

    def _forward_rows(
        self,
        states: Sequence[Sequence[int]],
        past_key_values=None,
        shift_carry: Optional[torch.Tensor] = None,
    ):
        """Forward candidate block states; returns ``[R, block, V]`` logits.

        The logits are already positioned for decoding: with ``logit_shift``
        they are shifted by one row and position 0 borrows ``shift_carry``
        (the last logit of the cached prefix).
        """
        if not states:
            return None
        rows = torch.tensor(
            list(states), dtype=torch.long, device=self.device
        )
        past = _expand_past(past_key_values, rows.shape[0])
        logits, _ = self._model_forward(rows, past, use_cache=False)
        return self._shift_rows(logits, shift_carry)

    def _forward_state(
        self,
        state: Sequence[int],
        past_key_values=None,
        shift_carry: Optional[torch.Tensor] = None,
    ):
        rows = torch.tensor([list(state)], dtype=torch.long, device=self.device)
        logits = self._model_forward(rows, past_key_values, use_cache=False)[0][0]
        return self._shift(logits, shift_carry)

    def _extend_prefix(self, state: Sequence[int], past_key_values):
        """Commit a finished block into the prefix cache (one forward)."""
        rows = torch.tensor([list(state)], dtype=torch.long, device=self.device)
        final_logits, new_past = self._model_forward(
            rows, past_key_values, use_cache=True
        )
        return new_past, final_logits

    def _forward_dual_rows(
        self,
        states: Sequence[Sequence[int]],
        past_key_values,
        replace_position: torch.Tensor,
        shift_carry: Optional[torch.Tensor] = None,
    ):
        """Verify candidate block states against a shared dual-cache warmup.

        Each row gets its own copy of the warmup cache because the cached
        current-block K/V is overwritten in place; the future-mask K/V stays
        frozen exactly as in the official dual-cache generator.
        """
        if not states:
            return None
        rows = len(states)
        input_ids = torch.tensor(
            list(states), dtype=torch.long, device=self.device
        )
        # A single row can update the warmup cache in place; multiple rows
        # need independent storage because the current-block K/V is written
        # in place at the same positions for every row.
        past = past_key_values if rows == 1 else _clone_past(past_key_values, rows)
        replace = replace_position.expand(rows, -1)
        logits, _ = self._model_forward(
            input_ids, past, use_cache=True, replace_position=replace
        )
        return self._shift_rows(logits, shift_carry)

    def _forward_dual_block(
        self,
        state: Sequence[int],
        past_key_values,
        replace_position: torch.Tensor,
        shift_carry: Optional[torch.Tensor] = None,
    ):
        """One native dual-cache block forward (mutates ``past_key_values``)."""
        logits = self._forward_dual_rows(
            [state], past_key_values, replace_position, shift_carry
        )
        return logits[0]

    # ------------------------------------------------------------------ readout
    def _shift(
        self, logits: torch.Tensor, carry: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Position a block's logits for decoding (``[block, V]``)."""
        if self.logit_shift == 0:
            return logits
        head = logits[:1] if carry is None else carry.unsqueeze(0)
        return torch.cat([head, logits[:-1]], dim=0)

    def _shift_rows(
        self, logits: torch.Tensor, carry: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Position a batch of block logits (``[R, block, V]``)."""
        if self.logit_shift == 0:
            return logits
        head = (
            logits[:, :1]
            if carry is None
            else carry.reshape(1, 1, -1).expand(logits.shape[0], 1, -1)
        )
        return torch.cat([head, logits[:, :-1]], dim=1)

    def _probs(self, logits_row: torch.Tensor, positions: Sequence[int]):
        """Return ``([len(pos), V] probs, [len(pos)] local indices)``."""
        idx = torch.tensor(list(positions), dtype=torch.long, device=logits_row.device)
        lg = logits_row.index_select(0, idx).float()
        # Keep the mask token in the distribution: Fast-dLLM's own decoders do
        # not exclude it, and a mask draw is a no-op commit rather than a
        # different token.
        if self.cfg.temperature and self.cfg.temperature > 0:
            lg = lg / self.cfg.temperature
        if self.cfg.top_k:
            lg = _top_k_filter(lg, self.cfg.top_k)
        if self.cfg.top_p is not None and self.cfg.top_p < 1.0:
            lg = _top_p_filter(lg, self.cfg.top_p)
        probs = torch.softmax(lg, dim=-1)
        suppress_eos = self.cfg.suppress_eos and self.cfg.eos_id is not None and (
            self.cfg.eos_policy == "full"
            or (self.cfg.eos_policy == "after_block" and self._suppress_now)
        )
        if suppress_eos:
            # Keep generating across the full canvas instead of filling the
            # tail with EOS.  The reference tables' Dream rows imply ~512
            # valid tokens per problem, which is what the Base checkpoint does
            # naturally and what Instruct needs this flag for.
            eos = int(self.cfg.eos_id)
            if eos < probs.shape[-1]:
                probs = probs.clone()
                probs[:, eos] = 0.0
                probs = probs / probs.sum(-1, keepdim=True).clamp_min(1e-12)
        return probs, idx

    def _ranked_decisions(
        self, logits_row: torch.Tensor, positions: Sequence[int]
    ) -> List[Decision]:
        """All masked positions ranked by the configured confidence metric."""
        if not positions:
            return []
        probs, idx = self._probs(logits_row, positions)
        if self.cfg.ranking == "entropy":
            # ``sum(p log p)`` is <= 0; values closer to zero are more confident.
            eps = 1e-10
            conf = torch.sum(probs * torch.log(probs + eps), dim=-1)
        else:
            conf = probs.max(dim=-1).values
        tokens = self._draw(probs)
        order = torch.argsort(conf, descending=True)
        pos_list = idx.tolist()
        tok_list = tokens.tolist()
        conf_list = conf.tolist()
        return [
            (int(pos_list[i]), int(tok_list[i]), float(conf_list[i]))
            for i in order.tolist()
        ]

    def _top1(
        self, logits_row: torch.Tensor, positions: Sequence[int]
    ) -> Optional[Decision]:
        ranked = self._ranked_decisions(logits_row, positions)
        return ranked[0] if ranked else None

    def _candidates(
        self, logits_row: torch.Tensor, position: int, k: int
    ) -> List[int]:
        """Top-k non-mask tokens at a position under the sampling filters."""
        if k <= 0:
            return []
        probs, _ = self._probs(logits_row, [position])
        p = probs[0]
        valid = p > 0
        if self.cfg.mask_id < valid.numel():
            valid[self.cfg.mask_id] = False
        count = int(valid.sum().item())
        if count == 0:
            return []
        kk = min(k, count)
        _, indices = torch.topk(p.masked_fill(~valid, -1.0), kk)
        return indices.tolist()

    def _draw(self, probs: torch.Tensor) -> torch.Tensor:
        """Pick one token per row: greedy at T=0, sampled otherwise.

        Dream's official entropy sampler uses ``temperature=0.1 / top_p=0.9``;
        sampling is what keeps it from collapsing into short greedy answers.
        """
        if self.cfg.temperature and self.cfg.temperature > 0:
            return torch.multinomial(probs, 1).squeeze(-1)
        return probs.argmax(dim=-1)

    def _verify_at(
        self, logits_row: torch.Tensor, position: int, token: int
    ) -> bool:
        probs, _ = self._probs(logits_row, [position])
        if self.cfg.verify_topk <= 1:
            return int(self._draw(probs)[0].item()) == token
        k = min(self.cfg.verify_topk, probs.shape[-1])
        return token in torch.topk(probs[0], k).indices.tolist()

    # ------------------------------------------------------------------- commit
    def _commit(self, state: torch.Tensor, decisions: Sequence[Decision]) -> None:
        if not decisions:
            return
        pos = torch.tensor(
            [d[0] for d in decisions], dtype=torch.long, device=state.device
        )
        tok = torch.tensor(
            [d[1] for d in decisions], dtype=state.dtype, device=state.device
        )
        state[pos] = tok
        # Answer-end accounting: the answer is complete when the model has
        # committed its first EOS and every generated position before that EOS
        # is filled. Positions after it are EOS padding and are excluded from
        # the answer-phase TPF/TPS.
        if self.cfg.eos_id is not None and not self._answer_done:
            eos = int(self.cfg.eos_id)
            offset = self._commit_offset
            for p, t, _c in decisions:
                if int(t) == eos:
                    absolute = offset + int(p)
                    if self._answer_pos is None or absolute < self._answer_pos:
                        self._answer_pos = absolute
            if self._answer_pos is not None:
                if offset:
                    # ``state`` is the current block only; previous blocks are
                    # already fully committed, so check locally.
                    lo, hi = 0, self._answer_pos - offset
                else:
                    # Full-canvas commit (SCSD): check the generated prefix.
                    lo, hi = self._prompt_len, self._answer_pos
                if hi < lo or not bool((state[lo:hi] == self.cfg.mask_id).any()):
                    self._answer_done = True
                    self.answer_forwards = self.forwards
                    self.answer_seconds = time.perf_counter() - self._gen_started
                    self.answer_tokens = max(0, self._answer_pos - self._prompt_len)
        if (
            self.cfg.suppress_eos
            and not self._eos_seen
            and self.cfg.eos_id is not None
            and bool((tok == int(self.cfg.eos_id)).any())
        ):
            # The model has produced its own end-of-answer token.  From here
            # on EOS is suppressed so the rest of the canvas is filled with
            # text instead of EOS padding: the answer trajectory is untouched,
            # but the run costs the reference-like number of forwards.
            self._eos_seen = True

    @staticmethod
    def _masked(state: torch.Tensor, mask_id: int) -> List[int]:
        return (state == mask_id).nonzero().flatten().tolist()

    def _entropy_chunk(self, round_idx: int, num_masks: int) -> int:
        """Dream's MaskGIT transfer count for round ``round_idx``."""
        steps = self.cfg.schedule_steps
        if steps is None or steps <= 0:
            return max(1, num_masks)
        if self._timesteps is None or self._timesteps.numel() != steps + 1:
            self._timesteps = torch.linspace(
                1.0, self.cfg.eps, steps + 1, device=self.device
            )
        # Dream commits exactly one token from the block-start forward.
        if round_idx <= 0:
            return 1
        # The last scheduled step commits every remaining mask.
        if round_idx >= steps - 1:
            return num_masks
        t = float(self._timesteps[round_idx].item())
        s = float(self._timesteps[round_idx + 1].item())
        # Dream uses a plain int truncation: a round whose scheduled transfer
        # count rounds to zero simply makes no progress.
        return int(num_masks * (1.0 - s / t))

    # ------------------------------------------------------------------- native
    def _native_round(
        self,
        state: torch.Tensor,
        logits_row: torch.Tensor,
        masked: Sequence[int],
        round_idx: int,
    ) -> List[Decision]:
        ranked = self._ranked_decisions(logits_row, masked)
        if not ranked:
            return []
        if self.cfg.ranking == "entropy":
            # One-token round on the block-start forward, then the MaskGIT
            # transfer schedule.  Committing the *highest entropy confidence*
            # decision (as Dream's full-canvas sampler and SGLang's Entropy
            # algorithm do) avoids the block-cache implementation's synthetic
            # "first canvas position" commit, which can be EOS.
            n = min(len(ranked), self._entropy_chunk(round_idx, len(masked)))
            return ranked[:n]
        # confidence threshold decoder (Fast-dLLM parallel decoding)
        if self.cfg.threshold is None:
            return ranked[:1]
        chosen = [d for d in ranked if d[2] >= self.cfg.threshold]
        if not chosen:
            chosen = [ranked[0]]
        return chosen

    # ---------------------------------------------------------------- traj-spec
    def _traj_spec_round(
        self,
        state: torch.Tensor,
        logits_row: torch.Tensor,
        masked: Sequence[int],
        forward_rows,
    ) -> Tuple[List[Decision], Optional[torch.Tensor]]:
        """Confidence-stratified root + W x D trajectory tree."""
        ranked = self._ranked_decisions(logits_row, masked)
        if not ranked:
            return [], None

        # Routing metric: raw max probability.  This is what ``tau`` means in
        # the SGLang implementation; the entropy confidence is negative and
        # temperature-dependent, so it cannot be split by a fixed threshold.
        raw_conf = self._routing_probs(logits_row, masked)
        raw_by_pos = {p: c for p, c in zip(masked, raw_conf)}
        high = [d for d in ranked if raw_by_pos.get(d[0], 0.0) > self.cfg.traj_tau]
        low_positions = [
            d[0] for d in ranked if raw_by_pos.get(d[0], 0.0) <= self.cfg.traj_tau
        ]

        root = list(state.tolist())
        for p, t, _c in high:
            root[p] = t
        if not low_positions:
            self._commit(state, high)
            return high, None

        # Candidate pool over the uncertain positions, drafted from the
        # current step's logits (the paper's "candidates from the previous
        # denoising step").  Using the pre-commit logits here is what lets the
        # root and the whole tree share ONE batched forward below; the root's
        # post-commit logits come back from that same batch and are exact for
        # verification.
        probs_all, _ = self._probs(logits_row, low_positions)
        k = min(self.cfg.cand_k, probs_all.shape[-1])
        if k > 0:
            vals, toks = torch.topk(probs_all, k, dim=-1)
            pool: List[Decision] = [
                (pos, int(toks[i, j].item()), float(vals[i, j].item()))
                for i, pos in enumerate(low_positions)
                for j in range(k)
                if float(vals[i, j].item()) > 0
            ]
            pool.sort(key=lambda d: d[2], reverse=True)
        else:
            pool = []

        nodes: List[List[int]] = [root]
        edges: List[Optional[Decision]] = [None]
        parents: List[int] = [-1]
        children: List[List[int]] = [[]]

        def add_child(parent_idx: int, edge: Decision) -> int:
            node = list(nodes[parent_idx])
            node[edge[0]] = edge[1]
            nodes.append(node)
            edges.append(edge)
            parents.append(parent_idx)
            children.append([])
            children[parent_idx].append(len(nodes) - 1)
            return len(nodes) - 1

        frontier: List[int] = []
        for edge in pool[: self.cfg.tree_width]:
            frontier.append(add_child(0, edge))

        for _depth in range(2, self.cfg.tree_depth + 1):
            next_frontier: List[int] = []
            for node_idx in frontier:
                tokens = nodes[node_idx]
                edge = next(
                    (d for d in pool if tokens[d[0]] == self.cfg.mask_id), None
                )
                if edge is None:
                    continue
                next_frontier.append(add_child(node_idx, edge))
            next_frontier.sort(key=lambda i: edges[i][2], reverse=True)
            frontier = next_frontier[: self.cfg.tree_width]
            if not frontier:
                break

        # Row cap.  A child index is always larger than its parent's, so
        # keeping nodes 0..max_rows-1 keeps every ancestor and yields a valid
        # forest (children of a dropped node are dropped with it).
        keep = min(len(nodes), self.cfg.max_rows)
        nodes = nodes[:keep]
        edges = edges[:keep]
        children = [[c for c in ch if c < keep] for ch in children[:keep]]

        # One batched forward per round: the root (with its high-confidence
        # commits) and every tree node go together.  Only when there are no
        # high-confidence commits is the root identical to the current state,
        # whose logits are already in hand, so only the children are forwarded.
        if high:
            logits_rows = forward_rows(nodes)
        elif len(nodes) > 1:
            child_logits = forward_rows(nodes[1:])
            logits_rows = torch.cat(
                [logits_row.unsqueeze(0), child_logits], dim=0
            )
        else:
            logits_rows = logits_row.unsqueeze(0)

        decisions: List[Decision] = list(high)
        node_idx = 0
        while children[node_idx]:
            matched = False
            top = None
            if self.cfg.traj_global_verify:
                node = nodes[node_idx]
                still = [
                    p for p in range(len(node)) if node[p] == self.cfg.mask_id
                ]
                preds = self._ranked_decisions(logits_rows[node_idx], still)
                top = preds[0] if preds else None
            for child in children[node_idx]:
                pos, token, conf = edges[child]
                if self.cfg.traj_global_verify:
                    ok = top is not None and top[0] == pos and top[1] == token
                else:
                    ok = self._verify_at(logits_rows[node_idx], pos, token)
                if ok:
                    node_idx = child
                    decisions.append((pos, token, conf))
                    matched = True
                    break
            if not matched:
                break

        if not decisions:
            # Nothing could be committed: always make progress.
            top = self._top1(logits_row, masked)
            if top is not None:
                decisions = [top]
                self._commit(state, decisions)
                return decisions, None

        self._commit(state, decisions)
        return decisions, logits_rows[node_idx]

    def _routing_probs(
        self, logits_row: torch.Tensor, positions: Sequence[int]
    ) -> List[float]:
        idx = torch.tensor(list(positions), dtype=torch.long, device=logits_row.device)
        lg = logits_row.index_select(0, idx).float()
        lg[:, self.cfg.mask_id] = float("-inf")
        probs = torch.softmax(lg, dim=-1)
        return probs.max(dim=-1).values.tolist()

    # --------------------------------------------------------------- chunk-spec
    #
    # Port of ``ChunkSpeculative`` (SGLang-0.5.6
    # ``algorithm/chunk_spec.py``).  A round drafts the top-1 token of every
    # masked position, splits the drafts at ``tau`` and builds one batched
    # verification forward:
    #
    # * High decisions are cut into groups of ``high_chunk_size``.  Level ``i``
    #   commits every group's first ``i`` decisions, so one row verifies the
    #   ``(i+1)``-th decision of every group at once.
    # * Low decisions are cut into changepoint clusters (one chain per cluster)
    #   by the spacing of their positions; a chain survives only when its best
    #   position clears ``min_conf_ratio`` of the round's best low confidence.
    #   Every chain is a path of one-decision rows rooted at the complete high
    #   state.
    # * Cross-validation lets chains that passed every lower level vote on each
    #   candidate, then commits the decisions that the vote does not reject.
    #
    # The readout mirrors SGLang's Triton helpers: drafts use the argmax with
    # the mask logit excluded; high verification excludes it too; chain and
    # vote predictions are plain argmax.  EOS is additionally excluded when the
    # Dream Instruct protocol asks for it, matching the other decoders here.
    # The SGLang next-block (tail-row) and borrowed-KV optimizations are not
    # ported: Fast-dLLM's dual cache already warms the canvas once per block.

    def _cs_bump(self, key: str, n: int = 1) -> None:
        """Accumulate a chunk-spec commit-source counter."""
        self.cs_stats[key] = self.cs_stats.get(key, 0) + n

    def _cs_suppressed_eos(self) -> Optional[int]:
        if not self.cfg.suppress_eos or self.cfg.eos_id is None:
            return None
        if self.cfg.eos_policy == "full" or (
            self.cfg.eos_policy == "after_block" and self._suppress_now
        ):
            return int(self.cfg.eos_id)
        return None

    @staticmethod
    def _cs_pair_logits(
        logits_rows: torch.Tensor, pairs: Sequence[Tuple[int, int]]
    ) -> torch.Tensor:
        """Gather ``[len(pairs), V]`` logits at ``(row, position)`` pairs."""
        rows = torch.tensor(
            [r for r, _ in pairs], dtype=torch.long, device=logits_rows.device
        )
        pos = torch.tensor(
            [p for _, p in pairs], dtype=torch.long, device=logits_rows.device
        )
        return logits_rows[rows, pos].float()

    def _cs_argmax(
        self,
        logits_rows: torch.Tensor,
        pairs: Sequence[Tuple[int, int]],
        exclude_mask_first: int = 0,
    ) -> List[int]:
        """Argmax at each pair; the first pairs drop mask (and EOS if suppressed)."""
        if not pairs:
            return []
        sel = self._cs_pair_logits(logits_rows, pairs)
        if exclude_mask_first:
            sel[:exclude_mask_first, self.cfg.mask_id] = float("-inf")
        eos = self._cs_suppressed_eos()
        if eos is not None and eos < sel.shape[-1]:
            sel[:, eos] = float("-inf")
        return sel.argmax(dim=-1).tolist()

    def _cs_top1(
        self, logits_rows: torch.Tensor, pairs: Sequence[Tuple[int, int]]
    ) -> Tuple[List[int], List[float]]:
        """``(token, softmax confidence)`` at each pair, mask/EOS excluded."""
        if not pairs:
            return [], []
        sel = self._cs_pair_logits(logits_rows, pairs)
        sel[:, self.cfg.mask_id] = float("-inf")
        eos = self._cs_suppressed_eos()
        if eos is not None and eos < sel.shape[-1]:
            sel[:, eos] = float("-inf")
        probs = torch.softmax(sel, dim=-1)
        conf, tok = probs.max(dim=-1)
        return tok.tolist(), conf.tolist()

    def _cs_draft(
        self,
        logits_rows: torch.Tensor,
        rows_idx: Sequence[int],
        positions: Sequence[int],
    ) -> Dict[int, Decision]:
        if not positions:
            return {}
        tok, conf = self._cs_top1(logits_rows, list(zip(rows_idx, positions)))
        return {
            int(p): (int(p), int(t), float(c))
            for p, t, c in zip(positions, tok, conf)
        }

    def _cs_chain_low(
        self, low: List[Decision], masked: Sequence[int], num_masks: int
    ) -> Tuple[List[List[Decision]], Dict[int, float]]:
        """Cut low decisions into changepoint clusters, one chain per cluster."""
        if not low:
            return [], {}
        conf_of = {d[0]: d[2] for d in low}
        tok_of = {d[0]: d[1] for d in low}
        pending = len(masked) / num_masks if num_masks else 1.0
        floor = self.cfg.min_conf_ratio * pending * max(conf_of.values())

        ordered = sorted(conf_of)
        n = len(ordered)
        if n <= 1:
            clusters = [list(ordered)]
        else:
            spacings = [float(ordered[i + 1] - ordered[i]) for i in range(n - 1)]
            baseline = min(spacings)
            excess = [d - baseline for d in spacings]
            if not any(excess):
                clusters = [list(ordered)]
            else:
                # Prefix sums of the squared excess for O(1) segment cost.
                s2 = [0.0]
                for x in excess:
                    s2.append(s2[-1] + x * x)

                penalty = self.cfg.cp_penalty * math.log(n)
                # best[j]: cheapest segmentation of [0..j); prev[j]: last start.
                best = [0.0] * (n + 1)
                prev = [0] * (n + 1)
                for j in range(1, n + 1):
                    best_j = float("inf")
                    for i in range(j):
                        candidate = (
                            best[i] + (s2[j - 1] - s2[i]) + (penalty if i else 0.0)
                        )
                        if candidate < best_j:
                            best_j = candidate
                            prev[j] = i
                    best[j] = best_j

                clusters = []
                end = n
                while end > 0:
                    start = prev[end]
                    clusters.append(list(ordered[start:end]))
                    end = start
                clusters.reverse()

        chunks = [
            cluster
            for cluster in clusters
            if max(conf_of[p] for p in cluster) >= floor
        ]
        chunks.sort(key=lambda chunk: chunk[0])
        chains = [
            [
                (p, tok_of[p], conf_of[p])
                for p in sorted(chunk, key=lambda p: conf_of[p], reverse=True)
            ]
            for chunk in chunks
        ]
        return chains, conf_of

    @staticmethod
    def _build_row_tokens(
        base: Sequence[int], decisions: Sequence[Decision]
    ) -> List[int]:
        row = list(base)
        for p, t, _c in decisions:
            row[p] = t
        return row

    def _cs_layout(
        self,
        base: Sequence[int],
        high_chunks: Sequence[Sequence[Decision]],
        chains: Sequence[Sequence[Decision]],
        drop_base: bool,
    ) -> Tuple[List[List[int]], int, List[List[int]]]:
        """Lay out the verification rows.

        Without ``drop_base`` row 0 is the base state and level ``i`` is
        verified on row ``i``.  Exact drafts make that check a no-op, so the
        row is dropped: level ``i`` is verified on row ``i - 1`` and level 0 is
        accepted unverified.  ``node_rows[c][m]`` is the row verifying decision
        ``m`` of chain ``c`` (the state with decisions ``0..m-1`` committed).
        """
        rows: List[List[int]] = []
        if not drop_base:
            rows.append(list(base))
        prev = rows[0] if rows else list(base)
        num_levels = max((len(chunk) for chunk in high_chunks), default=0)
        for level in range(num_levels):
            decisions = [
                chunk[level] for chunk in high_chunks if level < len(chunk)
            ]
            rows.append(self._build_row_tokens(prev, decisions))
            prev = rows[-1]
        if not rows:
            rows.append(list(base))
        root_row = len(rows) - 1

        node_rows: List[List[int]] = []
        for chain in chains:
            chain_rows = [root_row]
            node = list(rows[root_row])
            for decision in chain:
                node = self._build_row_tokens(node, [decision])
                rows.append(node)
                chain_rows.append(len(rows) - 1)
            node_rows.append(chain_rows)
        return rows, root_row, node_rows

    def _cs_verify(
        self,
        logits_rows: torch.Tensor,
        rows: Sequence[Sequence[int]],
        high_chunks: Sequence[Sequence[Decision]],
        chains: Sequence[Sequence[Decision]],
        node_rows: Sequence[Sequence[int]],
        drop_base: bool,
    ) -> Tuple[List[Decision], int, List[int], List[List[int]]]:
        """Read the round's predictions and cross-validate the low chains.

        Returns ``(accepted_high, high_row, a_chunks, accept)``: the high
        decisions that passed, the number of leading levels whose decisions all
        passed, each chain's all-passed prefix, and the decision indices to
        commit per chain.
        """
        high_flat = [d for chunk in high_chunks for d in chunk]
        pairs: List[Tuple[int, int]] = [
            (level - 1 if drop_base else level, d[0])
            for chunk in high_chunks
            for level, d in enumerate(chunk)
            if not (drop_base and level == 0)
        ]
        n_high = len(pairs)

        for c, chain in enumerate(chains):
            for m, d in enumerate(chain):
                pairs.append((node_rows[c][m], d[0]))

        # A voter may only read a node whose state still masks the position.
        vote: Dict[Tuple[int, int, int, int], int] = {}
        for c, chain in enumerate(chains):
            for m, d in enumerate(chain):
                p = d[0]
                for c2, endpoints in enumerate(node_rows):
                    if c2 == c:
                        continue
                    for j, endpoint in enumerate(endpoints):
                        if rows[endpoint][p] == self.cfg.mask_id:
                            vote[(c, m, c2, j)] = len(pairs)
                            pairs.append((endpoint, p))

        if not pairs:
            if drop_base:
                num_levels = max(
                    (len(chunk) for chunk in high_chunks), default=0
                )
                return (
                    list(high_flat),
                    num_levels,
                    [0] * len(chains),
                    [[] for _ in chains],
                )
            return [], 0, [0] * len(chains), [[] for _ in chains]

        tokens = self._cs_argmax(
            logits_rows, pairs, exclude_mask_first=n_high
        )

        # High hits: exact drafts accept level 0 as-is, otherwise compare the
        # row's argmax with the drafted token.
        hits: List[bool] = []
        checked = 0
        for chunk in high_chunks:
            for level, d in enumerate(chunk):
                if drop_base and level == 0:
                    hits.append(True)
                else:
                    hits.append(tokens[checked] == d[1])
                    checked += 1
        pred = tokens[n_high:]

        accepted_high = [d for d, ok in zip(high_flat, hits) if ok]
        num_levels = max((len(chunk) for chunk in high_chunks), default=0)
        level_ok = [True] * num_levels
        off = 0
        for chunk in high_chunks:
            for level in range(len(chunk)):
                level_ok[level] = level_ok[level] and bool(hits[off])
                off += 1
        high_row = next(
            (i for i, ok in enumerate(level_ok) if not ok), len(level_ok)
        )

        # Each chain's candidates were predicted contiguously, in chain order.
        par_len: List[int] = []
        cand_off = 0
        for chain in chains:
            matched = 0
            for m in range(len(chain)):
                if pred[cand_off + m] != chain[m][1]:
                    break
                matched += 1
            par_len.append(matched)
            cand_off += len(chain)

        # Cross-validation: a branch votes only while it has passed every lower
        # level.  A candidate passes when more than half of all its voters
        # predict its exact token and at least one clean voter does not veto it.
        a_chunks = [0] * len(chains)
        accept: List[List[int]] = [[] for _ in chains]
        for m in range(max((len(ch) for ch in chains), default=0)):
            for c, chain in enumerate(chains):
                if m >= len(chain) or m >= par_len[c]:
                    continue
                tok = chain[m][1]
                matches = totals = old_matches = old_totals = 0
                for c2 in range(len(chains)):
                    k = par_len[c2]
                    if c2 == c or k <= 0:
                        continue
                    pi = vote.get((c, m, c2, k))
                    if pi is None:
                        continue
                    agree = pred[pi - n_high] == tok
                    old_totals += 1
                    old_matches += int(agree)
                    if a_chunks[c2] < min(m, k):
                        continue
                    totals += 1
                    matches += int(agree)
                old_ok = old_totals == 0 or 2 * old_matches > old_totals
                vetoed = totals > 0 and matches == 0
                if old_ok and not vetoed:
                    accept[c].append(m)
                    if a_chunks[c] == m:
                        a_chunks[c] = m + 1

        return accepted_high, high_row, a_chunks, accept

    def _cs_reuse_drafts(
        self,
        logits_rows: torch.Tensor,
        rows: Sequence[Sequence[int]],
        remaining: Sequence[int],
        committed: Sequence[int],
        high_row: int,
        num_levels: int,
        all_high: bool,
        chains: Sequence[Sequence[Decision]],
        a_chunks: Sequence[int],
        node_rows: Sequence[Sequence[int]],
        root_row: int,
        base: Sequence[int],
        drop_base: bool,
    ) -> Tuple[Dict[int, Decision], bool]:
        """Draft the still-masked positions from this batch's logits.

        An exact row drafts every position.  Otherwise the rows whose decisions
        were all accepted vote per position; a pooled draft that does not clear
        ``promote_tau`` falls back to the single-row source.
        """
        exact = next((i for i, r in enumerate(rows) if r == committed), None)
        if exact is not None:
            return self._cs_draft(
                logits_rows, [exact] * len(remaining), remaining
            ), True

        src_row: Dict[int, int] = {}
        if all_high:
            for c, chain in enumerate(chains):
                for j, (p, _t, _cf) in enumerate(chain):
                    src_row[p] = node_rows[c][min(a_chunks[c], j)]
        if drop_base:
            verified = high_row - 1 if num_levels else 0
            default = verified
        else:
            verified = high_row
            default = root_row if all_high else 0
        single = [src_row.get(p, default) for p in remaining]

        voters = [0, verified]
        if all_high:
            voters += [node_rows[c][a_chunks[c]] for c in range(len(chains))]
        voters = list(dict.fromkeys(voters))
        depth = {
            r: sum(a != b for a, b in zip(rows[r], base)) for r in voters
        }

        pairs: List[Tuple[int, int]] = []
        votes: List[List[int]] = []
        single_at: List[int] = []
        for p, srow in zip(remaining, single):
            here = []
            for r in voters:
                if rows[r][p] == self.cfg.mask_id:
                    here.append(len(pairs))
                    pairs.append((r, p))
            votes.append(here)
            single_at.append(len(pairs))
            pairs.append((srow, p))
        tok_l, conf_l = self._cs_top1(logits_rows, pairs)
        pred = list(zip(tok_l, conf_l))

        out: Dict[int, Decision] = {}
        for i, p in enumerate(remaining):
            tok_s, conf_s = pred[single_at[i]]
            if not votes[i]:
                out[p] = (p, tok_s, conf_s)
                continue
            agg: Dict[int, List[Tuple[float, int]]] = {}
            for k in votes[i]:
                agg.setdefault(pred[k][0], []).append(
                    (pred[k][1], pairs[k][0])
                )
            token = max(agg, key=lambda t: sum(c for c, _ in agg[t]))
            conf = max(agg[token], key=lambda cr: (depth[cr[1]], cr[0]))[0]
            out[p] = (
                (p, token, conf) if conf > self.cfg.promote_tau
                else (p, tok_s, conf_s)
            )
        return out, False

    def _chunk_spec_round(
        self,
        state: torch.Tensor,
        masked: Sequence[int],
        num_masks: int,
        forward_rows,
        logits_row: Optional[torch.Tensor],
        drafts: Dict[int, Decision],
        drafts_exact: bool,
    ) -> Tuple[List[Decision], Optional[torch.Tensor], Dict[int, Decision], bool]:
        """One chunk-spec draft/verify/commit round inside the current block.

        Returns ``(committed, next_logits, drafts, drafts_exact)``.  ``drafts``
        seeds the next round, so no logits forward is needed when they cover
        every remaining mask.  ``next_logits`` is always ``None`` for now: the
        carried drafts subsume the rejected state's logits.
        """
        cfg = self.cfg
        base = state.tolist()
        masked_set = set(masked)

        # One fresh draft forward unless the carried drafts cover every mask.
        # The block's warmup logits already describe the initial state, so the
        # first round reuses them instead of forwarding the base row again.
        if not masked_set.issubset(drafts):
            if logits_row is not None:
                draft_logits = logits_row.unsqueeze(0)
            else:
                draft_logits = forward_rows([base])
            drafts = self._cs_draft(
                draft_logits, [0] * len(masked), masked
            )
            drafts_exact = True
        else:
            drafts = {p: d for p, d in drafts.items() if p in masked_set}
        if not drafts:
            return [], None, {}, False

        ranked = sorted(drafts.values(), key=lambda d: d[2], reverse=True)
        high = [d for d in ranked if d[2] > cfg.tau]
        low_all = [d for d in ranked if d[2] <= cfg.tau]
        low = low_all
        if cfg.low_commit_threshold > 0.0:
            # Commit floor for low decisions: drop the ones that are not
            # confident enough so they stay masked for a later round instead
            # of being verified and committed on a thin context.  Dropping
            # them also removes their chain rows from this round's batch.
            low = [d for d in low if d[2] >= cfg.low_commit_threshold]
        chunk_size = max(1, int(cfg.high_chunk_size))
        high_chunks = [
            high[i : i + chunk_size] for i in range(0, len(high), chunk_size)
        ]
        num_levels = max((len(chunk) for chunk in high_chunks), default=0)

        if not low_all and drafts_exact:
            # Exact drafts and every one above tau: nothing to verify.  They
            # cover every masked position, so the block is complete.  Commit
            # here because the engine relies on this round to apply ``state``.
            cap = int(cfg.max_commits_per_round)
            if cap > 0 and len(high) > cap:
                # Per-round budget: keep the most confident exact drafts (each
                # is the model's argmax of the same base state, so dropping
                # siblings is safe) and re-draft next round.
                kept = sorted(high, key=lambda d: d[2], reverse=True)[:cap]
                self._commit(state, kept)
                self._cs_bump("rounds")
                self._cs_bump("high_committed", len(kept))
                return list(kept), None, {}, False
            self._commit(state, high)
            self._cs_bump("rounds")
            self._cs_bump("high_committed", len(high))
            return list(high), None, {}, True

        chains, conf_of = self._cs_chain_low(low, masked, num_masks)

        # Row cap: keep only the most confident low positions and rebuild the
        # chains; dropped positions stay masked for later rounds.
        level_rows = max(num_levels, 1) if drafts_exact else 1 + num_levels
        planned = level_rows + sum(len(ch) for ch in chains)
        if cfg.max_batch_size > 0 and planned > cfg.max_batch_size:
            budget = max(0, cfg.max_batch_size - level_rows)
            low = sorted(low, key=lambda d: d[2], reverse=True)[:budget]
            chains, conf_of = self._cs_chain_low(low, masked, num_masks)

        rows, root_row, node_rows = self._cs_layout(
            base, high_chunks, chains, drafts_exact
        )
        logits_rows = forward_rows(rows)

        accepted_high, high_row, a_chunks, accept = self._cs_verify(
            logits_rows, rows, high_chunks, chains, node_rows, drafts_exact
        )
        chain_accepted: List[List[Decision]] = [
            [
                (chain[m][0], chain[m][1], conf_of[chain[m][0]])
                for m in accept[c]
            ]
            for c, chain in enumerate(chains)
        ]
        accepted: List[Decision] = list(accepted_high)
        for chunk in chain_accepted:
            accepted.extend(chunk)

        # Optional per-round commit budget (0 = the plain SGLang behaviour).
        cap = int(cfg.max_commits_per_round)
        if cap > 0 and len(accepted) > cap:
            # High decisions are independent (each is verified on its own
            # row), so keeping a confidence-sorted subset is safe.  Chain
            # tokens are only verified on rows rooted at the *full* high
            # state, so they may only join when every accepted high decision
            # is kept; within a chain they are kept as a prefix.
            kept = sorted(accepted_high, key=lambda d: d[2], reverse=True)[:cap]
            budget = cap - len(kept)
            if budget > 0 and len(kept) == len(accepted_high):
                for chunk in chain_accepted:
                    take = chunk[:budget]
                    kept.extend(take)
                    budget -= len(take)
                    if budget <= 0:
                        break
            accepted = kept

        used_fallback = False
        if not accepted:
            # Row 0 is the base state whenever verification produced nothing
            # (exact drafts always accept level 0, so this is the non-exact
            # case or a high-less round).
            current = self._cs_draft(
                logits_rows, [0] * len(masked), masked
            )
            accepted = [max(current.values(), key=lambda d: d[2])]
            used_fallback = True

        # Commit-source diagnostics (no effect on the decoded tokens).
        self._cs_bump("rounds")
        if used_fallback:
            self._cs_bump("fallback_committed")
        else:
            high_pos = {d[0] for d in accepted_high}
            n_high = sum(1 for d in accepted if d[0] in high_pos)
            n_low = len(accepted) - n_high
            self._cs_bump("high_committed", n_high)
            self._cs_bump("low_committed", n_low)
            if n_low and high_row < num_levels:
                # The chain rows are rooted at a state that still contains
                # high drafts that failed verification (and will stay masked).
                self._cs_bump("contaminated_rounds")
                self._cs_bump("contaminated_low_committed", n_low)
            if n_low:
                chain_of = {
                    d[0]: c for c, chain in enumerate(chains) for d in chain
                }
                kept_chains = {
                    chain_of[d[0]] for d in accepted
                    if d[0] not in high_pos and d[0] in chain_of
                }
                if len(kept_chains) >= 2:
                    # Independent chains committed together: each was verified
                    # without the other chains' tokens.
                    self._cs_bump("multi_chain_rounds")
                    self._cs_bump("multi_chain_low_committed", n_low)

        self._commit(state, accepted)
        committed = state.tolist()
        accepted_pos = {d[0] for d in accepted}
        remaining = [p for p in masked if p not in accepted_pos]
        if not remaining:
            return accepted, None, {}, True

        next_drafts, next_exact = self._cs_reuse_drafts(
            logits_rows,
            rows,
            remaining,
            committed,
            high_row,
            num_levels,
            high_row == num_levels,
            chains,
            a_chunks,
            node_rows,
            root_row,
            base,
            drafts_exact,
        )
        return accepted, None, next_drafts, next_exact

    # ----------------------------------------------------------------- vanilla
    @torch.no_grad()
    def _generate_vanilla(
        self, prompt: torch.LongTensor, gen_length: int
    ) -> GenerationResult:
        """Official unaccelerated baseline: full-canvas forward per step.

        Matches ``generate()`` in ``v1/llada/generate.py`` and Dream's
        ``diffusion_steps=gen_length`` baseline: no KV cache, one token
        committed per step inside the current block, so the number of model
        forwards is exactly ``gen_length`` (the "Vanilla" column).
        """
        cfg = self.cfg
        prompt_len = prompt.shape[1]
        x = torch.full(
            (1, prompt_len + gen_length),
            cfg.mask_id,
            dtype=torch.long,
            device=self.device,
        )
        x[:, :prompt_len] = prompt

        self.forwards = 0
        started = time.perf_counter()
        num_blocks = gen_length // cfg.block_length
        steps_per_block = max(1, int(cfg.steps or gen_length) // num_blocks)
        accepted_hist: List[int] = []
        per_block_rounds: List[int] = []
        total_rounds = 0

        for block in range(num_blocks):
            self._suppress_now = self._eos_seen
            start = prompt_len + block * cfg.block_length
            self._commit_offset = start
            end = start + cfg.block_length
            rounds = 0
            for _ in range(steps_per_block):
                masked = [
                    p for p in range(start, end)
                    if int(x[0, p]) == cfg.mask_id
                ]
                if not masked:
                    break
                logits, _ = self._model_forward(x, None, use_cache=False)
                # Slice to the current block before shifting: shifting the
                # whole canvas would materialize a [prompt+gen_length, vocab]
                # tensor every step (600+ MB for Dream).
                if self.logit_shift:
                    carry = logits[0, start - 1] if start > 0 else logits[0, 0]
                    logits_row = self._shift(logits[0, start:end], carry)
                else:
                    logits_row = logits[0, start:end]
                # ``logits_row`` is block-local, so rank local positions and
                # map the winning decision back to canvas coordinates.
                ranked = self._ranked_decisions(
                    logits_row, [p - start for p in masked]
                )
                decisions = [
                    (p + start, t, c) for p, t, c in ranked[:1]
                ]
                self._commit(x[0], decisions)
                accepted_hist.append(len(decisions))
                rounds += 1
            per_block_rounds.append(rounds)
            total_rounds += rounds
            if cfg.progress:
                print(
                    f"  block {block + 1}/{num_blocks}: rounds={rounds} "
                    f"forwards={self.forwards}",
                    flush=True,
                )

        elapsed = time.perf_counter() - started
        generated = x[0, prompt_len:] != cfg.mask_id
        if cfg.eos_id is not None:
            # The official ``show_speed`` counters sum non-EOS generated ids
            # over the whole canvas, so match that definition.
            generated &= x[0, prompt_len:] != cfg.eos_id
        emitted = int(generated.sum().item())
        committed = int((x[0, prompt_len:] != cfg.mask_id).sum().item())
        return self._finalize(GenerationResult(
            sequences=x,
            forwards=self.forwards,
            emitted_tokens=emitted,
            committed_tokens=committed,
            rounds=total_rounds,
            accepted=accepted_hist,
            per_block_rounds=per_block_rounds,
            elapsed_s=elapsed,
        ))

    # ------------------------------------------------------------- dual cache
    @torch.no_grad()
    def _generate_dual(
        self, prompt: torch.LongTensor, gen_length: int
    ) -> GenerationResult:
        """Fast-dLLM dual-cache decoding (the paper's "DC").

        Each block starts from a full-canvas warmup whose K/V for *future*
        mask blocks stays in the cache; every refinement round forwards only
        the current block and overwrites that block's cached K/V in place.
        This is the exact semantics of ``generate_with_dual_cache`` (LLaDA)
        and ``DreamGenerationMixin._sample(dual_cache=True)`` (Dream).
        """
        cfg = self.cfg
        prompt_len = prompt.shape[1]
        x = torch.full(
            (1, prompt_len + gen_length),
            cfg.mask_id,
            dtype=torch.long,
            device=self.device,
        )
        x[:, :prompt_len] = prompt

        self.forwards = 0
        started = time.perf_counter()
        num_blocks = gen_length // cfg.block_length
        accepted_hist: List[int] = []
        per_block_rounds: List[int] = []
        total_rounds = 0

        for block in range(num_blocks):
            self._suppress_now = self._eos_seen
            start = prompt_len + block * cfg.block_length
            self._commit_offset = start
            end = start + cfg.block_length
            state = x[0, start:end].clone()

            # One full-canvas warmup per block, including the future masks.
            warm_logits, warm_past = self._model_forward(
                x, None, use_cache=True
            )
            replace_position = torch.zeros_like(x, dtype=torch.bool)
            replace_position[:, start:end] = True
            carry = (
                warm_logits[0, start - 1].float()
                if self.logit_shift and start > 0
                else None
            )
            logits_row = self._shift(warm_logits[0, start:end], carry)

            def forward_rows(states):
                return self._forward_dual_rows(
                    states, warm_past, replace_position, carry
                )

            rounds = 0
            native_round_idx = 0
            next_logits = None
            # Chunk-spec carries its drafts across rounds; ``cs_num_masks`` is
            # the block's initial mask count (blocks start fully masked).
            cs_drafts: Dict[int, Decision] = {}
            cs_exact = False
            cs_num_masks = int((state == cfg.mask_id).sum().item())
            for _ in range(cfg.max_rounds):
                masked = self._masked(state, cfg.mask_id)
                if not masked:
                    break

                if cfg.alg == "chunk_spec":
                    decisions, next_logits, cs_drafts, cs_exact = (
                        self._chunk_spec_round(
                            state,
                            masked,
                            cs_num_masks,
                            forward_rows,
                            logits_row,
                            cs_drafts,
                            cs_exact,
                        )
                    )
                    # ``_chunk_spec_round`` already commits to ``state`` (it
                    # needs the committed state for its exact-row lookup).
                    accepted_hist.append(len(decisions))
                    rounds += 1
                    # Carried drafts cover the remaining masks, so the next
                    # round forwards only when they do not.  ``next_logits`` is
                    # None: the verification batch's logits are either reused
                    # as drafts or superseded by a fresh forward.
                    logits_row = next_logits
                    continue

                if cfg.alg == "native":
                    if (
                        native_round_idx == 0
                        and self.logit_shift
                        and 0 in masked
                    ):
                        # Dream's dual-cache sampler commits exactly the first
                        # position of the block from the warmup forward, then
                        # applies confidence_threshold in the loop below.
                        decisions = self._ranked_decisions(logits_row, [0])[:1]
                    else:
                        decisions = self._native_round(
                            state, logits_row, masked, native_round_idx
                        )
                    self._commit(state, decisions)
                    accepted_hist.append(len(decisions))
                    native_round_idx += 1
                elif cfg.alg == "traj_spec":
                    decisions, next_logits = self._traj_spec_round(
                        state, logits_row, masked, forward_rows
                    )
                    accepted_hist.append(len(decisions))
                else:
                    raise ValueError(f"unknown alg {cfg.alg!r}")
                rounds += 1

                if not self._masked(state, cfg.mask_id):
                    break
                # The verification row that produced the accepted prefix
                # already has the logits for the updated state; only forward
                # again when acceptance stopped mid-row. The warmup cache
                # itself is never mutated (verification rows clone it).
                logits_row = (
                    next_logits
                    if next_logits is not None
                    else self._forward_dual_block(
                        state.tolist(), warm_past, replace_position, carry
                    )
                )

            x[0, start:end] = state
            per_block_rounds.append(rounds)
            total_rounds += rounds
            if cfg.progress:
                print(
                    f"  block {block + 1}/{num_blocks}: rounds={rounds} "
                    f"forwards={self.forwards}",
                    flush=True,
                )

        elapsed = time.perf_counter() - started
        generated = x[0, prompt_len:] != cfg.mask_id
        if cfg.eos_id is not None:
            # The official ``show_speed`` counters sum non-EOS generated ids
            # over the whole canvas, so match that definition.
            generated &= x[0, prompt_len:] != cfg.eos_id
        emitted = int(generated.sum().item())
        committed = int((x[0, prompt_len:] != cfg.mask_id).sum().item())
        return self._finalize(GenerationResult(
            sequences=x,
            forwards=self.forwards,
            emitted_tokens=emitted,
            committed_tokens=committed,
            rounds=total_rounds,
            accepted=accepted_hist,
            per_block_rounds=per_block_rounds,
            elapsed_s=elapsed,
        ))

    # --------------------------------------------------------------------- SSD
    # Paper-faithful Self Speculative Decoding (Algorithm 1):
    #   1. SelfDraft: one full-canvas warmup per block drafts the top-1 token
    #      and softmax confidence of every remaining masked position;
    #   2. select up to ``max_spec_tokens`` positions of the *current block* in
    #      confidence order (§3.2.2); the block is completed before the next
    #      starts, so no candidate crosses a block boundary;
    #   3. build the N+1-node linear chain (row r has the first r candidates
    #      placed);
    #   4. batch-verify the chain in one forward (§3.2.4): every row replaces
    #      the current block's K/V in a private copy of the block warmup cache,
    #      exactly like Native's dual cache;
    #   5. walk the chain: at every row take the model's step-wise top-1
    #      decision -- the same decision Native's ``threshold=None`` decoder
    #      commits, including Dream's "commit block-local position 0 first"
    #      rule -- accept it, and descend only when it equals the next draft.
    #      The committed tokens are therefore exactly the top-1 tokens;
    #   6. the stopping row's logits become the next draft (UpdateDrafts, with
    #      no extra forward, which is what makes the paper's N/(N+1) step
    #      bound attainable).
    #
    # Dream's logits are shifted by one position, so the block-window forward
    # includes one position to the left and drops the last logit, exactly like
    # the official dual-cache sampler's ``cat([logits[:, :1], logits[:, :-1]])``.

    def _self_spec_draft(self, preds: torch.Tensor):
        """Argmax draft + its softmax confidence over the block."""
        probs, _ = self._probs(preds, list(range(preds.shape[0])))
        tokens = self._draw(probs)
        conf = probs.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
        return tokens, conf

    @staticmethod
    def _self_spec_top1(masks, tokens, probs, first_step, logit_shift):
        """The step-wise top-1 decision inside the block.

        Mirrors ``native`` with ``threshold=None``: commit the most confident
        masked position.  Dream's official dual-cache sampler commits the
        block's first position outright before applying confidence selection
        (``modeling_dream`` ``_sample(dual_cache=True)``), so ``first_step``
        picks block-local position 0 when the model uses a shifted readout.
        """
        best = None
        for pos in masks:
            i = pos
            if i < 0 or i >= tokens.numel():
                continue
            tok = int(tokens[i].item())
            conf = float(probs[i, tok].item())
            if first_step and logit_shift and pos == 0:
                return pos, tok, conf
            if best is None or conf > best[2]:
                best = (pos, tok, conf)
        return best

    @staticmethod
    def _self_spec_select(masks, tokens, conf, k, first_step, logit_shift):
        """Up to ``k`` draft positions in the paper's confidence order (§3.2.2).

        The paper selects from the current block only; blocks are therefore
        completed before the next one starts, which is what keeps the dual
        cache and the root decisions identical to top-1 decoding.
        """
        ranked = []
        for pos in masks:
            i = pos
            if i < 0 or i >= tokens.numel():
                continue
            ranked.append((pos, int(tokens[i].item()), float(conf[i].item())))
        if not ranked:
            return []
        if first_step and logit_shift:
            # Dream commits position 0 first; put that draft at the head of the
            # chain so the chain can extend it.
            head = [d for d in ranked if d[0] == 0]
            rest = sorted((d for d in ranked if d[0] != 0), key=lambda d: -d[2])
            ranked = head + rest
        else:
            ranked.sort(key=lambda d: -d[2])
        return ranked[:k]

    def _self_spec_round(self, state, masks, selected, past,
                         replace_position, carry, root_logits=None,
                         first_step=False):
        """Build and verify the N+1-node chain in one batched block forward.

        ``state`` is the block-local canvas (``block_length`` tokens),
        ``masks`` its remaining masked positions and ``selected`` the candidate
        drafts in priority order.  Row 0 is the current state (the root); row r
        has the first r candidates placed.  ``root_logits`` is the block
        warmup's readout for row 0; when given, only the draft rows are
        forwarded.  Every row replaces the block's K/V inside a private copy of
        the block warmup cache, exactly like Native's ``forward_rows``.
        """
        states = [state.tolist()]
        metas = [dict(masks=list(masks), verify=None, expected=None)]
        cur = state.tolist()
        cur_masks = list(masks)
        for pos, tok, _conf in selected:
            # A mask-token draft is a no-op commit: the position stays masked,
            # so later rows in the chain must still be allowed to pick it.
            if tok != self.cfg.mask_id and pos in cur_masks:
                cur_masks.remove(pos)
            cur = list(cur)
            cur[pos] = tok
            states.append(cur)
            metas.append(dict(masks=list(cur_masks), verify=pos, expected=tok))

        n_nodes = len(states)
        if root_logits is not None:
            row_preds = [root_logits]
            if n_nodes > 1:
                draft_preds = self._forward_dual_rows(
                    states[1:], past, replace_position, carry
                )
                row_preds.extend(draft_preds)
        else:
            row_preds = self._forward_dual_rows(
                states, past, replace_position, carry
            )

        rows = []
        block_positions = list(range(state.shape[0]))
        for idx, node in enumerate(metas):
            if not node["masks"]:
                rows.append(None)
                continue
            # Read the whole block so ``tokens[pos]``/``probs[pos, :]`` line up
            # with block-local positions used by the selection/policy helpers.
            probs, _ = self._probs(row_preds[idx], block_positions)
            rows.append((self._draw(probs), probs))

        # Hierarchical verification: each row's model decision must equal the
        # next draft to descend; the row's own decision is committed either
        # way, so the accepted prefix is exactly the top-1 decode order.
        accepted: List[Decision] = []
        idx = 0
        while True:
            if rows[idx] is None:
                break
            tokens, probs = rows[idx]
            best = self._self_spec_top1(
                metas[idx]["masks"], tokens, probs,
                first_step and idx == 0, self.logit_shift,
            )
            if best is None:
                break
            accepted.append(best)
            if idx == n_nodes - 1:
                break
            nxt = metas[idx + 1]
            if nxt["verify"] == best[0] and nxt["expected"] == best[1]:
                idx += 1
            else:
                break

        # UpdateDrafts: reuse the stopping row's block readout as the next
        # draft; no extra forward, so the paper's N/(N+1) step bound holds.
        probs, _ = self._probs(row_preds[idx], list(range(state.shape[0])))
        tokens = self._draw(probs)
        conf = probs.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
        return accepted, (tokens, conf)

    @torch.no_grad()
    def _generate_self_spec(self, prompt: torch.LongTensor, gen_length: int) -> GenerationResult:
        """SSD (Algorithm 1) over Fast-dLLM's block-wise dual cache.

        Blocks are decoded in order, exactly like ``native``: one full-canvas
        warmup per block, then speculative rounds whose rows all replace the
        current block's K/V.  The root row of every round is the step-wise
        top-1 decision, so the committed sequence is the top-1 sequence.
        """
        cfg = self.cfg
        prompt_len = prompt.shape[1]
        block = cfg.block_length
        draft_length = max(1, int(cfg.max_spec_tokens))
        mask_id = cfg.mask_id
        length = prompt_len + gen_length
        num_blocks = gen_length // block

        x = torch.full(
            (1, length), mask_id, dtype=torch.long, device=self.device
        )
        x[:, :prompt_len] = prompt

        self.forwards = 0
        started = time.perf_counter()
        accepted_hist: List[int] = []
        per_block_rounds: List[int] = []
        total_rounds = 0
        max_rounds = cfg.max_rounds or (2 * block + 8)

        for b in range(num_blocks):
            start = prompt_len + b * block
            end = start + block
            state = x[0, start:end].clone()
            self._commit_offset = start
            self._suppress_now = self._eos_seen

            # Per-block dual-cache warmup, identical to Native: full canvas
            # with the current block still masked.  Its block readout is both
            # the self-draft and the root row of the first round.
            warm_logits, past = self._model_forward(x, None, use_cache=True)
            replace_position = torch.zeros_like(x, dtype=torch.bool)
            replace_position[:, start:end] = True
            carry = (
                warm_logits[0, start - 1].float()
                if self.logit_shift and start > 0
                else None
            )
            root_logits = self._shift(warm_logits[0, start:end], carry)
            draft_tokens, draft_conf = self._self_spec_draft(root_logits)
            first_step = True
            rounds = 0

            while rounds < max_rounds:
                masks = self._masked(state, mask_id)
                if not masks:
                    break
                selected = self._self_spec_select(
                    masks, draft_tokens, draft_conf, draft_length,
                    first_step, self.logit_shift,
                )
                accepted, (draft_tokens, draft_conf) = self._self_spec_round(
                    state, masks, selected, past, replace_position, carry,
                    root_logits if first_step else None,
                    first_step=first_step,
                )
                accepted_hist.append(len(accepted))
                if accepted:
                    self._commit(state, accepted)
                first_step = False
                rounds += 1
                total_rounds += 1

            x[0, start:end] = state
            per_block_rounds.append(rounds)
            if cfg.progress:
                print(
                    f"  block {b + 1}/{num_blocks}: rounds={rounds} "
                    f"forwards={self.forwards}",
                    flush=True,
                )

        elapsed = time.perf_counter() - started
        generated = x[0, prompt_len:] != mask_id
        if cfg.eos_id is not None:
            generated &= x[0, prompt_len:] != cfg.eos_id
        emitted = int(generated.sum().item())
        committed = int((x[0, prompt_len:] != cfg.mask_id).sum().item())
        return self._finalize(GenerationResult(
            sequences=x,
            forwards=self.forwards,
            emitted_tokens=emitted,
            committed_tokens=committed,
            rounds=total_rounds,
            accepted=accepted_hist,
            per_block_rounds=per_block_rounds,
            elapsed_s=elapsed,
        ))

    # ----------------------------------------------------------------- generate
    def _finalize(self, result: GenerationResult) -> GenerationResult:
        """Attach answer-phase accounting (see ``GenerationResult``)."""
        if self._answer_done:
            result.answer_forwards = self.answer_forwards
            result.answer_seconds = self.answer_seconds
            result.answer_tokens = self.answer_tokens
        else:
            # EOS-suppressed run (or the answer never completed): the whole
            # generation is the answer.
            result.answer_forwards = result.forwards
            result.answer_seconds = result.elapsed_s
            result.answer_tokens = result.emitted_tokens
        return result

    @torch.no_grad()
    def generate(
        self,
        prompt: torch.LongTensor,
        max_new_tokens: Optional[int] = None,
    ) -> GenerationResult:
        cfg = self.cfg
        assert prompt.shape[0] == 1, "benchmark decoders use batch size 1"
        gen_length = cfg.gen_length if max_new_tokens is None else max_new_tokens
        assert gen_length % cfg.block_length == 0
        num_blocks = gen_length // cfg.block_length
        if cfg.steps is not None:
            assert cfg.steps % num_blocks == 0, (
                f"steps ({cfg.steps}) must be divisible by num_blocks "
                f"({num_blocks})"
            )

        prompt = prompt.to(self.device)
        self._eos_seen = False
        self._suppress_now = False
        self._prompt_len = prompt.shape[1]
        self._gen_started = time.perf_counter()
        self._commit_offset = 0
        self._answer_pos = None
        self._answer_done = False
        self.cs_stats = {}
        self.answer_forwards = 0
        self.answer_seconds = 0.0
        self.answer_tokens = 0
        if cfg.alg == "vanilla":
            return self._finalize(self._generate_vanilla(prompt, gen_length))
        if cfg.alg == "self_spec":
            assert gen_length % cfg.block_length == 0
            return self._finalize(self._generate_self_spec(prompt, gen_length))
        if cfg.alg == "chunk_spec" and cfg.cache_mode != "dual":
            raise ValueError(
                "chunk_spec is implemented on Fast-dLLM's dual cache; "
                f"set cache_mode='dual' (got {cfg.cache_mode!r})"
            )
        if cfg.cache_mode == "dual":
            return self._finalize(self._generate_dual(prompt, gen_length))
        prompt_len = prompt.shape[1]
        x = torch.full(
            (1, prompt_len + gen_length),
            cfg.mask_id,
            dtype=torch.long,
            device=self.device,
        )
        x[:, :prompt_len] = prompt

        self.forwards = 0
        started = time.perf_counter()
        accepted_hist: List[int] = []
        per_block_rounds: List[int] = []
        total_rounds = 0

        if cfg.cache_mode == "prompt":
            assert num_blocks == 1, (
                "cache_mode=prompt expects block_length == gen_length"
            )
        else:
            assert cfg.cache_mode in ("block", "prefix", "dual")

        # ``block``: Fast-dLLM warms the cache on the *whole* canvas once per
        # block and truncates it to the block boundary, which is what both
        # ``generate_with_prefix_cache`` and ``generate_with_dual_cache`` do.
        # ``prompt``: only the prompt K/V is cached and the generated canvas is
        # re-run every round (Dream's bidirectional attention makes a frozen
        # block-prefix cache lossy).
        prompt_past = None
        prompt_logits = None
        prefix_carry = None
        if prompt_len > 0:
            prompt_logits, prompt_past = self._model_forward(
                prompt, None, use_cache=True
            )
            if self.logit_shift:
                prefix_carry = prompt_logits[0, -1].float()

        for block in range(num_blocks):
            self._suppress_now = self._eos_seen
            start = prompt_len + block * cfg.block_length
            self._commit_offset = start
            end = start + cfg.block_length

            if cfg.cache_mode == "prompt":
                state = x[0, start:end].clone()
                past_key_values = prompt_past
                shift_carry = (
                    prompt_logits[0, -1].float()
                    if self.logit_shift
                    else None
                )
                carry: Optional[torch.Tensor] = None
            elif cfg.cache_mode in ("prefix", "dual"):
                state = x[0, start:end].clone()
                past_key_values = prompt_past
                shift_carry = prefix_carry
                carry: Optional[torch.Tensor] = None
            else:
                warm_logits, warm_past = self._model_forward(
                    x, None, use_cache=True
                )
                past_key_values = _truncate_past(warm_past, start)
                if self.logit_shift:
                    shift_carry = warm_logits[0, start - 1].float()
                    logits_row = self._shift(
                        warm_logits[0, start:end], shift_carry
                    )
                else:
                    shift_carry = None
                    logits_row = warm_logits[0, start:end]
                state = x[0, start:end].clone()
                carry = logits_row
            rounds = 0
            native_round_idx = 0

            for _ in range(cfg.max_rounds):
                masked = self._masked(state, cfg.mask_id)
                if not masked:
                    break
                if carry is None:
                    logits_row = self._forward_state(
                        state, past_key_values, shift_carry
                    )
                else:
                    logits_row = carry
                carry = None

                if cfg.alg == "native":
                    decisions = self._native_round(
                        state, logits_row, masked, native_round_idx
                    )
                    self._commit(state, decisions)
                    accepted_hist.append(len(decisions))
                    native_round_idx += 1
                elif cfg.alg == "traj_spec":
                    decisions, carry = self._traj_spec_round(
                        state, logits_row, masked,
                        lambda rows: self._forward_rows(
                            rows, past_key_values, shift_carry
                        ),
                    )
                    accepted_hist.append(len(decisions))
                else:
                    raise ValueError(f"unknown alg {cfg.alg!r}")
                rounds += 1

            x[0, start:end] = state
            if cfg.cache_mode == "block":
                past_key_values, final_logits = self._extend_prefix(
                    state, past_key_values
                )
                if self.logit_shift:
                    shift_carry = final_logits[0, -1].float()
            elif cfg.cache_mode in ("prefix", "dual"):
                prompt_past, final_logits = self._extend_prefix(
                    state, prompt_past
                )
                if self.logit_shift:
                    prefix_carry = final_logits[0, -1].float()
            per_block_rounds.append(rounds)
            total_rounds += rounds
            if cfg.progress:
                print(
                    f"  block {block + 1}/{num_blocks}: rounds={rounds} "
                    f"forwards={self.forwards}",
                    flush=True,
                )

        elapsed = time.perf_counter() - started
        generated = x[0, prompt_len:] != cfg.mask_id
        if cfg.eos_id is not None:
            # The official ``show_speed`` counters sum non-EOS generated ids
            # over the whole canvas, so match that definition.
            generated &= x[0, prompt_len:] != cfg.eos_id
        emitted = int(generated.sum().item())
        committed = int((x[0, prompt_len:] != cfg.mask_id).sum().item())
        return self._finalize(GenerationResult(
            sequences=x,
            forwards=self.forwards,
            emitted_tokens=emitted,
            committed_tokens=committed,
            rounds=total_rounds,
            accepted=accepted_hist,
            per_block_rounds=per_block_rounds,
            elapsed_s=elapsed,
        ))
