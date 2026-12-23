"""Speculative decoding algorithms for Fast-dLLM v1 (LLaDA / Dream).

The ``traj_spec`` and ``chunk_spec`` implementations follow the algorithms in
SGLang-0.5.6 (``python/sglang/srt/dllm/algorithm/{traj_spec,chunk_spec,
entropy_self_spec,entropy_traj_spec}.py``) but run on Fast-dLLM's block-wise
KV cache instead of SGLang's paged KV pool.  ``self_spec`` is Self Speculative
Decoding (SSD, Algorithm 1 of "Self Speculative Decoding for Diffusion Large
Language Models"):

* ``self_spec`` (SSD) -- per block, self-draft the top-1 token and confidence
  of every masked position; select up to ``max_spec_tokens`` positions of the
  current block in confidence order and verify the N+1-node linear chain in one
  batched dual-cache forward.  The root decision is the same top-1 decision as
  Native's ``threshold=None`` decoder, so the committed sequence is exactly the
  top-1 sequence (lossless).
* ``TrajectorySpeculative`` -- commit a high-confidence root block outright and
  verify a W x D tree of candidate trajectories over the low-confidence
  positions in one batched forward.
* ``ChunkSpeculative`` (``chunk_spec``) -- verify high-confidence decisions
  level by level, cut low-confidence decisions into changepoint clusters, and
  cross-validate the cluster chains (the port of SGLang's ``chunk_spec.py``).

Two readout flavours are provided:

* ``confidence`` (LLaDA): rank masked positions by the max softmax probability
  of the argmax token, as Fast-dLLM's ``low_confidence`` remasking does.
* ``entropy`` (Dream): rank by the negative entropy ``sum(p log p)``, exactly
  what Dream's ``alg=entropy`` sampler uses.

Both flavours decode block by block with an incremental prefix KV cache.  A
verification round forwards R candidate block states in one model call: the
cached prefix K/V is expanded to R rows and each row owns its own block K/V,
so the rows are isolated exactly like SGLang's cloned requests.
"""

from .engine import (
    Decision,
    GenerationResult,
    SpecConfig,
    SpecDecoder,
)

__all__ = ["Decision", "GenerationResult", "SpecConfig", "SpecDecoder"]
