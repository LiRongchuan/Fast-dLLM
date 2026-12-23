"""Prompt construction, answer extraction and execution-based scoring.

The prompt templates follow the SGLang-0.5.6 ``dllmspec-bench`` clients so the
Fast-dLLM numbers are comparable with the SGLang ones:

* GSM8K / MATH / MBPP use an instruct prompt (chat template).
* HumanEval asks for a complete function inside one fenced block; the grader
  runs ``function + tests`` in an isolated subprocess.  If the model instead
  emits only the continuation of the prompt's signature, the prompt is
  prepended.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

# --------------------------------------------------------------------------- #
# prompt builders
# --------------------------------------------------------------------------- #
GSM8K_PROMPT = (
    "Solve the following math problem step by step. "
    "Give your final numerical answer on the last line "
    "in exactly this format: #### <number>\n\n"
    "Question: {question}"
)

# lm-eval ``gsm8k_cot`` 5-shot prompt (same samples/format as the Fast-dLLM
# eval scripts use through lm-eval): "Q: ...\n\nA: ... The answer is X."
GSM8K_FEWSHOT = """Q: There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?

A: There are 15 trees originally. Then there were 21 trees after some more were planted. So there must have been 21 - 15 = 6. The answer is 6.

Q: If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?

A: There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. The answer is 5.

Q: Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?

A: Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. After eating 35, they had 74 - 35 = 39. The answer is 39.

Q: Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many lollipops did Jason give to Denny?

A: Jason started with 20 lollipops. Then he had 12 after giving some to Denny. So he gave Denny 20 - 12 = 8. The answer is 8.

Q: Shawn has five toys. For Christmas, he got two toys each from his mom and dad. How many toys does he have now?

A: Shawn started with 5 toys. If he got 2 toys each from his mom and dad, then that is 4 more toys. 5 + 4 = 9. The answer is 9.

Q: {question}

A:"""

GSM8K_PROMPT_FEWSHOT = GSM8K_FEWSHOT
# Dream's official instruct GSM8K protocol is 0-shot ``Q:/A:``.
GSM8K_PROMPT_DREAM = "Q: {question}\nA:"

MATH_PROMPT = (
    "Solve the following math problem step by step. "
    "Put the final answer in \\boxed{{}} on its own line.\n\n"
    "Problem: {problem}"
)

MBPP_PROMPT = (
    "You are an expert Python programmer, and here is your task:\n"
    "{text}\n\n"
    "Your code should pass these tests:\n"
    "{tests}\n\n"
    "Write the complete Python code in a single ```python``` block. "
    "Include every import it needs."
)

# lm-eval's HumanEval task feeds the raw ``prompt`` field (signature +
# docstring) and lets the model continue the function.
HUMANEVAL_PROMPT = "{prompt}"

# lm-eval's ``gsm8k`` task (the one the official Fast-dLLM ``eval_gsm8k.sh``
# runs through ``--tasks gsm8k --num_fewshot 5``): five *train* examples in
# ``Question:/Answer:`` form whose targets end with ``#### <number>``.  This
# differs from the ``gsm8k_cot`` template above (``Q:/A:`` and "The answer is
# X"), and the difference is not cosmetic: the ``####`` targets make Dream-Base
# stop at the end of its own answer, which is what produces the paper's
# ~280 denoising steps and ~511 generated tokens on GSM8K.
GSM8K_LMEVAL_FEWSHOT_N = 5
# lm-eval's default few-shot sampling is ``random.Random(seed).sample`` over
# the train split with seed 1234 (`--seed 0,1234,1234,1234`).  Crucially, the
# sampler draws a *fresh* set for every test document (``get_context`` is
# called per request), advancing one RNG.  Reproducing that sequence matters:
# a fixed 5-shot set gives ~232 steps / 83% on the first 100 GSM8K problems,
# the per-document sequence gives ~281 / 79% (reference: 280.6 / 74.6).
GSM8K_LMEVAL_SEED = 1234

_LMEVAL_TRAIN = None
_LMEVAL_FEWSHOT_SEQ: list = []
_LMEVAL_RNG = None


@lru_cache(maxsize=1)
def gsm8k_lmeval_fewshot() -> str:
    """Fixed first-draw 5-shot block (kept for callers without an index)."""
    from datasets import load_dataset

    import random

    train = load_dataset("openai/gsm8k", "main", split="train")
    indices = random.Random(GSM8K_LMEVAL_SEED).sample(
        range(len(train)), GSM8K_LMEVAL_FEWSHOT_N
    )
    return _render_lmeval_fewshot(train, indices)


def _render_lmeval_fewshot(train, indices) -> str:
    return "\n\n".join(
        f"Question: {train[i]['question']}\nAnswer: {train[i]['answer']}"
        for i in indices
    )


def gsm8k_lmeval_fewshot_for(index: int) -> str:
    """The few-shot block lm-eval draws for test document ``index``."""
    import random

    from datasets import load_dataset

    global _LMEVAL_TRAIN, _LMEVAL_RNG
    if _LMEVAL_TRAIN is None:
        _LMEVAL_TRAIN = load_dataset("openai/gsm8k", "main", split="train")
        _LMEVAL_RNG = random.Random(GSM8K_LMEVAL_SEED)
    while len(_LMEVAL_FEWSHOT_SEQ) <= index:
        _LMEVAL_FEWSHOT_SEQ.append(
            _LMEVAL_RNG.sample(
                range(len(_LMEVAL_TRAIN)), GSM8K_LMEVAL_FEWSHOT_N
            )
        )
    return _render_lmeval_fewshot(_LMEVAL_TRAIN, _LMEVAL_FEWSHOT_SEQ[index])


def build_prompt(
    dataset: str,
    example: Dict[str, Any],
    gsm8k_fewshot: bool = False,
    dream_style: bool = False,
    gsm8k_format: str = "lmeval",
    index: Optional[int] = None,
) -> str:
    if dataset == "gsm8k":
        if gsm8k_format == "lmeval":
            fewshot = (
                gsm8k_lmeval_fewshot_for(index)
                if index is not None
                else gsm8k_lmeval_fewshot()
            )
            return f"{fewshot}\n\nQuestion: {example['question']}\nAnswer:"
        if gsm8k_fewshot:
            template = GSM8K_PROMPT_FEWSHOT
        elif dream_style:
            template = GSM8K_PROMPT_DREAM
        else:
            template = GSM8K_PROMPT
        return template.format(question=example["question"])
    if dataset == "math":
        return MATH_PROMPT.format(problem=example["problem"])
    if dataset == "mbpp":
        return MBPP_PROMPT.format(
            text=example["text"], tests="\n".join(example["test_list"])
        )
    if dataset == "humaneval":
        return HUMANEVAL_PROMPT.format(prompt=example["prompt"])
    raise ValueError(f"unknown dataset {dataset!r}")


def apply_chat_template(tokenizer, prompt: str) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        tokenize=False,
    )


def encode_prompt(tokenizer, prompt: str, model_kind: str, add_bos: bool = False) -> str:
    """Build the exact prompt the official evaluation feeds the model.

    * LLaDA-8B-Instruct is evaluated through its chat template
      (``eval_llada.py`` sets ``is_instruct`` and applies it).
    * Dream is evaluated as a raw completion; the official ``eval.py`` has
      ``apply_chat_template=False`` and ``add_bos_token=False`` (the scripts
      do not override either), so no BOS is prepended.  The Dream tokenizer
      does not add one automatically.
    """
    if model_kind.startswith("dream"):
        return (tokenizer.bos_token + prompt) if add_bos else prompt
    return apply_chat_template(tokenizer, prompt)


# --------------------------------------------------------------------------- #
# code extraction / execution
# --------------------------------------------------------------------------- #
_FENCE = re.compile(r"\s*```(?:python|py)?\s*")
_FENCED = re.compile(r"```(?:python|py)?\s*\n?(.*?)```", re.DOTALL)
_ASSERT_CALL = re.compile(r"^\s*assert\s+([A-Za-z_]\w*)\s*\(", re.MULTILINE)


def extract_code(text: str) -> str:
    match = _FENCED.search(text)
    if match:
        return match.group(1).strip()
    lines = text.splitlines()
    while lines and _FENCE.fullmatch(lines[0]):
        lines.pop(0)
    while lines and _FENCE.fullmatch(lines[-1]):
        lines.pop()
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines)


_SANITIZE = None


def _get_sanitize():
    """Load the vendored official ``sanitize`` used by postprocess_code.py."""
    global _SANITIZE
    if _SANITIZE is None:
        import importlib.util

        path = (
            Path(__file__).resolve().parents[1]
            / "v1"
            / "llada"
            / "sanitize.py"
        )
        spec = importlib.util.spec_from_file_location("_dllm_sanitize", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _SANITIZE = module.sanitize
    return _SANITIZE


def build_humaneval_program(example: Dict[str, Any], text: str) -> str:
    """Match ``v1/llada/postprocess_code.py``.

    The official postprocess prepends the prompt, keeps the content after the
    first ```python fence, and runs ``sanitize`` to extract the longest
    syntactically valid code snippet. Prose around the code (very common for
    instruct models) would otherwise make the whole program a SyntaxError.
    """
    entry = example["entry_point"]
    raw = (
        example["prompt"]
        + "\n"
        + text.split("```python\n", 1)[-1].split("```")[0]
    )
    try:
        code = _get_sanitize()(raw, entry)
    except Exception:
        code = ""
    if code and code.strip():
        return code
    # Fallback for snippets sanitize rejects outright.
    code = extract_code(text)
    if re.search(rf"^\s*def\s+{re.escape(entry)}\s*\(", code, re.MULTILINE):
        return code
    return example["prompt"] + "\n" + code


def mbpp_entry_point(example: Dict[str, Any]) -> Optional[str]:
    """The function exercised by the task's tests (``assert fn(...)``)."""
    for test in example.get("test_list") or []:
        match = _ASSERT_CALL.match(test)
        if match:
            return match.group(1)
    return None


def extract_mbpp_code(example: Dict[str, Any], text: str) -> str:
    """Extract the solution, not just the first fenced block.

    Dream often emits a skeleton first (``def f(...):`` + ``# your code here``)
    and the real solution in a later fence. Taking the first fence scores the
    skeleton, which cannot even compile. Use the official ``sanitize`` with
    the entry point taken from the tests (the MBPP counterpart of the
    HumanEval postprocess), then fall back to the first fenced block that
    parses.
    """
    entry = mbpp_entry_point(example)
    if entry:
        try:
            code = _get_sanitize()(text, entry)
        except Exception:
            code = ""
        # ``sanitize`` drops functions without a ``return``, so it can return
        # imports-only for a valid solution. Only trust it when the entry
        # function actually survived.
        if code and code.strip() and re.search(
            rf"^\s*(?:async\s+)?def\s+{re.escape(entry)}\s*\(", code, re.MULTILINE
        ):
            return code
    for block in _FENCED.findall(text):
        block = block.strip()
        try:
            compile(block, "<mbpp>", "exec")
        except (SyntaxError, ValueError):
            continue
        return block
    return extract_code(text)


def build_mbpp_program(example: Dict[str, Any], text: str) -> str:
    code = extract_mbpp_code(example, text)
    setup = example.get("test_setup_code") or ""
    tests = "\n".join(example["test_list"])
    return "\n".join(part for part in (setup, code, tests) if part.strip())


def run_python(program: str, timeout: float = 10.0) -> Tuple[bool, str]:
    """Execute a self-contained program in an isolated temp directory."""
    with tempfile.TemporaryDirectory(prefix="dllm_eval_") as tmp:
        path = Path(tmp) / "solution.py"
        path.write_text(program, encoding="utf-8")
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONPATH": "",
            "HOME": tmp,
        }
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(path)],
                cwd=tmp,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return False, f"timeout>{timeout}s"
        if proc.returncode == 0:
            return True, ""
        err = (proc.stderr or proc.stdout or "").strip().splitlines()
        return False, err[-1][:300] if err else f"rc={proc.returncode}"


def score_code(dataset: str, example: Dict[str, Any], text: str,
               timeout: float = 10.0) -> Tuple[bool, str, str]:
    if dataset == "humaneval":
        program = build_humaneval_program(example, text)
        program = (
            program
            + "\n\n"
            + example["test"]
            + f"\n\ncheck({example['entry_point']})\n"
        )
    elif dataset == "mbpp":
        program = build_mbpp_program(example, text)
    else:
        raise ValueError(dataset)
    ok, err = run_python(program, timeout)
    return ok, err, program


# --------------------------------------------------------------------------- #
# numeric / boxed answer scoring
# --------------------------------------------------------------------------- #
def normalize_number(text: Optional[str]) -> Optional[str]:
    if text is None:
        return None
    text = text.strip().replace(",", "").replace("$", "").rstrip(".")
    try:
        value = float(text)
    except (ValueError, OverflowError):
        return None
    if value != value:  # NaN
        return None
    return str(int(value)) if value.is_integer() else format(value, ".12g")


def extract_gold_gsm8k(answer: str) -> Optional[str]:
    match = re.search(r"####\s*\$?\s*(-?[\d,]+(?:\.\d+)?)", answer)
    return normalize_number(match.group(1)) if match else None


def extract_answer_gsm8k(text: str, strict_match: bool = False) -> Optional[str]:
    text = text.strip()
    if strict_match:
        # lm-eval's ``gsm8k`` strict-match filter: stop at the next few-shot
        # boundary (``until: Question:``), ignore "," and "$", take the first
        # ``#### <number>``.
        text = text.split("Question:")[0]
        text = text.replace(",", "").replace("$", "")
        match = re.search(r"####\s*(-?[0-9.]+)", text)
        return normalize_number(match.group(1)) if match else None
    boxed = re.findall(r"\\boxed\s*\{([^{}]*)\}", text)
    if boxed:
        numbers = re.findall(r"(?<![\w.])-?\$?\s*[\d,]+(?:\.\d+)?", boxed[-1])
        if numbers:
            value = normalize_number(numbers[-1])
            if value is not None:
                return value
    matches = re.findall(r"####\s*\$?\s*(-?[\d,]+(?:\.\d+)?)", text)
    if matches:
        return normalize_number(matches[-1])
    patterns = [
        r"(?:final\s+answer|answer)\s*(?:is|:|=)\s*"
        r"\$?\s*(-?[\d,]+(?:\.\d+)?)",
        r"(?:最终答案|答案)\s*[：:=]?\s*\$?\s*(-?[\d,]+(?:\.\d+)?)",
    ]
    for pattern in patterns:
        found = re.findall(pattern, text, flags=re.IGNORECASE)
        if found:
            value = normalize_number(found[-1])
            if value is not None:
                return value
    numbers = re.findall(r"(?<![\w.])-?\$?\s*[\d,]+(?:\.\d+)?", text)
    return normalize_number(numbers[-1]) if numbers else None


def _boxed(text: str) -> Optional[str]:
    starts = [m.end() for m in re.finditer(r"\\boxed\s*\{", text)]
    for start in reversed(starts):
        depth = 1
        i = start
        while i < len(text) and depth:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        if depth == 0:
            return text[start : i - 1]
    return None


def math_normalize(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    s = value.strip().replace("$", "")
    s = re.sub(r"\\text\s*\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\s*\{([^{}]*)\}", r"\1", s)
    s = s.replace("\\left", "").replace("\\right", "")
    s = re.sub(r"\\[!;,]", "", s)
    s = re.sub(r"\\[dt]frac", r"\\frac", s)
    s = re.sub(r"\s+", "", s)
    s = s.replace("{,}", ",")
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    for _ in range(6):
        updated = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"\1/\2", s)
        if updated == s:
            break
        s = updated
    s = s.replace("\\%", "").replace("%", "")
    s = s.replace("\\cdot", "*").replace("\\times", "*")
    s = s.rstrip(".")
    wrapper = re.fullmatch(r"\\(?:boxed|text|mathrm)\s*\{(.*)\}", s)
    if wrapper:
        s = wrapper.group(1)
    s = s.strip()
    try:
        number = float(s)
        return str(int(number)) if number.is_integer() else format(number, ".12g")
    except (ValueError, OverflowError):
        pass
    if "=" in s:
        tail = s.split("=")[-1].strip()
        if tail and tail != s:
            return math_normalize(tail)
    return s


def extract_answer_math(text: str) -> Optional[str]:
    boxed = _boxed(text)
    if boxed is not None:
        return math_normalize(boxed)
    patterns = [
        r"(?:final\s+answer|answer)\s*(?:is|:|=)\s*([^\n]+)",
        r"(?:最终答案|答案)\s*[：:=]\s*([^\n]+)",
    ]
    for pattern in patterns:
        matches = re.findall(pattern, text, flags=re.IGNORECASE)
        if matches:
            return math_normalize(matches[-1])
    for line in reversed(text.strip().splitlines()):
        if re.search(r"\d", line):
            return math_normalize(line)
    return None


def extract_gold_math(example: Dict[str, Any]) -> Optional[str]:
    return math_normalize(example.get("answer"))


def score_answer(
    dataset: str,
    example: Dict[str, Any],
    text: str,
    strict_match: bool = False,
):
    if dataset == "gsm8k":
        gold = extract_gold_gsm8k(example["answer"])
        pred = extract_answer_gsm8k(text, strict_match=strict_match)
    elif dataset == "math":
        gold = extract_gold_math(example)
        pred = extract_answer_math(text)
    else:
        raise ValueError(dataset)
    return pred is not None and pred == gold, pred, gold
