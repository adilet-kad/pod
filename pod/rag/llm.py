"""vLLM engine for generation and judging, and the prompt templates."""

from __future__ import annotations

import math
import time

import numpy as np

GEN_SYSTEM = (
    "You answer questions using the provided passages. Reply with a short phrase only "
    "(at most 10 words), no explanation. If the passages do not contain the answer, "
    "reply exactly: unanswerable"
)
JUDGE_SYSTEM = (
    "You are a strict grader. Given a question, passages and a proposed answer, decide whether "
    "the proposed answer is correct and supported by the passages. Reply with exactly one word: Yes or No."
)


def format_passages(passages: list[str], max_chars: int = 1200) -> str:
    return "\n\n".join(f"[{i + 1}] {p[:max_chars]}" for i, p in enumerate(passages))


def gen_messages(question: str, passages: list[str]):
    return [
        {"role": "system", "content": GEN_SYSTEM},
        {"role": "user", "content": f"Passages:\n{format_passages(passages)}\n\nQuestion: {question}\nAnswer:"},
    ]


def judge_messages(question: str, passages: list[str], answer: str):
    return [
        {"role": "system", "content": JUDGE_SYSTEM},
        {
            "role": "user",
            "content": (
                f"Passages:\n{format_passages(passages)}\n\nQuestion: {question}\n"
                f"Proposed answer: {answer}\n\nIs the proposed answer correct and "
                f"supported by the passages? Answer Yes or No."
            ),
        },
    ]


class VLLMEngine:
    def __init__(
        self,
        model: str,
        gpu_memory_utilization: float = 0.5,
        max_model_len: int = 4096,
        dtype: str = "bfloat16",
        seed: int = 0,
    ):
        from transformers import AutoTokenizer
        from vllm import LLM

        self.model = model
        self.tok = AutoTokenizer.from_pretrained(model)
        self.llm = LLM(
            model=model,
            dtype=dtype,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            enable_prefix_caching=True,
            seed=seed,
            trust_remote_code=True,
        )
        # single-token ids of yes / no variants
        self.yes_ids, self.no_ids = set(), set()
        for s in ["Yes", " Yes", "yes", " yes", "YES"]:
            ids = self.tok.encode(s, add_special_tokens=False)
            if len(ids) == 1:
                self.yes_ids.add(ids[0])
        for s in ["No", " No", "no", " no", "NO"]:
            ids = self.tok.encode(s, add_special_tokens=False)
            if len(ids) == 1:
                self.no_ids.add(ids[0])

    def render(self, messages, add_generation_prompt=True) -> str:
        # enable_thinking=False turns off the reasoning preamble of Qwen3-style templates; other templates ignore it
        return self.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_generation_prompt, enable_thinking=False
        )

    def n_tokens(self, text: str) -> int:
        return len(self.tok.encode(text, add_special_tokens=False))

    def generate(self, prompts: list[str], max_tokens=32, logprobs=20, n=1, temperature=0.0, top_p=1.0, batch_size=256):
        """Returns list (per prompt) of list (per sample) of dicts with text, token
        logprobs, per-token entropies; and the wall-clock seconds of the pass."""
        from vllm import SamplingParams

        sp = SamplingParams(
            n=n,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            logprobs=logprobs if n == 1 else None,
            seed=0 if n > 1 else None,
        )
        self.llm.generate(prompts[:8], sp, use_tqdm=False)  # untimed warm-up
        results, t_total = [], 0.0
        for i in range(0, len(prompts), batch_size):
            chunk = prompts[i : i + batch_size]
            t0 = time.perf_counter()
            outs = self.llm.generate(chunk, sp, use_tqdm=False)
            t_total += time.perf_counter() - t0
            for o in outs:
                samples = []
                for c in o.outputs:
                    rec = {"text": c.text.strip(), "n_out": len(c.token_ids)}
                    if c.logprobs is not None:
                        lps, ents, first_p = [], [], None
                        for pos, (tid, d) in enumerate(zip(c.token_ids, c.logprobs)):
                            chosen = d.get(tid)
                            lp = chosen.logprob if chosen is not None else min(v.logprob for v in d.values())
                            lps.append(lp)
                            arr = np.array([v.logprob for v in d.values()], dtype=float)
                            p = np.exp(arr - arr.max())
                            p /= p.sum()
                            ents.append(float(-(p * np.log(p + 1e-12)).sum()))
                            if pos == 0:
                                first_p = math.exp(lp)
                        rec.update({"logprobs": lps, "entropies": ents, "first_p": first_p})
                    samples.append(rec)
                results.append(samples)
            print(f"   generated {min(i + batch_size, len(prompts))}/{len(prompts)}  ({t_total:.0f}s)", flush=True)
        return results, t_total

    def judge(self, prompts: list[str], batch_size=256):
        """P(Yes) from the first output token's Yes/No logit mass."""
        from vllm import SamplingParams

        sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
        self.llm.generate(prompts[:8], sp, use_tqdm=False)  # untimed warm-up
        p_yes, t_total, n_missing = [], 0.0, 0
        for i in range(0, len(prompts), batch_size):
            chunk = prompts[i : i + batch_size]
            t0 = time.perf_counter()
            outs = self.llm.generate(chunk, sp, use_tqdm=False)
            t_total += time.perf_counter() - t0
            for o in outs:
                d = o.outputs[0].logprobs[0] if o.outputs[0].logprobs else {}
                py = sum(math.exp(v.logprob) for t, v in d.items() if t in self.yes_ids)
                pn = sum(math.exp(v.logprob) for t, v in d.items() if t in self.no_ids)
                if py + pn < 1e-6:
                    n_missing += 1
                    # fall back to decoded text
                    txt = o.outputs[0].text.strip().lower()
                    py, pn = (1.0, 0.0) if txt.startswith("yes") else (0.0, 1.0)
                p_yes.append(py / (py + pn + 1e-12))
            print(f"   judged {min(i + batch_size, len(prompts))}/{len(prompts)}  ({t_total:.0f}s)", flush=True)
        if n_missing:
            print(f"   note: {n_missing} prompts had no Yes/No mass in top-20; used decoded text")
        if n_missing > 0.1 * len(prompts):
            raise RuntimeError(
                f"{n_missing}/{len(prompts)} judge prompts produced no Yes/No token first: the chat template probably "
                "adds a reasoning preamble; pick a model with an instruct template or disable thinking in render()"
            )
        return np.array(p_yes), t_total
