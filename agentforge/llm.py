"""Chat model backends: Ollama (teacher), Hugging Face transformers (students / fair-latency teacher), Mock (tests)."""
from __future__ import annotations

import time
from dataclasses import dataclass


@dataclass
class Generation:
    text: str
    latency_s: float
    prompt_tokens: int = 0
    completion_tokens: int = 0


class ChatLLM:
    name: str = "llm"

    def chat(self, messages: list[dict], temperature: float | None = None) -> Generation:
        raise NotImplementedError


class OllamaLLM(ChatLLM):
    def __init__(self, name: str, host: str = "http://localhost:11434", temperature: float = 0.0,
                 num_ctx: int = 8192, max_new_tokens: int = 512, **_):
        import requests  # noqa: F401  (fail early if missing)
        self.name, self.host = name, host.rstrip("/")
        self.temperature, self.num_ctx, self.max_new_tokens = temperature, num_ctx, max_new_tokens

    def chat(self, messages, temperature=None):
        import requests
        t0 = time.perf_counter()
        r = requests.post(f"{self.host}/api/chat", timeout=600, json={
            "model": self.name, "messages": messages, "stream": False,
            "options": {"temperature": self.temperature if temperature is None else temperature,
                        "num_ctx": self.num_ctx, "num_predict": self.max_new_tokens},
        })
        r.raise_for_status()
        d = r.json()
        return Generation(d["message"]["content"], time.perf_counter() - t0,
                          d.get("prompt_eval_count", 0), d.get("eval_count", 0))


class HFLLM(ChatLLM):
    def __init__(self, name: str, adapter: str | None = None, load_in_4bit: bool = True,
                 temperature: float = 0.0, max_new_tokens: int = 512, **_):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.name = name + (f"+{adapter}" if adapter else "")
        self.temperature, self.max_new_tokens = temperature, max_new_tokens
        self.tok = AutoTokenizer.from_pretrained(name)
        kw = {"device_map": "auto", "dtype": torch.bfloat16}
        if load_in_4bit:
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16)
        self.model = AutoModelForCausalLM.from_pretrained(name, **kw)
        if adapter:
            from peft import PeftModel
            from agentforge.config import resolve
            self.model = PeftModel.from_pretrained(self.model, str(resolve(adapter)))
        self.model.eval()

    def chat(self, messages, temperature=None):
        import torch
        temp = self.temperature if temperature is None else temperature
        ids = self.tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                           return_dict=True).to(self.model.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=self.max_new_tokens, do_sample=temp > 0,
                                      temperature=temp if temp > 0 else None, top_p=0.95 if temp > 0 else None,
                                      pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        n_in = ids["input_ids"].shape[1]
        new = out[0, n_in:]
        return Generation(self.tok.decode(new, skip_special_tokens=True), time.perf_counter() - t0, n_in, len(new))


class MockLLM(ChatLLM):
    """Replays scripted replies (for tests and offline demos)."""

    def __init__(self, replies: list[str], name: str = "mock"):
        self.replies, self.name, self.i = list(replies), name, 0

    def chat(self, messages, temperature=None):
        text = self.replies[min(self.i, len(self.replies) - 1)]
        self.i += 1
        return Generation(text, 0.0, sum(len(m["content"]) for m in messages) // 4, len(text) // 4)


def make_llm(model_cfg: dict) -> ChatLLM:
    cfg = dict(model_cfg)
    backend = cfg.pop("backend")
    if backend == "ollama":
        return OllamaLLM(**cfg)
    if backend == "hf":
        return HFLLM(**cfg)
    raise ValueError(f"unknown backend {backend}")
