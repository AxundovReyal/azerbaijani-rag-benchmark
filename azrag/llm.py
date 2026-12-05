"""Thin wrapper around Hugging Face chat LLMs with batched generation.

All instructions are sent as a single user message (some chat templates, e.g. Gemma's,
do not accept a system role), so every model sees exactly the same prompt.
Model ids starting with ``dummy:`` return deterministic fake outputs for offline tests.
"""
from __future__ import annotations

import gc
import logging
import time

log = logging.getLogger(__name__)


class ChatLLM:
    def __init__(self, model_id: str, load_in_4bit: bool = False, max_new_tokens: int = 64,
                 batch_size: int = 8):
        self.model_id, self.max_new_tokens, self.batch_size = model_id, max_new_tokens, batch_size
        self.dummy = model_id.startswith("dummy:")
        self.tokens_generated, self.seconds = 0, 0.0
        if self.dummy:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        kw = {"device_map": "auto"}
        if "gemma" in model_id.lower():
            kw["attn_implementation"] = "eager"  # recommended for Gemma 2 (logit soft-capping)
        if load_in_4bit:
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=torch.float16)
        else:
            kw["dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kw).eval()
        log.info("Loaded %s (%s)", model_id, "4-bit" if load_in_4bit else kw["dtype"])

    def _dummy(self, prompt: str) -> str:
        if "JSON" in prompt:  # question generation
            text = prompt.rsplit("MƏTN:", 1)[-1].split()
            word = next((w for w in text if len(w) > 4 and w.isalpha()), text[0])
            return '{"question": "Mətndə hansı uzun söz keçir?", "answer": "%s"}' % word
        if "QİYMƏTLƏNDİRMƏ" in prompt:  # judge
            return "1"
        if "KONTEKST:" in prompt:
            ctx = prompt.split("KONTEKST:", 1)[1].split("SUAL:", 1)[0].split()
            return " ".join(ctx[1:4])
        return "Bilmirəm"

    def generate(self, prompts: list[str]) -> list[str]:
        t0 = time.time()
        if self.dummy:
            outs = [self._dummy(p) for p in prompts]
            self.seconds += time.time() - t0
            return outs
        outs = []
        for i in range(0, len(prompts), self.batch_size):
            batch = [self.tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                                  add_generation_prompt=True)
                     for p in prompts[i:i + self.batch_size]]
            enc = self.tok(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
            with self.torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                          pad_token_id=self.tok.pad_token_id)
            new = gen[:, enc["input_ids"].shape[1]:]
            self.tokens_generated += int((new != self.tok.pad_token_id).sum())
            outs += [o.strip() for o in self.tok.batch_decode(new, skip_special_tokens=True)]
            log.info("  %s: %d/%d", self.model_id.split("/")[-1], min(i + self.batch_size, len(prompts)), len(prompts))
        self.seconds += time.time() - t0
        return outs

    def unload(self):
        if self.dummy:
            return
        del self.model
        gc.collect()
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()
