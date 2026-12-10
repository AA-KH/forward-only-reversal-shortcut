"""Shared utilities: data, prompts, tokenization, scoring and greedy decoding.

Conventions used everywhere (training, behavioural evaluation, mechanistic analyses):
  * Every sequence starts with GPT-2's <|endoftext|> token as BOS.
  * A query is  "Fact: {fact}\nQ: {question}\nA:"  and the answer is " {entity}".
  * Demonstrations are complete query+answer blocks separated by a blank line.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "synthrel_v2"

MODELS = {
    "gpt2_small": "openai-community/gpt2",
    "gpt2_medium": "openai-community/gpt2-medium",
    "gpt2_large": "openai-community/gpt2-large",
    "pythia_160m": "EleutherAI/pythia-160m",
    "pythia_410m": "EleutherAI/pythia-410m",
}


def device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_jsonl(name: str) -> list[dict]:
    return [json.loads(l) for l in (DATA / f"{name}.jsonl").read_text().splitlines() if l.strip()]


# ----------------------------------------------------------------------------- prompts

def query(item: dict, direction: str, fact_key: str = "fact", para: bool = False) -> str:
    q = item[f"{direction}_question" + ("_para" if para else "")]
    return f"Fact: {item[fact_key]}\nQ: {q}\nA:"


def answer(item: dict, direction: str) -> str:
    return item[f"{direction}_answer"]


def other(item: dict, direction: str) -> str:
    """The entity of the same fact that is NOT the correct answer."""
    return item["tail"] if direction == "forward" else item["head"]


def demo_block(demo: dict, direction: str, label: str | None = None) -> str:
    return query(demo, direction) + " " + (label if label is not None else answer(demo, direction)) + "\n\n"


@dataclass
class Prompt:
    text: str             # full prompt text (demonstrations + query), no BOS
    target: str           # correct entity
    foil: str             # the other entity of the test fact


# ----------------------------------------------------------------------------- tokenization

class Tok:
    def __init__(self, tokenizer):
        self.t = tokenizer
        self.bos = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
        self.eos = tokenizer.eos_token_id
        self.newline_ids = {i for s, i in tokenizer.get_vocab().items()
                            if tokenizer.convert_tokens_to_string([s]).startswith("\n")}

    def enc(self, s: str) -> list[int]:
        return self.t.encode(s, add_special_tokens=False)

    def prompt_ids(self, text: str) -> list[int]:
        return [self.bos] + self.enc(text)

    def ent_ids(self, ent: str) -> list[int]:
        return self.enc(" " + ent)


def build_sft_example(tok: Tok, item: dict, direction: str, fact_key: str = "fact") -> tuple[list[int], list[int]]:
    """Return (input_ids, labels) with loss on every answer token and on EOS."""
    p = tok.prompt_ids(query(item, direction, fact_key))
    a = tok.ent_ids(answer(item, direction)) + [tok.eos]
    ids = p + a
    labels = [-100] * len(p) + a
    # Joint tokenization must equal piecewise tokenization (no merge across the boundary).
    joint = [tok.bos] + tok.enc(query(item, direction, fact_key) + " " + answer(item, direction)) + [tok.eos]
    assert joint == ids, "prompt/answer boundary merged during tokenization"
    return ids, labels


# ----------------------------------------------------------------------------- scoring

def _pad_right(seqs: list[list[int]], pad: int) -> tuple[torch.Tensor, torch.Tensor]:
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
        mask[i, : len(s)] = 1
    return ids, mask


@torch.no_grad()
def score(model, tok: Tok, prompts: list[Prompt], bs: int = 16, hooks_ctx=None) -> list[dict]:
    """Teacher-forced log-probabilities of the full target and foil entities.

    Returns per prompt: lp_target, lp_foil (summed over entity tokens), margin
    (lp_target - lp_foil), and tf_exact: whether greedy decoding would emit
    exactly the target tokens followed by EOS or a newline-initial token.
    """
    dev = next(model.parameters()).device
    out = []
    for b in range(0, len(prompts), bs):
        batch = prompts[b : b + bs]
        seqs, spans = [], []
        for p in batch:
            pid = tok.prompt_ids(p.text)
            for ent in (p.target, p.foil):
                e = tok.ent_ids(ent)
                seqs.append(pid + e + [tok.eos])
                spans.append((len(pid), len(e)))
        ids, mask = _pad_right(seqs, tok.eos)
        logits = model(input_ids=ids.to(dev), attention_mask=mask.to(dev)).logits.float()
        logp = F.log_softmax(logits, -1)
        for j in range(len(batch)):
            res = {}
            for c, name in enumerate(("target", "foil")):
                r = 2 * j + c
                s, n = spans[r]
                toks = ids[r, s : s + n].to(dev)
                lp = logp[r, s - 1 : s - 1 + n].gather(-1, toks[:, None]).squeeze(-1)
                res[f"lp_{name}"] = lp.sum().item()
                if name == "target":
                    greedy = logits[r, s - 1 : s + n].argmax(-1).tolist()
                    ok = greedy[:n] == toks.tolist()
                    term = greedy[n]
                    res["tf_exact"] = bool(ok and (term == tok.eos or term in tok.newline_ids))
                    res["first_tok_correct"] = greedy[0] == toks[0].item()
            res["margin"] = res["lp_target"] - res["lp_foil"]
            out.append(res)
    return out


@torch.no_grad()
def greedy(model, tok: Tok, texts: list[str], max_new: int = 8, bs: int = 16) -> list[str]:
    """Batched greedy decoding with left padding and explicit position ids.

    Returns the first line of the decoded continuation, stripped (the same
    normalisation as the original evaluation).
    """
    dev = next(model.parameters()).device
    outs = []
    for b in range(0, len(texts), bs):
        seqs = [tok.prompt_ids(t) for t in texts[b : b + bs]]
        L = max(map(len, seqs))
        ids = torch.full((len(seqs), L), tok.eos, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, s in enumerate(seqs):
            ids[i, L - len(s):] = torch.tensor(s)
            mask[i, L - len(s):] = 1
        ids, mask = ids.to(dev), mask.to(dev)
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        res = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=True)
        past = res.past_key_values
        nxt = res.logits[:, -1].argmax(-1)
        gen = [nxt]
        done = nxt == tok.eos
        for _ in range(max_new - 1):
            mask = torch.cat([mask, torch.ones_like(mask[:, :1])], 1)
            pos = pos[:, -1:] + 1
            res = model(input_ids=nxt[:, None], attention_mask=mask, position_ids=pos,
                        past_key_values=past, use_cache=True)
            past = res.past_key_values
            nxt = res.logits[:, -1].argmax(-1)
            gen.append(nxt)
            done |= nxt == tok.eos
            if bool(done.all()):
                break
        gen = torch.stack(gen, 1).tolist()
        for g in gen:
            if tok.eos in g:
                g = g[: g.index(tok.eos)]
            outs.append(tok.t.decode(g).strip().split("\n")[0].strip())
    return outs


@torch.no_grad()
def generate_and_score(model, tok: Tok, prompts: list[Prompt], max_new: int = 8, bs: int = 32, generate: bool = True) -> list[dict]:
    """Greedy decoding + full-entity scoring of target and foil from ONE shared prefill.

    Equivalent to greedy() and score() (checked in tests/test_core.py) but each
    prompt is encoded once; target, foil and greedy continuations reuse the KV
    cache, which is cropped back to the prompt between continuations.
    """
    dev = next(model.parameters()).device
    out = []
    for b in range(0, len(prompts), bs):
        batch = prompts[b : b + bs]
        seqs = [tok.prompt_ids(p.text) for p in batch]
        B, L = len(seqs), max(map(len, seqs))
        ids = torch.full((B, L), tok.eos, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, s in enumerate(seqs):
            ids[i, L - len(s):] = torch.tensor(s)
            mask[i, L - len(s):] = 1
        ids, mask = ids.to(dev), mask.to(dev)
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        res = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=True, logits_to_keep=1)
        past, last = res.past_key_values, res.logits[:, -1].float()
        last_lp = torch.log_softmax(last, -1)
        recs = [dict() for _ in batch]
        # --- teacher-forced continuations for target and foil
        for name in ("target", "foil"):
            ents = [tok.ent_ids(getattr(p, name)) for p in batch]
            n = max(map(len, ents))
            cont = torch.full((B, n), tok.eos, dtype=torch.long)
            cmask = torch.zeros((B, n), dtype=torch.long)
            for i, e in enumerate(ents):
                cont[i, : len(e)] = torch.tensor(e)
                cmask[i, : len(e)] = 1
            cont, cmask = cont.to(dev), cmask.to(dev)
            cpos = pos[:, -1:] + 1 + torch.arange(n, device=dev)[None]
            r = model(input_ids=cont, attention_mask=torch.cat([mask, cmask], 1), position_ids=cpos,
                      past_key_values=past, use_cache=True)
            past.crop(L)
            lg = torch.cat([last[:, None], r.logits.float()], 1)  # predicts e_1..e_n, then terminator
            lp = torch.log_softmax(lg, -1)
            for i, e in enumerate(ents):
                k = len(e)
                et = torch.tensor(e, device=dev)
                recs[i][f"lp_{name}"] = lp[i, :k].gather(-1, et[:, None]).sum().item()
                if name == "target":
                    g = lg[i, : k + 1].argmax(-1).tolist()
                    recs[i]["tf_exact"] = bool(g[:k] == e and (g[k] == tok.eos or g[k] in tok.newline_ids))
                    recs[i]["first_tok_correct"] = g[0] == e[0]
        # --- greedy decoding from the shared prefill
        if not generate:
            for r in recs:
                r["margin"] = r["lp_target"] - r["lp_foil"]
            out += recs
            continue
        nxt = last.argmax(-1)
        gen, done, gmask, gpos = [nxt], nxt == tok.eos, mask, pos[:, -1:]
        for _ in range(max_new - 1):
            gmask = torch.cat([gmask, torch.ones_like(gmask[:, :1])], 1)
            gpos = gpos + 1
            r = model(input_ids=nxt[:, None], attention_mask=gmask, position_ids=gpos, past_key_values=past, use_cache=True)
            nxt = r.logits[:, -1].argmax(-1)
            gen.append(nxt)
            done |= nxt == tok.eos
            if bool(done.all()):
                break
        gen = torch.stack(gen, 1).tolist()
        for i, g in enumerate(gen):
            if tok.eos in g:
                g = g[: g.index(tok.eos)]
            recs[i]["generated"] = tok.t.decode(g).strip().split("\n")[0].strip()
            recs[i]["margin"] = recs[i]["lp_target"] - recs[i]["lp_foil"]
        out += recs
    return out


def load_model(name_or_path: str, dev: str | None = None, dtype=torch.float32):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    hf = MODELS.get(name_or_path, name_or_path)
    tokenizer = AutoTokenizer.from_pretrained(hf)
    model = AutoModelForCausalLM.from_pretrained(hf, dtype=dtype)
    model.to(dev or device()).eval()
    return model, Tok(tokenizer)


def seed_all(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
