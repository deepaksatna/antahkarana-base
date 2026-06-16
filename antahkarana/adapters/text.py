# Author - Deepak Soni
"""TextAdapter — continual learning on YOUR text data with any HuggingFace causal-LM backbone + LoRA.

You supply (prompt, target) pairs per task; the backbone stays frozen, only a small LoRA trains, and the
Antaḥkaraṇa core keeps it from forgetting earlier tasks. Eval is teacher-forced next-token accuracy on the
targets (swap in your own metric by subclassing eval_task). Needs `pip install antahkarana[text]`.
"""
from __future__ import annotations
import torch
import torch.nn.functional as F
from ..backbone import BackboneAdapter


class TextAdapter(BackboneAdapter):
    def __init__(self, model_name="mistralai/Mistral-7B-v0.1", lora_r=16, device=0, maxlen=512):
        from transformers import AutoTokenizer, AutoModelForCausalLM
        from peft import LoraConfig, get_peft_model
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.tok.pad_token = self.tok.eos_token; self.tok.padding_side = "right"
        m = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, device_map={"": device})
        lc = LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.05, task_type="CAUSAL_LM",
                        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
        self.model = get_peft_model(m, lc); self.dev = device; self.maxlen = maxlen

    def _batch(self, items):
        ids, labs, att = [], [], []
        for it in items:
            p = self.tok(it[0], add_special_tokens=True, truncation=True, max_length=self.maxlen - 64).input_ids
            c = self.tok(" " + it[1], add_special_tokens=False).input_ids[:64] + [self.tok.eos_token_id]
            seq, lab = (p + c)[:self.maxlen], ([-100] * len(p) + c)[:self.maxlen]
            ids.append(seq); labs.append(lab); att.append([1] * len(seq))
        m = max(len(s) for s in ids)
        for i in range(len(ids)):
            pad = m - len(ids[i])
            ids[i] += [self.tok.pad_token_id] * pad; labs[i] += [-100] * pad; att[i] += [0] * pad
        d = self.dev
        return (torch.tensor(ids).to(d), torch.tensor(labs).to(d), torch.tensor(att).to(d))

    def named_trainable(self):
        return [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]

    def train_step(self, batch):
        self.model.train()
        ids, labs, att = self._batch([(it[0], it[1]) for it in batch])
        return self.model(input_ids=ids, attention_mask=att, labels=labs).loss

    @torch.no_grad()
    def eval_task(self, ev):
        self.model.eval(); items = ev["items"][:64]
        ids, labs, att = self._batch(items)
        logits = self.model(input_ids=ids, attention_mask=att).logits
        pred = logits[:, :-1].argmax(-1); tgt = labs[:, 1:]
        mask = tgt != -100
        return float(((pred == tgt) & mask).sum() / mask.sum().clamp(min=1))

    @torch.no_grad()
    def predict_with_confidence(self, inputs):
        self.model.eval(); confs = []
        for p in inputs:
            ids, labs, att = self._batch([(p, "")])
            lp = F.log_softmax(self.model(input_ids=ids, attention_mask=att).logits[0, -1].float(), -1)
            confs.append(float(lp.max()))
        return [""] * len(inputs), confs

    @torch.no_grad()
    def confidence_pairs(self, ev):
        out = []
        for it in ev["items"][:64]:
            ids, labs, att = self._batch([it])
            logits = self.model(input_ids=ids, attention_mask=att).logits
            pred = logits[0, :-1].argmax(-1); tgt = labs[0, 1:]; mask = tgt != -100
            acc = float(((pred == tgt) & mask).sum() / mask.sum().clamp(min=1))
            conf = float(F.log_softmax(logits[0, -1].float(), -1).max())
            out.append((acc, conf))
        return out

    @staticmethod
    def make_stream(tasks):
        """tasks: list of (train_pairs, eval_pairs) per task, each a list of (prompt, target) → stream."""
        stream = []
        for t, (tr, ev) in enumerate(tasks):
            stream.append({"name": f"task{t}", "train": [(p, y) for p, y in tr],
                           "eval": {"task": t, "items": [(p, y) for p, y in ev]},
                           "inputs": [p for p, _ in tr[:64]]})
        return stream
