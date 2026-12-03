"""Phase 2 of the fine-tuning: the student learns the teacher's right conversations (LoRA, merged at the end).

    uv sync --extra train
    uv run torchrun --nproc_per_node 4 -m scripts.finetune --traces traces.parquet --out models/my-agent

The conversations of `scripts/teacher_traces.py` whose DP equals the PMSI DP of the stay are kept (`--keep all`: every
conversation ending with an answer), at most `--per-stay` per stay. One training example is one assistant turn
(a tool call or the final answer) with the conversation before it as context, rendered by the student's own chat
template with the agent's tools declared, thinking off: what the student sees at inference. Turns refused by the
harness are never targets. Recipe of the released agent: LoRA rank 32 on all projections, one epoch, learning rate
1e-4.

The student is by default the released agent (it continues from its weights). The output folder is a complete
model for `scripts/predict.py --model`: merged weights (bf16), tokenizer, procedure.md and resources/ of the agent.
"""

import argparse
import inspect
import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agent.agent import TOOL_NAMES  # noqa: E402
from agent.distill import load_convs, model_procedure, resolve_model, select_traces, turn_examples  # noqa: E402
from agent.tools import TOOLS  # noqa: E402


class TurnSet(Dataset):
    def __init__(self, convs, tok, maxlen):
        tools = [TOOLS[x] for x in TOOL_NAMES]  # same tools, same order as at inference
        self.ex = [e for c in convs for e in turn_examples(tok, c, tools, maxlen)]

    def __len__(self):
        return len(self.ex)

    def __getitem__(self, i):
        ids, n = self.ex[i]
        return {"input_ids": ids, "n": n}


def collate(batch):
    assert len(batch) == 1, "one example per batch (use gradient accumulation)"
    ids, n = batch[0]["input_ids"], batch[0]["n"]
    labels = [-100] * (len(ids) - n) + ids[-n:]
    return {"input_ids": torch.tensor([ids]), "labels": torch.tensor([labels])}


def make_trainer_class():
    from transformers import Trainer

    class TailTrainer(Trainer):
        """The target turn is always at the end of an example: logits are computed for it only, not for the whole
        sequence (a 16k-token example would need ~10 GB of logits). Loss = mean over the target tokens."""

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs.pop("labels")
            n = int((labels != -100).sum())
            out = model(**inputs, logits_to_keep=n + 1)
            logits = out.logits[:, :n, :].float()
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                                     labels[:, -n:].reshape(-1))
            return (loss, out) if return_outputs else loss

    return TailTrainer


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--traces", required=True, nargs="+", type=Path, help="parquets of scripts/teacher_traces.py")
    ap.add_argument("--out", required=True, type=Path, help="folder of the fine-tuned model")
    ap.add_argument("--student", default="models/cu2-icd10-dp-agent",
                    help="model to fine-tune (local dir or repo id); default: the released agent")
    ap.add_argument("--agent", default="models/cu2-icd10-dp-agent",
                    help="the released agent: its procedure.md and resources/ are copied into the output")
    ap.add_argument("--keep", choices=["correct", "all"], default="correct",
                    help="correct: only conversations whose DP equals primary_diag (and DR equals related_diag if "
                         "given); all: every conversation ending with an answer")
    ap.add_argument("--per-stay", type=int, default=1, help="kept conversations per stay at most")
    ap.add_argument("--exclude-ids", type=Path, help="text file of stay ids never trained on (one per line)")
    ap.add_argument("--n-dev", type=int, default=50, help="conversations held out for the evaluation loss")
    ap.add_argument("--maxlen", type=int, default=16384, help="tokens per example at most (longer ones dropped)")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--accum", type=int, default=8, help="gradient accumulation (examples per step and GPU)")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, set_seed

    set_seed(a.seed)
    df = pd.concat([pd.read_parquet(f) for f in a.traces], ignore_index=True)
    exclude = set(a.exclude_ids.read_text(encoding="utf-8").split()) if a.exclude_ids else None
    kept = select_traces(df, a.keep, a.per_stay, a.seed, exclude)
    convs = load_convs(kept)
    print(f"conversations: {len(df)} -> {len(kept)} kept ({a.keep}, {kept['id'].nunique()} stays) -> "
          f"{len(convs)} ending with an answer", flush=True)
    if len(convs) <= a.n_dev:
        raise SystemExit(f"too few conversations to learn from ({len(convs)}), see --keep / --repeat of phase 1")

    student, agent = resolve_model(a.student), resolve_model(a.agent)
    tok = AutoTokenizer.from_pretrained(student)
    dev, train = TurnSet(convs[: a.n_dev], tok, a.maxlen), TurnSet(convs[a.n_dev:], tok, a.maxlen)
    print(f"training examples (assistant turns): train {len(train)} | dev {len(dev)}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(student, dtype=torch.bfloat16, attn_implementation="sdpa")
    model.config.use_cache = False
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    accepted = set(inspect.signature(TrainingArguments.__init__).parameters)
    kw = dict(
        output_dir=str(a.out / "checkpoints"), seed=a.seed, num_train_epochs=a.epochs,
        per_device_train_batch_size=1, per_device_eval_batch_size=1, gradient_accumulation_steps=a.accum,
        learning_rate=a.lr, lr_scheduler_type="cosine", bf16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, ddp_find_unused_parameters=False,
        logging_steps=10, eval_strategy="steps", eval_steps=100, prediction_loss_only=True,
        save_strategy="no", report_to=[], remove_unused_columns=False, dataloader_num_workers=2)
    if not len(dev):  # every held-out conversation too long: no evaluation loss
        kw["eval_strategy"], dev = "no", None
    kw.update({"warmup_ratio": 0.03} if "warmup_ratio" in accepted else {"warmup_steps": 0.03})
    args = TrainingArguments(**{k: v for k, v in kw.items() if k in accepted})
    trainer = make_trainer_class()(model=model, args=args, train_dataset=train, eval_dataset=dev,
                                   data_collator=collate)
    trainer.train()
    if args.process_index != 0:
        return
    merged = trainer.model.merge_and_unload()
    merged.save_pretrained(a.out, safe_serialization=True)
    tok.save_pretrained(a.out)
    shutil.copy(model_procedure(agent), a.out / "procedure.md")
    if (agent / "resources").is_dir():
        shutil.copytree(agent / "resources", a.out / "resources", dirs_exist_ok=True)
    shutil.rmtree(a.out / "checkpoints", ignore_errors=True)
    (a.out / "finetune.json").write_text(json.dumps({
        **{k: str(v) for k, v in vars(a).items()}, "conversations": len(convs), "stays": int(kept["id"].nunique()),
        "train_examples": len(train), "dev_examples": len(dev)}, indent=2), encoding="utf-8")
    print(f"-> {a.out} (use it with scripts/predict.py --model {a.out})", flush=True)


if __name__ == "__main__":
    main()
