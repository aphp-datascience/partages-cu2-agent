"""Fine-tuning the agent on a hospital's own stays, in two phases.

1. `scripts/teacher_traces.py`: a larger local model (the teacher, by default Qwen3.8-27B) plays the agent, with the
   same harness, prompts, tools and checks, on stays whose PMSI DP is known. Each conversation is saved.
2. `scripts/finetune.py`: the conversations whose DP equals the PMSI DP of the stay are kept, and the student (by
   default the released agent) learns them (LoRA, then the adapter is merged into the weights).

Conversations are stored structured (messages, tool calls with their arguments), not as text: the student's own chat
template renders them, so the teacher's tool-call format does not leak into the student.
"""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def resolve_model(name: str) -> Path:
    """A local folder, or a Hugging Face repo id (`org/name` or `org/name@revision`) downloaded once."""
    p = Path(name)
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download

    repo, _, rev = name.partition("@")
    return Path(snapshot_download(repo, revision=rev or None))


def model_procedure(model: Path) -> Path:
    """The coding procedure shipped with a model (the one it was trained with), else the repository's copy."""
    return model / "procedure.md" if (model / "procedure.md").exists() else ROOT / "resources" / "procedure.md"


def select_traces(df: pd.DataFrame, keep: str = "correct", per_stay: int = 1, seed: int = 0,
                  exclude: set[str] | None = None) -> pd.DataFrame:
    """The conversations to learn from.

    keep="correct": only conversations whose DP equals the PMSI DP of the stay (`primary_diag`), and whose DR equals
    the PMSI DR when the file has one (`related_diag`). keep="all": every conversation ending with an answer (the
    teacher's coding replaces the PMSI one). At most `per_stay` conversations per stay; stays in `exclude` never kept.
    """
    ok = df["conv"].notna() & df["dp"].notna()
    if keep == "correct":
        if "primary_diag" not in df or df["primary_diag"].isna().all():
            raise SystemExit("keep=correct needs the PMSI DP of the stays (primary_diag)")
        ok &= df["dp"].astype(str) == df["primary_diag"].astype(str)
        if "related_diag" in df:  # DR known: it must match too (empty = no DR)
            gold_dr = df["related_diag"].fillna("").astype(str)
            ok &= gold_dr.eq("") | df["dr"].fillna("").astype(str).eq(gold_dr)
    if exclude:
        ok &= ~df["id"].astype(str).isin(exclude)
    kept = df[ok].sample(frac=1.0, random_state=seed)
    return kept.groupby("id", sort=False).head(per_stay)


def turn_examples(tok, conv: list[dict], tools: list[dict], maxlen: int) -> list[tuple[list[int], int]]:
    """One example per assistant turn: (token ids, length of the target at the end).

    The prompt is exactly what the student sees at inference (chat template of the conversation so far, tools
    declared, thinking off, generation prompt); the target is that assistant turn (text, tool calls, end of turn).
    Turns the harness refused (followed by a correction message) or with an unreadable tool call stay in the context
    of later turns but are never targets. Examples longer than `maxlen` tokens are dropped.
    """
    out = []
    kw = {"tools": tools, "enable_thinking": False, "tokenize": False}
    for k, m in enumerate(conv):
        if m["role"] != "assistant":
            continue
        refused = k + 1 < len(conv) and conv[k + 1]["role"] == "user"
        bad_call = any(c["function"]["name"] == "invalide" for c in m.get("tool_calls") or [])
        if refused or bad_call:
            continue
        prompt = tok.apply_chat_template(conv[:k], add_generation_prompt=True, **kw)
        full = tok.apply_chat_template(conv[: k + 1], add_generation_prompt=False, **kw)
        if not full.startswith(prompt):  # template quirk: never train on a misaligned target
            continue
        p = tok(prompt, add_special_tokens=False)["input_ids"]
        t = tok(full[len(prompt):].rstrip("\n"), add_special_tokens=False)["input_ids"]
        if len(p) + len(t) <= maxlen:
            out.append((p + t, len(t)))
    return out


def load_convs(df: pd.DataFrame) -> list[list[dict]]:
    """Conversations that end with the model's answer."""
    convs = [json.loads(c) for c in df["conv"]]
    return [c for c in convs if c and c[-1]["role"] == "assistant"]
