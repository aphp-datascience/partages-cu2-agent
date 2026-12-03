"""Phase 1 of the fine-tuning: a teacher model plays the agent on your stays and every conversation is saved.

    uv run python -m scripts.teacher_traces --data train_stays.csv --out traces.parquet --gpus 2

The teacher (by default Qwen/Qwen3.8-27B, run locally with vLLM: no text leaves your machines) is driven by exactly
the harness of the agent: same system prompt, same coding procedure (the one shipped with the agent), same tools and
checks. Its conversations are then learnt by the student (`scripts/finetune.py`), which keeps only those whose DP
equals the PMSI DP of the stay (`primary_diag`). With `--repeat N` the teacher codes each stay N times (random
sampling): more stays get at least one right conversation.

Input: the stays file of the guidelines (agent/stays.py), with `primary_diag`. Never put the stays of your test set
here. Output (parquet): one row per conversation, with `id`, `primary_diag`, `sample` (the play, 0..N-1), the
teacher's `dp`, `dr`, `justification`, `n_tools`, `forced`, `correct` (dp == primary_diag) and `conv` (JSON).
"""

import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd

# vLLM's FlashInfer sampler is compiled at first use and needs nvcc (the CUDA toolkit): use the PyTorch sampler,
# same sampling. Set VLLM_USE_FLASHINFER_SAMPLER=1 to use FlashInfer.
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agent.acts import load_ccam, with_acts  # noqa: E402
from agent.agent import Settings, run_per_stay  # noqa: E402
from agent.distill import model_procedure, resolve_model  # noqa: E402
from agent.stays import read_stays  # noqa: E402
from agent.tools import Ressources  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--teacher", default="Qwen/Qwen3.8-27B", help="local dir or Hugging Face repo id of the teacher")
    ap.add_argument("--agent", default="models/cu2-icd10-dp-agent",
                    help="the released agent (local dir or repo id): its procedure.md and resources/ are used, so "
                         "that the teacher sees exactly what the student will see")
    ap.add_argument("--data", required=True, type=Path, help="stays file (CSV or parquet) with primary_diag")
    ap.add_argument("--out", required=True, type=Path, help="conversations (parquet)")
    ap.add_argument("--repeat", type=int, default=1, help="plays of the teacher per stay")
    ap.add_argument("--no-acts", action="store_true", help="do not add the CCAM line")
    ap.add_argument("--max-chars", type=int, default=60000, help="characters of the record kept (start)")
    ap.add_argument("--max-turns", type=int, default=12)
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--gpus", type=int, default=1, help="tensor parallel GPUs (27B in bf16: 2 GPUs of 80 GB)")
    ap.add_argument("--quantization", choices=["fp8"], help="teacher weights in FP8 (27B on one GPU of 80 GB)")
    ap.add_argument("--max-active", type=int, help="conversations in flight at most (default: all)")
    a = ap.parse_args()

    df = read_stays(a.data)
    if "primary_diag" not in df or df["primary_diag"].isna().all():
        print("warning: no primary_diag: the conversations cannot be checked (finetune.py --keep all only)",
              flush=True)
    texts = list(df["text"])
    if not a.no_acts:
        ccam = load_ccam()
        texts = [with_acts(t, c, ccam) for t, c in zip(texts, df["procedure"])]
    texts = [t[: a.max_chars] for t in texts]

    agent = resolve_model(a.agent)
    procedure = model_procedure(agent)
    R = Ressources(agent / "resources" / "index", agent / "resources" / "syn_all.parquet")
    teacher = resolve_model(a.teacher)
    print(f"{len(texts)} stays x {a.repeat} plays ; teacher {teacher} ; procedure {procedure}", flush=True)
    from vllm import LLM

    llm = LLM(model=str(teacher), max_model_len=a.max_model_len, gpu_memory_utilization=0.9,
              tensor_parallel_size=a.gpus, enable_prefix_caching=True, seed=0, disable_cascade_attn=True,
              quantization=a.quantization)
    settings = Settings(max_turns=a.max_turns, max_model_len=a.max_model_len, procedure=procedure)
    t0 = time.time()
    res = run_per_stay(llm, texts * a.repeat, R, settings, max_active=a.max_active)

    n = len(df)
    out = pd.DataFrame({
        "id": list(df["id"]) * a.repeat,
        "sample": [k for k in range(a.repeat) for _ in range(n)],
        "dp": [r["dp"] for r in res],
        "dr": [r["dr"] for r in res],
        "justification": [r["justification"] for r in res],
        "n_tools": [r["n_tools"] for r in res],
        "forced": [r["forced"] for r in res],
        "conv": [r["conv"] for r in res],
    })
    for col in ("primary_diag", "related_diag"):
        if col in df:
            out[col] = list(df[col]) * a.repeat
    if "primary_diag" in out:
        out["correct"] = out["dp"].notna() & (out["dp"] == out["primary_diag"])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(a.out, index=False)
    print(f"-> {a.out} ({time.time() - t0:.0f} s) ; no answer {out['dp'].isna().mean():.1%} ; "
          f"tools / stay {out['n_tools'].mean():.1f}", flush=True)
    if "correct" in out:
        print(f"teacher DP = primary_diag: {out['correct'].mean():.1%} of the conversations ; "
              f"{out.groupby('id')['correct'].any().mean():.1%} of the stays have at least one", flush=True)


if __name__ == "__main__":
    main()
