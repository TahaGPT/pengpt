# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

PenGPT is a small transformer that emits pen strokes one token at a time. The same code trained on different data gives two
models: handwriting (`--model hand`, told the bytes of the text plus a writer vector) and drawing (`--model sketch`, told a SigLIP 2
vector of a label, caption or picture plus a source vector). The paper lives in `paper/`; `README.md` is the main user-facing doc.

## Commands

Run everything from the repo root (`pyproject.toml` puts `.` on the pytest path; paper scripts also assume the root).

```bash
pip install -e ".[dev]"                     # extras: photo, words, interp, eval, wandb
pytest tests/                               # unit tests
pytest tests/test_tokink.py -k merges       # one file / one test
pytest web/test_web.py                      # browser pen vs numpy pen; skipped without `node`

python pengpt.py train --profile m5                     # --profile (machine) x --model (hand|sketch) picks a recipe in utils.py
python pengpt.py train --preset mix --steps 1000        # or name a preset directly; any explicit flag overrides it
python pengpt.py sample --checkpoint out/cursive/best.pt --greedy --text "The quick brown fox"
python pengpt.py check --dataset data/mine.hand.parquet # other subcommands: rank, unseen, look, tokens, lengths
python -m tools.pack --checkpoint out/mix8/best.pt --out hand.npz --bits 8

python inference/pen.py write "text" --writer sam       # numpy-only inference on packed .npz models
python inference/pen.py draw "a rabbit|a castle" --n 4

paper/render.sh                             # build paper/pengpt.pdf from checked-in files (needs tectonic)
python paper/tables.py                      # regenerate tables from paper/results
```

Weights (`hand.npz`, `sketch.npz`, `*.pt`) download from the GitHub release `models-2026-11-16`; training data under `data/` is not
released and is gitignored (except `data/sketch_tokens.json`). Checkpoints, `.npz`, `.png`/`.svg` outside `static/` and
`paper/figures/`, and `out/` are gitignored.

## Architecture

**`pengpt.py` is the whole training stack in one file**: configs (`DataConfig`, `ModelConfig`, `TrainConfig`, exposed as CLI flags
via `add_config_args`), the tokenizer, datasets and augmentation, `PenTransformer`, the Muon + AdamW optimizers, checkpointing,
sampling, evaluation and the CLI (`main`). `utils.py` holds only recipes: `PRESETS` and the per-machine profile table.

**Tokenizer (ScribeTokens).** Points snap to a grid; motion becomes a walk of eight compass directions plus `DOWN`/`UP`; BPE merges
runs (`ScribeTokenizer`, `learn_merges`; `Tokink` wraps the reference library's merge files). Handwriting: 512 merges on a 0.02 grid,
learned per run and stored in the checkpoint. Drawings: 1,024 shared merges on a 0.0125 grid in `data/sketch_tokens.json`. Decoding
turns each stroke's walk back into a smooth curve (`_smooth_strokes`).

**Three implementations of the same decoder must stay in agreement**:
1. `pengpt.py` (PyTorch, training and reference sampling),
2. `inference/pen.py` (numpy, reads packed `.npz`; **imports nothing from the rest of the repo** so packed models keep working as
   training code changes — keep it self-contained),
3. `web/index.html` + `web/matvec.wat` (plain JS + a tiny WASM kernel, no build step, no server).

Tests check token-for-token parity: `tests/test_inference.py` compares `pen.py` greedy output against `PenTransformer`, and
`web/test_web.py` runs the browser code under node against `pen.py`. A change to tokenization, smoothing, pen-position features,
rotary encodings or sampling usually has to be made in all three. `tests/fixtures/tiny.model.*` is a small packed model used by these.

**Packing.** `tools/pack.py` quantizes each matrix to 3–8 bits, allotting bits by a squared-gradient sensitivity on held-out data
until the average hits `--bits`.

**Data format.** `strokes.py` defines the Parquet layout (one word/drawing per row, a `label`, five list columns of quantized
strokes); `save_strokes` writes it. Handwriting files must share one frame (y down, baseline at 0, x-height 0.123, ~0.01 point
spacing) and training refuses files that fail `check`. `--dataset "a.hand.parquet:3,b.hand.parquet"` pools files with weights.
`vectors.py` reads precomputed SigLIP 2 vectors for drawings and encodes typed prompts (needs torch + transformers).

**Photo-to-hand** (`inference/hand.py`, `inference/tracing.py`): boxes words in a photo, has Claude or Gemini read them
(`Transcriber` in `tracing.py`; `--reader auto|claude|gemini`, keys `ANTHROPIC_API_KEY` / `GEMINI_API_KEY`, models overridable with
`CLAUDE_MODEL` / `GEMINI_MODEL`), traces them with InkSight (weights download into `inksight/`), and fits one writer vector with the model frozen.

**Baselines for ablations:** `graves.py` (Graves-style LSTM) and `polar.py` (Cursive Transformer's polar tokenizer), selectable as
presets `graves` and `polar`. `tools/ablate.py`, `transfer.py`, `legible.py`, `guidance.py`, `captions.py` produce the paper's
measurements; `paper/README.md` maps every table and figure to the script and inputs that make it.

**Metrics.** Each run writes `best.pt`, `last.pt`, `metrics.jsonl` and progress sheets to `out/<name>/`. Compare runs by
`word score` (nats per base pen move, tokenizer-independent), not raw loss; `text rank` measures prompt-following (1 is perfect).

## Conventions

- Commit messages are full declarative sentences describing what the change does to the output (e.g. "The writing is drawn 30%
  slower again: a passage's ink now takes about 1.4 seconds to appear"), not imperative one-liners.
- Docs and the README are written in plain, concrete prose with measured numbers; keep that register when editing them.
- When README or paper numbers change, the figures and tables they come from are regenerated by script, not edited by hand
  (except where `paper/README.md` says a table is written by hand).
