---
name: tokendiet
description: Selective zero-dependency CLI context distillation (noisy training/CI logs, dirty CSV/JSONL, binary .npz/.npy, unfamiliar Python packages) and three-layer numerical verification gates (@contract, @self_consistency, @definition_anchor). Use when inspecting large logs/datasets or verifying numerical/ML Python code; prefer native rg/grep for known symbol lookups in multi-file repos.
---

# Token-Diet (`tokendiet`)

Deterministic, zero-LLM-call Python CLI for distilling noisy artifacts and verifying numerical/ML code without idle MCP schema overhead.

## When to Use `tokendiet`

1. **Noisy training / CI logs** (`> 50` lines) — collapse repetitive step/epoch ticks while keeping structural boundaries and `NaN`/error anomalies:
   ```bash
   tokendiet inspect path/to/train.log
   # Or pipe any command/test output directly:
   python3 train.py 2>&1 | tokendiet inspect -
   ```
2. **Large or dirty tabular / array data** (`.csv`, `.tsv`, `.jsonl`, `.npz`, `.npy`) — get column types, missingness, dirty sample rows, shapes, dtypes, and non-finite counts in one command:
   ```bash
   tokendiet inspect data/ablation.csv
   tokendiet inspect data/tensors.npz
   ```
3. **Unfamiliar Python directory overview** (respects `.gitignore`, skips `.pt`/`.safetensors`/`.ckpt` weights):
   ```bash
   tokendiet inspect src/ --glob "*.py"
   ```
4. **Single function + 1-hop local helper signatures in one call** (decorator-aware):
   ```bash
   tokendiet zoom src/model.py:forward --with-deps
   ```
5. **Verbose test failures** — pin `±6` lines around the failing user frame (compact outputs pass through untouched):
   ```bash
   tokendiet run-cmd -- pytest -q
   ```
6. **Numerical / ML semantic verification** — prevent vacuous or false-passing math tests using three orthogonal layers (`@contract`, `@self_consistency`, `@definition_anchor`):
   ```bash
   tokendiet init-gate src/loss.py -o tests/loss.gate.py
   tokendiet gate tests/loss.gate.py
   ```
   Interpret exit codes strictly:
   - `0` (`ACCEPT`): zero failures and all three layers passed.
   - `1` (`FAIL`): at least one check failed; inspect the `±6`-line crash context.
   - `2` (`INSUFFICIENT_EVIDENCE`): zero failures, but one or more required layers are missing — do not treat as semantically verified.

## When NOT to Use `tokendiet`

- **Searching for a known symbol or small edit across a multi-file repo**: use native `rg`/`grep` and targeted file reads directly. Paired A/B benchmarks show forced L1 directory skeletons increase uncached tokens on multi-file symbol searches compared to `grep`.
- **Short files or compact command output**: read directly; `tokendiet` adds value only when raw output is noisy or numerically subtle.
