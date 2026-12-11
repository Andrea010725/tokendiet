# Token-Diet (`tokendiet`)

[![CI](https://github.com/Andrea010725/tokendiet/actions/workflows/ci.yml/badge.svg)](https://github.com/Andrea010725/tokendiet/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-3776AB.svg)](https://www.python.org/downloads/)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-stdlib%20only-34d399.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Zero-dependency MCP & CLI context distillation and three-layer numerical verification for AI coding agents on Python and ML repositories.**

*Pure Python 3.9+ standard library (`numpy` optional for `.npz` profiling & numeric checks). Zero LLM calls inside the tool. Zero edits to your agent's system prompt.*

```text
# 1. Collapse 412 lines of repetitive training logs into 716 est. tokens (-91.7%, zero keywords)
$ cat examples/sample_train.log | tokendiet inspect -
[inspect: 8,592 -> 716 est. tokens (-91.7%)]
LOG stdin: 412 lines -> 10 distinct templates (unsupervised clustering)
  dominant_patterns (collapsed): [x370 | L4..L411] [STEP] ...
  anomaly_lines (2 matches):
    L135: ... [EVAL] run=1 epoch=12 val_loss=NaN grad_norm=142.800 ckpt=ckpt_r1_e12.pt
    L136: ... [WARNING] Divergence detected (val_loss=NaN, grad_norm=142.8); restarting with lr=1e-4

# 2. Catch silent false-passing math tests with three-layer Evidence Receipts
$ tokendiet gate examples/focal_loss.gate.py
  [1] Contract         PASS (1)   (finite on extreme & saturated logits for gamma in (0, 0.5, 1, 2))
  [2] Self-Consistent  PASS (1)   (max_err=1.65e-10)
  [3] Def-Anchor       PASS (1)   (gamma0_ce_err=2.78e-17, uniform_err=0.00e+00)
Decision: ACCEPT
```

---

## 30-Second Setup (Zero-Clone `uvx` MCP)

### Claude Code (1-line CLI)

```bash
claude mcp add tokendiet -e PYTHONUNBUFFERED=1 -- \
  uvx --from git+https://github.com/Andrea010725/tokendiet tokendiet mcp
```

### Cursor / Codex / Antigravity (`mcp.json`)

```json
{
  "mcpServers": {
    "tokendiet": {
      "command": "uvx",
      "args": ["--from", "git+https://github.com/Andrea010725/tokendiet", "tokendiet", "mcp"],
      "env": {
        "PYTHONUNBUFFERED": "1"
      }
    }
  }
}
```

<details>
<summary>Or install locally with pip (including optional NumPy numeric checks)</summary>

```bash
pip install "git+https://github.com/Andrea010725/tokendiet#egg=tokendiet[numeric]"
# Then configure MCP with: "command": "python3", "args": ["-m", "tokendiet", "mcp"]
```

</details>

### Recommended `CLAUDE.md` / `AGENTS.md` Routing Snippet

Based on our paired A/B benchmarks below, **selective use beats blanket enforcement**. Drop these 6 lines into your project's agent instructions so it uses `tokendiet` only where it actually wins:

```markdown
## Tooling (tokendiet)
- Use `tokendiet_inspect` on noisy training/CI logs, large or dirty CSV/TSV/JSONL tables, `.npz`/`.npy` arrays, and unfamiliar Python directories (skips `.gitignore` and `.pt`/`.safetensors` weights automatically).
- Prefer native `rg`/`grep` when searching for a known symbol across a multi-file repo.
- Use `tokendiet_zoom(..., with_deps=true)` when you need a single function plus its 1-hop local helper signatures in one call.
- Use `tokendiet_run_cmd` for verbose test suites (`pytest`/`unittest`) to get `±6`-line crash context.
- Use `tokendiet_gate` for numerical/ML modules that have a `.gate.py` suite.
```

---

## Static `-90%` ≠ Real Agent Savings: Paired A/B Results & Cold-Cache Confounding

Most context-compression tools only report static ratios against reading entire files raw (`-88%` to `-92%`). Real frontier agents do **not** read every file raw — they use `rg`/`grep`, `head`, and server-side prompt caching.

We ran controlled paired A/B sessions on a **frontier coding agent** (fresh isolated sessions per arm, identical frozen acceptance tests, deduplicated provider token & prompt-cache usage). Reference USD costs use standard list API rates for comparison and are not billed invoices.

### Experiment 1: Context Distillation A/B (6 Context-Heavy Python/ML Tasks)

Tasks: `D1` (6,200-row dirty CSV), `D2` (6-key `.npz` with NaN/Inf), `L1` (3,032-line training log), `L2` (2,470-line parametrized `pytest` log), `M1` (16-file Python repo), `M2` (19-file Python repo).
Arms: **Raw** (native search/read/shell) vs. **Token-Diet (Strict Adoption)** (forced `inspect` before raw reads, `zoom` on code tasks, `run-cmd` for tests).

| Task | Pass (Raw / TD) | Calls (Raw / TD) | Uncached Input (Raw / TD) | Ref Cost USD (Raw / TD) | Wall-Clock (Raw / TD) | Outcome |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `D1` · 6,200-row dirty CSV | 1/1 · 1/1 | 4 / **3** | 2,154 / **1,785** (-17.1%) | \$0.0781 / **\$0.0665** (-14.9%) | 111.8s / **74.7s** (-33.2%) | **TD wins** (cost, tokens, latency) |
| `L1` · 3,032-line train log | 1/1 · 1/1 | 4 / **3** | **2,506** / 2,835 (+13.1%) | \$0.0845 / **\$0.0776** (-8.2%) | **80.2s** / 93.7s (+16.8%) | **TD wins ref cost** (fewer calls) |
| `D2` · 6-key NPZ (NaN/Inf) | 1/1 · 1/1 | 3 / 3 | **1,570** / 1,887 (+20.2%) | **\$0.0585** / \$0.0643 (+9.9%) | 136.9s / 136.6s (-0.2%) | Near tie |
| `L2` · 2,470-line pytest log | 1/1 · 1/1 | 3 / 3 | **2,364** / 3,828 (+61.9%) | **\$0.0680** / \$0.0828 (+21.9%) | 124.7s / **101.2s** (-18.9%) | Faster, higher uncached input |
| `M1` · 16-file Python repo | 1/1 · 1/1 | 4 / 4 | **3,549** / 8,092 (+128.0%) | **\$0.0967** / \$0.1391 (+43.8%) | **137.6s** / 141.1s (+2.6%) | **Native `grep` wins** |
| `M2` · 19-file Python repo | 1/1 · 1/1 | 4 / 4 | **2,328** / 5,119 (+119.9%) | **\$0.0764** / \$0.1040 (+36.2%) | 142.6s / 142.3s (-0.2%) | **Native `grep` wins** |
| **Total (Strict 6×2)** | **6/6 · 6/6** | 22 / **20** | **14,471** / 23,546 (**+62.7%**) | **\$0.4622** / \$0.5343 (**+15.6%**) | 733.8s / **689.6s** (**-6.0%**) | **Use selectively** |

**Three lessons that shaped `v0.3.0`:**
1. **Why forced repo skeletons lost on `M1`/`M2`:** Native `rg`/`grep` pulls only ~20 lines around a known symbol (~2K–3.5K uncached tokens), whereas dumping L1 skeletons of 16–19 files plus `zoom` bodies adds `+120%` uncached input. That is why `tokendiet_inspect`'s MCP description explicitly steers agents to use native `grep` for symbol lookups.
2. **Where `inspect` genuinely won:** Messy structured data (`D1`: **-14.9%** ref cost, **-33.2%** latency) and long logs (`L1`: **-8.2%** ref cost, 3 vs. 4 calls), where one distilled pass eliminates exploratory shell turns.
3. **Cold-cache confounding warning:** An earlier run appeared to show **-61.6%** uncached token reduction solely because call 1 of `L1 Raw` hit a cold server-side prompt cache (`cached=0` vs. `25,344`). A warm-cache repeat on `L1` measured identical uncached input (`2,345` vs. `2,345`, `0.0%`).

### Experiment 2 & 3: Three-Layer Numerical Checks & Clarification A/B

| Evaluation | Basic / Raw Arm | Three-Layer / Rules Arm | Key Takeaway |
| :--- | :---: | :---: | :--- |
| **Exp 2A: Buggy numerical impls rejected** (5 ML/scientific tasks × 2 bugs) | 5 / 10 | **10 / 10** *(plain script w/ same checks: 10/10)* | Designing checks across all 3 layers doubled bug detection; `gate` enforces explicit coverage & flags `INSUFFICIENT_EVIDENCE` when a layer is missing. |
| **Exp 2B: Frontier agent live bug repair** (5 tasks, full final checks) | 5 / 5 | 5 / 5 | Frontier models fix well-specified math bugs either way; `gate` is an optional verification & audit receipt layer, not a forced ceremony. |
| **Exp 3: Ambiguity clarification** (40 isolated sessions: 10 ambiguous + 10 clear) | **10/10** hits, **0/10** false interrupts | **10/10** hits, **0/10** false interrupts | Exact tie (`7/7` on public-only subset). We removed mandatory preflight prompts & heuristic risk routers from `v0.3.0`. |

---

## CLI Quickstart & Piping

```bash
# Pipe any noisy training log or pytest stream directly via stdin
cat examples/sample_train.log | tokendiet inspect -
python3 -m unittest discover -s tests -v 2>&1 | tokendiet inspect -

# Inspect a directory (.gitignore-aware, skips .pt/.safetensors/.ckpt weights)
tokendiet inspect tokendiet/ --glob "*.py"

# Decorator-aware single-function zoom + 1-hop local deps in one call
tokendiet zoom tokendiet/gate.py:check_gradcheck --with-deps

# Execute a command with distilled output and +-6 line crash context
tokendiet run-cmd -- python3 -m unittest discover -s tests -q

# Scaffold a 3-layer gate from any Python module in 1 second (zero LLM calls)
tokendiet init-gate examples/focal_loss.py -o /tmp/focal_loss.gate.py

# Run runnable 3-layer numerical verification gates
tokendiet gate examples/focal_loss.gate.py
tokendiet gate examples/masked_attention.gate.py
```

---

## Three-Layer Numerical Verification (`tokendiet gate`)

Standard unit tests return binary pass/fail, letting incomplete suites silently pass broken math. `tokendiet gate` requires orthogonal evidence across three layers and returns a **three-valued decision**:

1. **`@contract`** — Signatures, shapes/dtypes, extreme-value and boundary stability (e.g., `±1e4` logits, saturated targets at `gamma = 0.5`, all-masked attention rows).
2. **`@self_consistency`** — Internal mathematical invariants (`check_gradcheck`, permutation invariance, simplex/conservation laws, idempotence).
3. **`@definition_anchor`** — Independent semantic grounding (degenerate limit, analytical closed form, or naive reference).

Decisions:
- `ACCEPT` (exit `0`): zero failures and every required layer has at least one passing check.
- `FAIL` (exit `1`): at least one check failed, returning `±6`-line crash context pinned to user code.
- `INSUFFICIENT_EVIDENCE` (exit `2`): zero failures, but one or more required layers are missing (including plain untagged scripts that exit `0`).

| Example Gate | Bugs Caught Beyond Basic Tests |
| :--- | :--- |
| [`examples/focal_loss.gate.py`](examples/focal_loss.gate.py) | Vacuous `loss=0, grad=0` (passes `gradcheck`!), plain cross-entropy ignoring `gamma`, and `0**(-0.5) * 0 = NaN` saturated-logit gradient at `gamma=0.5`. |
| [`examples/masked_attention.gate.py`](examples/masked_attention.gate.py) | Missing `1/sqrt(d_k)` scaling, softmax overflow at `±1e3`, `NaN` on all-masked rows, and inverted mask polarity. |

---

## Repository Layout

```text
tokendiet/
  __init__.py      # Public Python API & version
  __main__.py      # `python3 -m tokendiet` entry point
  distill.py       # Log clustering, stdin stream, CSV/JSON/NPZ profiling, .gitignore-aware L1/L2 zoom, crash pinning
  gate.py          # Three-layer decorators, numerical checks, isolated runner, EvidenceReceipt, init-gate scaffold
  mcp_server.py    # Pure-stdlib JSON-RPC 2.0 stdio MCP server (4 tools)
  cli.py           # CLI: inspect | zoom | run-cmd | gate | init-gate | mcp
examples/
  focal_loss.py & focal_loss.gate.py
  masked_attention.py & masked_attention.gate.py
  sample_train.log
docs/
  index.html       # Standalone interactive explorer, 3-layer gate simulator & paired A/B table
tests/
  test_tokendiet.py
```

---

## Running Tests

```bash
# Pure stdlib (no numpy required; numpy-only checks auto-skip)
python3 -m unittest discover -s tests -v
```

See [CHANGELOG.md](CHANGELOG.md) for release notes. Licensed under [MIT](LICENSE).
