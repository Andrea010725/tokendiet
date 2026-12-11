# Token-Diet (`tokendiet`)

> **A zero-dependency MCP & CLI toolkit for selective context distillation and three-layer numerical verification in Python / ML repositories.**

Pure Python 3.9+ standard library (`numpy` optional, only needed for `.npz`/`.npy` profiling and built-in numerical checks). Zero LLM calls inside the tool. Zero edits to your coding agent's system prompt.

> **Read the honest benchmark verdict first:** Static file compression ratios (`-88%` to `-92%`) compare against reading entire files raw — not against a frontier agent using `grep`/`rg` and targeted reads. In our paired A/B evaluation ([full results below](#paired-ab-evaluation-honest-results)), forcing `inspect`/`zoom` across multi-file repos **increased** uncached input tokens (`+62.7%` overall) vs. native search, while selective use **won on messy tabular data (`-14.9%` ref cost, `-33.2%` latency) and long training logs (`-8.2%` ref cost)**. Use `tokendiet` **selectively** where raw artifacts are noisy (logs, dirty CSVs, `.npz` arrays, human-pasted tracebacks) and where three-layer numerical receipts add auditability — not as a mandatory replacement for native code search.

---

## 30-Second Setup (MCP Server)

Install the package:

```bash
pip install -e .
# Optional: enable .npz profiling and built-in numpy gate primitives
pip install -e ".[numeric]"
```

Add `tokendiet` to your Claude Code / Cursor / Codex / Antigravity MCP configuration:

```json
{
  "mcpServers": {
    "tokendiet": {
      "command": "python3",
      "args": ["-m", "tokendiet", "mcp"]
    }
  }
}
```

Exposes four deterministic tools over stdio JSON-RPC 2.0:

| Tool | Purpose | Best Used When |
| :--- | :--- | :--- |
| `tokendiet_inspect` | Unsupervised log template clustering, CSV/JSON/NPZ schema & anomaly profiling, or Python L1 contract skeletons (`glob` supported; binary weights `.pt`/`.safetensors`/`.ckpt` skipped automatically). | Inspecting multi-thousand-line training logs, dirty CSVs, `.npz` arrays, or unfamiliar directories before pasting raw dumps. |
| `tokendiet_zoom` | Expand a single Python function/class (`file.py:symbol`) or line range (`file.py:40-80`), with optional `with_deps=true` to bundle 1-hop local import signatures in one call. | Reading a specific target symbol and its immediate helper contracts without loading a large module. |
| `tokendiet_run_cmd` | Execute tests or scripts (`pytest`, `unittest`, etc.) and return distilled output with `±6`-line crash context pinned around failing user code. | Running verbose test suites or long-running scripts where tracebacks get buried in stdout. |
| `tokendiet_gate` | Run a three-layer `.gate.py` verification suite and return a structured Evidence Receipt (`ACCEPT`, `FAIL`, or `INSUFFICIENT_EVIDENCE`). | Auditing scientific/ML code where standard tests can vacuously pass broken math. |

---

## CLI Quickstart

```bash
# 1. Collapse a 412-line noisy training log (zero hardcoded keywords)
tokendiet inspect examples/sample_train.log

# 2. Get an L1 contract skeleton of a Python package (signatures + docstrings + 1-hop local deps)
tokendiet inspect tokendiet/ --glob "*.py"

# 3. Expand a single function on demand (optionally with 1-hop local dependency signatures)
tokendiet zoom tokendiet/gate.py:check_gradcheck --with-deps

# 4. Run tests with distilled output and +-6 line crash pinning
tokendiet run-cmd -- python3 -m unittest discover -s tests -q

# 5. Run a three-layer numerical verification gate
tokendiet gate examples/focal_loss.gate.py
```

---

## Core Capabilities

### 1. Deterministic Context Distillation (Zero LLM Calls)

Static size reductions measured directly on files in this repository (comparing full raw file reads against `tokendiet` output):

| Command | Raw Full Read | Distilled Output | Static Reduction | Preserved Signal |
| :--- | :---: | :---: | :---: | :--- |
| `tokendiet inspect examples/sample_train.log` | 8,592 est. tok | **716 est. tok** | **-91.7%** | Run 1/2 restart boundaries, `val_loss=NaN` / `grad_norm=142.8` divergence, tail |
| `tokendiet inspect tokendiet/` | 18,378 est. tok | **2,214 est. tok** | **-88.0%** | Full signatures, docstrings, and 1-hop local import map across 6 files |
| `tokendiet zoom tokendiet/gate.py:check_gradcheck` | 5,884 est. tok | **445 est. tok** | **-92.4%** | Exact target function with line numbers |

Compact outputs below threshold pass through untouched so short commands and small files incur zero overhead.

### 2. Three-Layer Numerical Verification (`tokendiet gate`)

Standard unit tests report binary pass/fail, which allows incomplete suites to silently pass broken math. `tokendiet gate` organizes verification into three orthogonal layers and outputs a **three-valued decision**:

1. **`@contract`** — Signatures, shapes/dtypes, boundary and extreme-value stability (e.g., logits at `±1e4`, saturated targets at fractional `gamma = 0.5`).
2. **`@self_consistency`** — Internal mathematical invariants (`check_gradcheck`, permutation invariance, conservation laws, idempotence).
3. **`@definition_anchor`** — Independent semantic grounding (degenerate special-case limit, analytical closed-form point, or naive reference).

Decisions:
- `ACCEPT` (exit `0`): zero failures and every required layer has at least one passing check.
- `FAIL` (exit `1`): at least one check failed, with `±6`-line crash context pinned to user code.
- `INSUFFICIENT_EVIDENCE` (exit `2`): zero failures, but one or more required layers are missing (including untagged scripts that exit `0`).

Example receipt on `examples/focal_loss.gate.py`:

```text
=== EVIDENCE RECEIPT (focal_loss.gate.py) ===
Mode: structured_gate | Elapsed: 272.7 ms
  [1] Contract         PASS (1)   (test_shapes_extreme_and_saturated_logits: finite on extreme & saturated logits for gamma in (0, 0.5, 1, 2))
  [2] Self-Consistent  PASS (1)   (test_finite_difference_gradient: max_err=1.65e-10)
  [3] Def-Anchor       PASS (1)   (test_degenerate_gamma_zero_and_analytical_point: gamma0_ce_err=2.78e-17, uniform_err=0.00e+00)
Decision: ACCEPT
Reason  : All required evidence layers (contract, self_consistency, definition_anchor) passed.
```

---

## Paired A/B Evaluation (Honest Results)

Rather than publishing only static character-compression ratios, we ran controlled paired A/B sessions on a **frontier coding agent** (fresh isolated sessions per arm, identical frozen acceptance tests, exact deduplicated provider token and prompt-cache counts). Reference USD costs below use standard list API rates for comparison and are not billed invoices.

### Experiment 1: Context Distillation A/B (6 Context-Heavy Python/ML Tasks)

Tasks: `D1` (6,200-row messy CSV), `D2` (6-key `.npz` with NaN/Inf/extremes), `L1` (3,032-line training log), `L2` (2,470-line parametrized `pytest` log), `M1` (16-file Python repo), `M2` (19-file Python repo).
Arms: **Raw** (native search/read/shell, freely allowed to use `rg`/`head`) vs. **Token-Diet (Strict Adoption)** (must use `inspect` before raw context, `zoom` for code localization, and `run-cmd` for verification).

| Task | Pass (Raw / TD) | Calls (Raw / TD) | Uncached Input (Raw / TD) | Ref Cost USD (Raw / TD) | Wall-Clock s (Raw / TD) | Outcome |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `D1` (6,200-row dirty CSV) | 1/1 · 1/1 | 4 / **3** | 2,154 / **1,785** (-17.1%) | \$0.0781 / **\$0.0665** (-14.9%) | 111.8s / **74.7s** (-33.2%) | **TD wins** (cost, tokens, latency) |
| `D2` (6-key NPZ) | 1/1 · 1/1 | 3 / 3 | **1,570** / 1,887 (+20.2%) | **\$0.0585** / \$0.0643 (+9.9%) | 136.9s / 136.6s (-0.2%) | Slight Raw win |
| `L1` (3,032-line train log) | 1/1 · 1/1 | 4 / **3** | **2,506** / 2,835 (+13.1%) | \$0.0845 / **\$0.0776** (-8.2%) | **80.2s** / 93.7s (+16.8%) | **TD wins ref cost** (fewer calls) |
| `L2` (2,470-line pytest log) | 1/1 · 1/1 | 3 / 3 | **2,364** / 3,828 (+61.9%) | **\$0.0680** / \$0.0828 (+21.9%) | 124.7s / **101.2s** (-18.9%) | Faster, higher uncached input |
| `M1` (16-file Python repo) | 1/1 · 1/1 | 4 / 4 | **3,549** / 8,092 (+128.0%) | **\$0.0967** / \$0.1391 (+43.8%) | **137.6s** / 141.1s (+2.6%) | **Native search wins** |
| `M2` (19-file Python repo) | 1/1 · 1/1 | 4 / 4 | **2,328** / 5,119 (+119.9%) | **\$0.0764** / \$0.1040 (+36.2%) | 142.6s / 142.3s (-0.2%) | **Native search wins** |
| **Total (Strict 6×2)** | **6/6 · 6/6** | 22 / **20** | **14,471** / 23,546 (**+62.7%**) | **\$0.4622** / \$0.5343 (**+15.6%**) | 733.8s / **689.6s** (**-6.0%**) | **Selective use only** |

**Key takeaways from Experiment 1:**
1. **Why forced repo skeletons lost on `M1`/`M2`:** A frontier agent using native `rg`/`grep` pulls only the ~20 lines around a matching symbol (~2K–3.5K uncached tokens), whereas forcing `inspect` across 16–19 files emits every module's L1 skeleton upfront plus `zoom` bodies afterward (`+120%` uncached input).
2. **Where `inspect` actually helped:** On messy structured data (`D1`, 6,200-row CSV: **-14.9%** ref cost, **-33.2%** latency) and long logs (`L1`: **-8.2%** ref cost, 3 vs. 4 calls), where upfront schema/template distillation eliminates exploratory shell turns.
3. **Prompt-cache confounding warning:** In an earlier policy-only run, `L1 Raw` hit a cold server-side prompt cache on call 1 (`cached=0` vs. `cached=25,344` for TD), creating an illusory **-61.6%** uncached token drop across the suite. A warm-cache repeat on `L1` showed identical uncached input (`2,345` vs. `2,345`, `0.0%`). Always control for server-side cache state when benchmarking agent tools.

### Experiment 2: Three-Layer Numerical Verification (5 Scientific Tasks)

Tasks: Multiclass Focal Loss, Masked Scaled Dot-Product Attention, Welford/Chan Streaming Merge, Tie-Aware Average Precision, and RK4 ODE Integration.

| Evaluation | Basic Unit Tests | Three-Layer Checks (`tokendiet gate`) | Identical Checks (Untagged Script) |
| :--- | :---: | :---: | :---: |
| **2A: Buggy implementation rejection** (5 tasks × 2 bugs: vacuous + subtle) | 5 / 10 | **10 / 10** | **10 / 10** |
| **2A: Reference implementations accepted** | 5 / 5 | **5 / 5** | `INSUFFICIENT_EVIDENCE` (untagged) |
| **2B: Frontier agent live bug repair** (5 tasks, verified under full final checks) | 5 / 5 (Raw arm) | 5 / 5 (TD arm) | — |

**Key takeaways from Experiment 2:**
- Organizing checks into **Contract + Self-Consistency + Definition Anchor** doubled bug detection from **5/10 → 10/10** (and independently uncovered a `NaN` gradient edge case at saturated logits with `gamma = 0.5`, now covered in `examples/focal_loss.gate.py`).
- Running the exact same checks in a plain script achieves the same 10/10 recall; `tokendiet gate` does not magically invent math checks — its value is enforcing explicit layer coverage and surfacing `INSUFFICIENT_EVIDENCE` (exit `2`) whenever a layer such as `@definition_anchor` is missing.
- On well-specified repair tasks (2B), the frontier agent achieved **5/5** on both arms, so `gate` is positioned as an optional verification & audit receipt layer rather than a mandatory prerequisite.

### Experiment 3: Clarification Rules A/B (Why Preflight Prompts Were Cut)

Across **40 isolated single-task decision sessions** (7 public ambiguous + 3 synthetic missing-contract positives + 10 clear-contract controls):
- **Raw frontier agent:** `10/10` key blocker hits, `0/10` false interrupts on clear tasks (`7/7` on the public-only subset).
- **With clarification rules:** `10/10` key blocker hits, `0/10` false interrupts (`7/7` on the public-only subset).

Because frontier models already stop on genuine blocking ambiguity without nagging on clear specs, `tokendiet` intentionally omits mandatory preflight clarification gates and uncalibrated heuristic risk routers.

---

## Repository Layout

```text
tokendiet/
  __init__.py    # Public Python API & version
  __main__.py    # `python3 -m tokendiet` entry point
  distill.py     # Log clustering, CSV/JSON/NPZ profiling, Python L1/L2 zoom, crash pinning
  gate.py        # Three-layer decorators, numerical checks, isolated runner, EvidenceReceipt
  mcp_server.py  # Pure-stdlib JSON-RPC 2.0 stdio MCP server (4 tools)
  cli.py         # CLI wrapper: inspect | zoom | run-cmd | gate | mcp
examples/
  focal_loss.py
  focal_loss.gate.py
  sample_train.log
docs/
  index.html     # Standalone interactive explorer, 3-layer gate simulator, & paired A/B summary
tests/
  test_tokendiet.py
```

---

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

## License

MIT — see [LICENSE](LICENSE).
