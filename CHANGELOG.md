# Changelog

All notable changes to `tokendiet` are documented here.

## [0.3.0] - 2026-12-11

### Added
- Zero-dependency Python CLI (`tokendiet inspect | zoom | run-cmd | gate | init-gate | hook-gate | mcp`) and universal Agent Skill (`skills/tokendiet/SKILL.md`, compatible with `npx skills add`).
- Zero-token `PostToolUse` auto-gate hook (`tokendiet hook-gate`, `hooks/hooks.json`, and `.claude-plugin/plugin.json`) that silently no-ops on regular files and blocks with `±6`-line crash context when a sibling `.gate.py` fails or lacks evidence layers.
- Optional pure-stdlib stdio MCP server (`tokendiet mcp`) for non-shell/desktop clients exposing `tokendiet_inspect`, `tokendiet_zoom`, `tokendiet_run_cmd`, and `tokendiet_gate`.
- Unsupervised log template clustering, CSV/TSV/JSON/JSONL/NPZ profiling, Python AST L1 contract skeletons, and `±6`-line crash pinning.
- `stdin` stream distillation (`tokendiet inspect -`) for piping training logs or test output directly.
- Root `.gitignore` support and automatic skipping of ML binary weights (`.pt`, `.pth`, `.ckpt`, `.safetensors`, `.onnx`, `.parquet`, `.h5`).
- Decorator-aware `tokendiet zoom` with `--with-deps` (`with_deps=true` in MCP) to bundle 1-hop local import signatures in a single call.
- Three-layer numerical verification gates (`@contract`, `@self_consistency`, `@definition_anchor`) with three-valued receipts (`ACCEPT`, `FAIL`, `INSUFFICIENT_EVIDENCE`) and `tokendiet init-gate` scaffolding.
- Runnable numerical gate examples (`examples/focal_loss.gate.py`, `examples/masked_attention.gate.py`) and paired A/B evaluation findings.
- GitHub Actions CI matrix across Python 3.9–3.12 testing both pure-stdlib and NumPy environments.
