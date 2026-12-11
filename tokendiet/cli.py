"""Command-line interface: `tokendiet inspect | zoom | run-cmd | gate | init-gate | hook-gate | mcp`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from tokendiet import __version__
from tokendiet.distill import distill_stream, distill_workspace, run_and_distill, zoom_target
from tokendiet.gate import GateDecision, find_sibling_gate, run_gate, scaffold_gate
from tokendiet.mcp_server import serve_stdio


def _cmd_inspect(args: argparse.Namespace) -> int:
    if args.path == "-":
        raw = sys.stdin.read()
        res = distill_stream(raw, name="stdin")
    else:
        target = Path(args.path)
        if not target.exists():
            print(f"Error: path not found: {target}", file=sys.stderr)
            return 1
        res = distill_workspace(
            target,
            max_files=args.max_files,
            pattern=args.glob or None,
            respect_gitignore=not args.no_gitignore,
        )
    if args.json:
        print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
        return 0
    print(res.format_header("inspect"))
    print(res.text)
    return 0


def _cmd_zoom(args: argparse.Namespace) -> int:
    raw = args.target
    symbol: Optional[str] = args.symbol or None
    if ":" in raw and not Path(raw).exists():
        file_part, sym_part = raw.rsplit(":", 1)
        target = Path(file_part)
        symbol = symbol or sym_part
    else:
        target = Path(raw)
    if not target.exists():
        print(f"Error: file not found: {target}", file=sys.stderr)
        return 1
    try:
        res = zoom_target(target, symbol=symbol, context_lines=args.context, with_deps=args.with_deps)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
        return 0
    print(res.format_header("zoom"))
    print(res.text)
    return 0


def _cmd_run_cmd(args: argparse.Namespace) -> int:
    cmd = list(args.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("Error: provide a command after `run-cmd -- <cmd...>`", file=sys.stderr)
        return 2
    cwd = Path(args.cwd) if args.cwd else None
    code, res = run_and_distill(cmd, cwd=cwd, timeout=args.timeout)
    if args.json:
        print(json.dumps({"exit_code": code, **res.to_dict()}, indent=2, ensure_ascii=False))
        return code
    print(res.format_header(f"run-cmd exit={code}"))
    print(res.text)
    return code


def _cmd_gate(args: argparse.Namespace) -> int:
    gate_path = Path(args.gate_file)
    cwd = Path(args.cwd) if args.cwd else None
    receipt = run_gate(gate_path, cwd=cwd, timeout=args.timeout)
    if args.json:
        print(json.dumps(receipt.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(receipt.render())
    if receipt.decision == GateDecision.ACCEPT:
        return 0
    if receipt.decision == GateDecision.INSUFFICIENT_EVIDENCE:
        return 2
    return 1


def _cmd_init_gate(args: argparse.Namespace) -> int:
    target = Path(args.target)
    if not target.exists() or not target.is_file():
        print(f"Error: Python file not found: {target}", file=sys.stderr)
        return 1
    out_path = Path(args.output) if args.output else None
    try:
        template = scaffold_gate(target, output_file=out_path)
    except SyntaxError as exc:
        print(f"Error: failed to parse {target}: {exc}", file=sys.stderr)
        return 1
    if out_path is not None:
        if out_path.exists() and not args.force:
            print(f"Error: {out_path} already exists (pass --force to overwrite)", file=sys.stderr)
            return 1
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(template, encoding="utf-8")
        print(f"Wrote three-layer gate scaffold to {out_path}")
        return 0
    print(template, end="")
    return 0


def _extract_hook_file_path(raw_stdin: str) -> Optional[Path]:
    """Extract edited file path from an agent PostToolUse hook JSON payload."""
    text = raw_stdin.strip()
    if not text:
        return None
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    tool_in = payload.get("tool_input") if isinstance(payload.get("tool_input"), dict) else {}
    for key in ("file_path", "path", "TargetFile", "Path"):
        val = tool_in.get(key) or payload.get(key)
        if isinstance(val, str) and val.strip():
            return Path(val.strip())
    return None


def _cmd_hook_gate(args: argparse.Namespace) -> int:
    """Zero-token PostToolUse hook: auto-run sibling `.gate.py` if present, silent no-op otherwise."""
    edited: Optional[Path] = Path(args.path) if args.path else None
    if edited is None and not sys.stdin.isatty():
        edited = _extract_hook_file_path(sys.stdin.read())
    if edited is None:
        return 0

    gate_path = find_sibling_gate(edited)
    if gate_path is None:
        return 0

    receipt = run_gate(gate_path, timeout=args.timeout)
    if receipt.decision == GateDecision.ACCEPT:
        print(f"[tokendiet hook-gate] ACCEPT ({gate_path.name}, {receipt.duration_ms:.0f} ms)")
        return 0
    # Exit code 2 signals blocking feedback to agent hook runners (Claude Code / Codex / Antigravity)
    print(receipt.render(), file=sys.stderr)
    return 2


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="tokendiet",
        description="Zero-dependency context distillation and 3-layer numerical verification for Python & ML repos.",
    )
    p.add_argument("--version", action="version", version=f"tokendiet {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser(
        "inspect",
        help="Distill a log, CSV, JSON, NPZ, Python file (L1 skeleton), directory, or stdin (`-`).",
    )
    p_ins.add_argument("path", help="File, directory, or `-` to read from stdin.")
    p_ins.add_argument("--glob", default="", help="Optional glob filter for directories (e.g. '*.py').")
    p_ins.add_argument("--max-files", type=int, default=25, help="Max files when scanning a directory (default 25).")
    p_ins.add_argument("--no-gitignore", action="store_true", help="Do not skip entries listed in root .gitignore.")
    p_ins.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    p_ins.set_defaults(func=_cmd_inspect)

    p_zoom = sub.add_parser(
        "zoom",
        help="Expand a single function/class or line range (file.py:symbol or file.py:10-40).",
    )
    p_zoom.add_argument("target", help="Target path or shorthand `file.py:symbol` / `file.py:start-end`.")
    p_zoom.add_argument("--symbol", default="", help="Optional symbol name or `start-end` line range.")
    p_zoom.add_argument("--context", type=int, default=2, help="Extra context lines around the target (default 2).")
    p_zoom.add_argument("--with-deps", action="store_true", help="Append L1 skeletons of 1-hop local imports.")
    p_zoom.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    p_zoom.set_defaults(func=_cmd_zoom)

    p_run = sub.add_parser(
        "run-cmd",
        help="Execute a command and return distilled output with +-6 line crash context.",
    )
    p_run.add_argument("--cwd", default="", help="Working directory.")
    p_run.add_argument("--timeout", type=int, default=30, help="Command timeout in seconds (default 30).")
    p_run.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    p_run.add_argument("command", nargs=argparse.REMAINDER, help="Command to execute (use `-- <cmd>`).")
    p_run.set_defaults(func=_cmd_run_cmd)

    p_gate = sub.add_parser(
        "gate",
        help="Run a three-layer .gate.py file (or audit an untagged test script) -> ACCEPT / FAIL / INSUFFICIENT_EVIDENCE.",
    )
    p_gate.add_argument("gate_file", help="Path to .gate.py or verification script.")
    p_gate.add_argument("--cwd", default="", help="Working directory.")
    p_gate.add_argument("--timeout", type=int, default=25, help="Timeout in seconds (default 25).")
    p_gate.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    p_gate.set_defaults(func=_cmd_gate)

    p_init = sub.add_parser(
        "init-gate",
        help="Scaffold a three-layer .gate.py template from a Python module's public functions.",
    )
    p_init.add_argument("target", help="Target Python module (e.g. src/loss.py).")
    p_init.add_argument("-o", "--output", default="", help="Write scaffold to this file instead of stdout.")
    p_init.add_argument("--force", action="store_true", help="Overwrite existing output file.")
    p_init.set_defaults(func=_cmd_init_gate)

    p_hook = sub.add_parser(
        "hook-gate",
        help="Agent PostToolUse hook: auto-run matching `.gate.py` if present (silent no-op otherwise; exit 2 on FAIL).",
    )
    p_hook.add_argument("path", nargs="?", default="", help="Optional edited file path (reads hook JSON from stdin if omitted).")
    p_hook.add_argument("--timeout", type=int, default=25, help="Gate timeout in seconds (default 25).")
    p_hook.set_defaults(func=_cmd_hook_gate)

    p_mcp = sub.add_parser("mcp", help="Start the pure-stdlib stdio MCP server.")
    p_mcp.set_defaults(func=lambda _args: serve_stdio())

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
