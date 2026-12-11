"""Pure-stdlib stdio MCP server for AI coding agents (Claude Code, Cursor, Codex, Antigravity).

Exposes 4 deterministic tools over newline-delimited JSON-RPC 2.0 stdio:
- tokendiet_inspect : Compress noisy logs, CSV/JSON/NPZ schemas, Python L1 skeletons, or directories
- tokendiet_zoom    : Expand a single symbol or line range, optionally with 1-hop local dependency skeletons
- tokendiet_run_cmd : Run a command/test and return distilled output with +-6 line crash context
- tokendiet_gate    : Run a three-layer .gate.py file -> ACCEPT / FAIL / INSUFFICIENT_EVIDENCE
"""

from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from tokendiet import __version__
from tokendiet.distill import distill_workspace, run_and_distill, zoom_target
from tokendiet.gate import run_gate

TOOLS: List[Dict[str, Any]] = [
    {
        "name": "tokendiet_inspect",
        "description": (
            "Deterministically distill noisy training/CI logs (unsupervised template clustering), "
            "large/dirty CSV/TSV/JSONL schemas, binary .npz/.npy arrays, or an unfamiliar Python directory "
            "(respects .gitignore and skips binary weights like .pt/.safetensors). "
            "NOTE: Prefer native grep/rg when searching for a known symbol across a multi-file codebase."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File or directory path to inspect."},
                "glob": {"type": "string", "description": "Optional glob pattern when inspecting a directory (e.g. '*.py')."},
                "max_files": {"type": "integer", "description": "Max files when inspecting a directory (default 25)."},
            },
            "required": ["path"],
        },
    },
    {
        "name": "tokendiet_zoom",
        "description": (
            "Expand a single Python function/class (including decorators, e.g. symbol='MyClass.method') "
            "or line range (e.g. symbol='40-80') without loading the full file. Optionally set with_deps=true "
            "to append 1-hop local dependency skeletons in the same call and avoid extra round-trips."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to target file."},
                "symbol": {"type": "string", "description": "Function/class name, Class.method, or 'start-end' line range."},
                "context_lines": {"type": "integer", "description": "Extra context lines around the target (default 2)."},
                "with_deps": {"type": "boolean", "description": "Also append L1 skeletons of 1-hop local imports (default false)."},
            },
            "required": ["path", "symbol"],
        },
    },
    {
        "name": "tokendiet_run_cmd",
        "description": (
            "Execute a shell/test command (e.g. pytest, unittest, training check) and return distilled "
            "output with +-6 line crash context around failing user code. Compact outputs pass through untouched."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Command string to execute (split via shlex)."},
                "cwd": {"type": "string", "description": "Optional working directory."},
                "timeout": {"type": "integer", "description": "Timeout in seconds (default 30)."},
            },
            "required": ["command"],
        },
    },
    {
        "name": "tokendiet_gate",
        "description": (
            "Execute a three-layer Token-Diet .gate.py verification script (or audit an untagged test script) "
            "and return a structured Evidence Receipt: ACCEPT, FAIL, or INSUFFICIENT_EVIDENCE."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "gate_file": {"type": "string", "description": "Path to .gate.py or verification script."},
                "cwd": {"type": "string", "description": "Optional working directory."},
                "timeout": {"type": "integer", "description": "Timeout in seconds (default 25)."},
            },
            "required": ["gate_file"],
        },
    },
]


def handle_tool_call(name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    if name == "tokendiet_inspect":
        target = Path(arguments["path"])
        if not target.exists():
            return {"content": [{"type": "text", "text": f"Path not found: {target}"}], "isError": True}
        max_files = int(arguments.get("max_files", 25))
        pattern = str(arguments["glob"]) if arguments.get("glob") else None
        res = distill_workspace(target, max_files=max_files, pattern=pattern)
        header = res.format_header("tokendiet_inspect") + "\n\n"
        return {"content": [{"type": "text", "text": header + res.text}], "isError": False}

    if name == "tokendiet_zoom":
        target = Path(arguments["path"])
        if not target.exists():
            return {"content": [{"type": "text", "text": f"Path not found: {target}"}], "isError": True}
        sym = str(arguments["symbol"])
        ctx = int(arguments.get("context_lines", 2))
        with_deps = bool(arguments.get("with_deps", False))
        res = zoom_target(target, symbol=sym, context_lines=ctx, with_deps=with_deps)
        header = res.format_header("tokendiet_zoom") + "\n\n"
        return {"content": [{"type": "text", "text": header + res.text}], "isError": False}

    if name == "tokendiet_run_cmd":
        cmd_str = str(arguments["command"]).strip()
        if not cmd_str:
            return {"content": [{"type": "text", "text": "Empty command"}], "isError": True}
        cwd = Path(arguments["cwd"]) if arguments.get("cwd") else None
        timeout = int(arguments.get("timeout", 30))
        code, res = run_and_distill(shlex.split(cmd_str), cwd=cwd, timeout=timeout)
        header = res.format_header(f"exit={code}") + "\n\n"
        return {"content": [{"type": "text", "text": header + res.text}], "isError": False}

    if name == "tokendiet_gate":
        gate_file = Path(arguments["gate_file"])
        cwd = Path(arguments["cwd"]) if arguments.get("cwd") else None
        timeout = int(arguments.get("timeout", 25))
        receipt = run_gate(gate_file, cwd=cwd, timeout=timeout)
        return {"content": [{"type": "text", "text": receipt.render()}], "isError": False}

    return {"content": [{"type": "text", "text": f"Unknown tool: {name}"}], "isError": True}


def handle_rpc_request(req: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    method = req.get("method", "")
    req_id = req.get("id")
    params = req.get("params") or {}

    if req_id is None and method.startswith("notifications/"):
        return None

    if method == "initialize":
        result = {
            "protocolVersion": "2024-11-05",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "tokendiet", "version": __version__},
        }
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}

    if method == "tools/call":
        tool_name = params.get("name", "")
        tool_args = params.get("arguments") or {}
        try:
            res = handle_tool_call(tool_name, tool_args)
            return {"jsonrpc": "2.0", "id": req_id, "result": res}
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"Tool error ({type(exc).__name__}): {exc}"}],
                    "isError": True,
                },
            }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def serve_stdio() -> int:
    """Run MCP server over stdin/stdout (newline-delimited JSON-RPC 2.0)."""
    for stream in (sys.stdin, sys.stdout):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass

    try:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError as exc:
                err_resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
                sys.stdout.write(json.dumps(err_resp) + "\n")
                sys.stdout.flush()
                continue

            resp = handle_rpc_request(req)
            if resp is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
    except BrokenPipeError:
        return 0
    return 0
