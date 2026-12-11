"""Deterministic (zero-LLM-call) context and error distillation for Python & ML repos.

Core primitives:
- Unsupervised log template clustering (collapses repetitive training/CI progress lines)
- Structured CSV / TSV / JSON / JSONL / NPZ / NPY schema and anomaly profiling
- Python AST contract skeletons (signatures, docstrings, 1-hop local imports)
- On-demand symbol/line-range expansion (`zoom_target`), decorator-aware and with optional 1-hop deps
- `.gitignore`-aware workspace scanning that skips binary model weights automatically
- Stdin stream distillation (`tokendiet inspect -`) for piping logs or command output
- Crash-line pinning (+-N lines around failing code) and deterministic error classification
"""

from __future__ import annotations

import ast
import csv
import fnmatch
import hashlib
import json
import math
import re
import subprocess
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

IGNORE_DIRS = {
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "node_modules",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "dist",
    "build",
    ".tox",
    ".eggs",
    "wandb",
    "mlruns",
}

BINARY_EXTS = {
    ".pt",
    ".pth",
    ".ckpt",
    ".safetensors",
    ".onnx",
    ".bin",
    ".pyc",
    ".pyo",
    ".so",
    ".dylib",
    ".dll",
    ".exe",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".ico",
    ".pdf",
    ".zip",
    ".tar",
    ".gz",
    ".bz2",
    ".xz",
    ".whl",
    ".pkl",
    ".pickle",
    ".h5",
    ".hdf5",
    ".parquet",
}

_PRIORITY_BY_EXT: Dict[str, int] = {
    ".py": 0,
    ".log": 1,
    ".out": 1,
    ".csv": 2,
    ".tsv": 2,
    ".json": 2,
    ".jsonl": 2,
    ".npz": 2,
    ".npy": 2,
    ".toml": 3,
    ".yaml": 3,
    ".yml": 3,
    ".md": 4,
}

_RE_UUID = re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
_RE_ISO_TS = re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b")
_RE_TIME = re.compile(r"\b\d{2}:\d{2}:\d{2}(?:\.\d+)?\b")
_RE_HEX = re.compile(r"\b0x[0-9a-fA-F]+\b")
_RE_FLOAT_OR_SCI = re.compile(r"(?<![A-Za-z_])[+-]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?\b")
_RE_INT = re.compile(r"(?<![A-Za-z_])[+-]?\d+\b")
_RE_ANOMALY = re.compile(
    r"\b(?:error|err|exception|traceback|fatal|crit(?:ical)?|warn(?:ing)?|fail(?:ed|ure)?|nan|inf|overflow|diverged|oom|killed|assert(?:ion)?)\b",
    re.IGNORECASE,
)


def estimate_tokens(text: str) -> int:
    """Fast deterministic token count approximation (~4 chars/token)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


@dataclass
class DistillResult:
    text: str
    raw_chars: int
    distilled_chars: int
    raw_tokens_est: int
    distilled_tokens_est: int
    metadata: Dict[str, object] = field(default_factory=dict)

    @property
    def savings_pct(self) -> float:
        if self.raw_tokens_est <= 0:
            return 0.0
        return round(max(0.0, (1.0 - self.distilled_tokens_est / self.raw_tokens_est) * 100.0), 1)

    def format_header(self, label: str) -> str:
        if self.raw_tokens_est > 0 and self.distilled_tokens_est < self.raw_tokens_est:
            return (
                f"[{label}: {self.raw_tokens_est:,} -> {self.distilled_tokens_est:,} est. tokens "
                f"(-{self.savings_pct:.1f}%)]"
            )
        return f"[{label}: {self.distilled_tokens_est:,} est. tokens (passthrough)]"

    def to_dict(self) -> Dict[str, object]:
        return {
            "raw_chars": self.raw_chars,
            "distilled_chars": self.distilled_chars,
            "raw_tokens_est": self.raw_tokens_est,
            "distilled_tokens_est": self.distilled_tokens_est,
            "savings_pct": self.savings_pct,
            "metadata": self.metadata,
            "text": self.text,
        }


def _normalize_log_line(line: str) -> str:
    """Unsupervised log templating: replace timestamps, hashes, and numbers with placeholders."""
    s = _RE_UUID.sub("<UUID>", line.strip())
    s = _RE_ISO_TS.sub("<TS>", s)
    s = _RE_TIME.sub("<TIME>", s)
    s = _RE_HEX.sub("<HEX>", s)
    s = _RE_FLOAT_OR_SCI.sub("<NUM>", s)
    s = _RE_INT.sub("<NUM>", s)
    return re.sub(r"\s+", " ", s)


def distill_log(
    text: str,
    name: str = "log",
    max_templates: int = 8,
    max_rare: int = 8,
    max_anomalies: int = 8,
) -> DistillResult:
    """Distill arbitrary logs via unsupervised template clustering + anomaly & boundary extraction."""
    raw_lines = text.splitlines()
    if len(raw_lines) <= 25 and len(text) <= 2000:
        out = f"LOG {name} ({len(raw_lines)} lines, compact):\n{text.strip()}"
        return DistillResult(
            text=out,
            raw_chars=len(text),
            distilled_chars=len(out),
            raw_tokens_est=estimate_tokens(text),
            distilled_tokens_est=estimate_tokens(out),
            metadata={"lines": len(raw_lines), "templates": len(raw_lines)},
        )

    comments = [ln for ln in raw_lines[:12] if ln.lstrip().startswith("#")]
    clusters: "OrderedDict[str, List[Tuple[int, str]]]" = OrderedDict()
    anomalies: List[Tuple[int, str]] = []

    for idx, ln in enumerate(raw_lines, start=1):
        stripped = ln.strip()
        if not stripped or stripped.startswith("#"):
            continue
        tmpl = _normalize_log_line(stripped)
        clusters.setdefault(tmpl, []).append((idx, stripped))
        if _RE_ANOMALY.search(stripped):
            anomalies.append((idx, stripped))

    sorted_clusters = sorted(clusters.items(), key=lambda kv: (-len(kv[1]), kv[1][0][0]))
    dominant = [(t, occ) for t, occ in sorted_clusters if len(occ) >= 3][:max_templates]
    rare = [(t, occ) for t, occ in clusters.items() if len(occ) < 3]

    parts: List[str] = [
        f"LOG {name}: {len(raw_lines)} lines -> {len(clusters)} distinct templates (unsupervised clustering)"
    ]
    if comments:
        parts.append("  header_comments:")
        for c in comments[:4]:
            parts.append(f"    {c[:180]}")

    if dominant:
        parts.append("  dominant_patterns (collapsed):")
        for _, occ in dominant:
            first_ln, first_txt = occ[0]
            last_ln, last_txt = occ[-1]
            parts.append(f"    [x{len(occ)} | L{first_ln}..L{last_ln}]")
            parts.append(f"      first: {first_txt[:180]}")
            if last_ln != first_ln:
                parts.append(f"      last : {last_txt[:180]}")

    if rare:
        parts.append(f"  rare_or_structural_lines ({len(rare)} templates, showing up to {max_rare}):")
        shown = 0
        for _, occ in rare:
            for lno, txt in occ:
                parts.append(f"    L{lno}: {txt[:180]}")
                shown += 1
                if shown >= max_rare:
                    break
            if shown >= max_rare:
                break

    if anomalies:
        parts.append(f"  anomaly_lines ({len(anomalies)} matches, showing first/last):")
        half = max_anomalies // 2
        pick = anomalies[:half] + (anomalies[-(max_anomalies - half) :] if len(anomalies) > half else [])
        seen_lno = set()
        for lno, txt in pick:
            if lno not in seen_lno:
                seen_lno.add(lno)
                parts.append(f"    L{lno}: {txt[:200]}")

    tail_lines = [
        f"L{len(raw_lines) - 2 + i}: {ln[:180]}"
        for i, ln in enumerate(raw_lines[-3:], start=0)
        if ln.strip()
    ]
    if tail_lines:
        parts.append("  tail:")
        for tl in tail_lines:
            parts.append(f"    {tl}")

    out = "\n".join(parts)
    return DistillResult(
        text=out,
        raw_chars=len(text),
        distilled_chars=len(out),
        raw_tokens_est=estimate_tokens(text),
        distilled_tokens_est=estimate_tokens(out),
        metadata={
            "lines": len(raw_lines),
            "templates": len(clusters),
            "anomalies": len(anomalies),
        },
    )


def distill_stream(text: str, name: str = "stdin") -> DistillResult:
    """Distill piped text from stdin (auto-detecting JSON/JSONL vs tracebacks vs logs)."""
    stripped = text.strip()
    if not stripped:
        out = f"STREAM {name}: (empty)"
        return DistillResult(out, len(text), len(out), 0, estimate_tokens(out))

    # Detect JSON document
    if (stripped.startswith("{") and stripped.endswith("}")) or (stripped.startswith("[") and stripped.endswith("]")):
        try:
            data = json.loads(stripped)
            if len(stripped) > 1200:
                out = f"JSON {name} ({len(stripped)} chars):\n  schema: {_json_shape(data)}"
                return DistillResult(out, len(text), len(out), estimate_tokens(text), estimate_tokens(out))
        except json.JSONDecodeError:
            pass

    # Detect Python traceback stream
    if "Traceback (most recent call last):" in text and len(text.splitlines()) <= 120:
        return distill_error(text)

    return distill_log(text, name=name)


def _is_missing_cell(val: str) -> bool:
    s = val.strip().lower()
    return s in ("", "na", "n/a", "nan", "null", "none", "inf", "-inf")


def distill_csv(path: Path, max_scan_rows: int = 5000) -> DistillResult:
    """Profile CSV/TSV files: schema, inferred column types, missingness, ranges, sample rows."""
    raw = path.read_text(encoding="utf-8", errors="ignore")
    lines = raw.splitlines()
    comments = [ln for ln in lines if ln.lstrip().startswith("#")]
    body_lines = [ln for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]

    if not body_lines:
        out = f"TABLE {path.name}: empty ({len(comments)} comment lines)"
        return DistillResult(out, len(raw), len(out), estimate_tokens(raw), estimate_tokens(out))

    delim = "\t" if path.suffix.lower() == ".tsv" else ","
    rows = list(csv.reader(body_lines, delimiter=delim))
    header = rows[0]
    data_rows = rows[1:]
    n_rows = len(data_rows)
    scanned = data_rows[:max_scan_rows]

    col_stats: List[str] = []
    first_dirty_row: Optional[Tuple[int, List[str]]] = None

    for c_idx, col_name in enumerate(header):
        missing = 0
        nums: List[float] = []
        non_num = 0
        for r_idx, r in enumerate(scanned, start=1):
            val = r[c_idx] if c_idx < len(r) else ""
            if _is_missing_cell(val):
                missing += 1
                if first_dirty_row is None:
                    first_dirty_row = (r_idx, r)
            else:
                try:
                    fv = float(val)
                    if math.isfinite(fv):
                        nums.append(fv)
                    else:
                        missing += 1
                        if first_dirty_row is None:
                            first_dirty_row = (r_idx, r)
                except ValueError:
                    non_num += 1
        if nums and non_num == 0:
            col_stats.append(
                f"{col_name}: float (missing={missing}, min={min(nums):.4g}, max={max(nums):.4g})"
            )
        elif nums and non_num > 0:
            col_stats.append(
                f"{col_name}: mixed(num={len(nums)}, str={non_num}, missing={missing})"
            )
        else:
            col_stats.append(f"{col_name}: str (missing={missing})")

    parts = [
        f"TABLE {path.name}: {n_rows} data rows, {len(header)} cols, {len(comments)} comments"
    ]
    if comments:
        parts.append("  comments: " + " | ".join(c[:120] for c in comments[:3]))
    parts.append("  columns:")
    for cs in col_stats[:20]:
        parts.append(f"    - {cs}")
    if len(col_stats) > 20:
        parts.append(f"    ... (+{len(col_stats) - 20} more columns)")
    parts.append("  sample_rows:")
    for i, r in enumerate(data_rows[:3], start=1):
        parts.append(f"    row[{i}]: {r}")
    if first_dirty_row is not None and first_dirty_row[0] > 3:
        parts.append(f"    dirty_row[{first_dirty_row[0]}]: {first_dirty_row[1]}")
    if n_rows > 3:
        parts.append(f"    row[{n_rows}]: {data_rows[-1]}")

    out = "\n".join(parts)
    return DistillResult(
        text=out,
        raw_chars=len(raw),
        distilled_chars=len(out),
        raw_tokens_est=estimate_tokens(raw),
        distilled_tokens_est=estimate_tokens(out),
        metadata={"rows": n_rows, "cols": len(header)},
    )


def _json_shape(obj: object, depth: int = 0) -> str:
    if depth > 2:
        return type(obj).__name__
    if isinstance(obj, dict):
        keys = list(obj.keys())
        shown = ", ".join(f"{k}: {_json_shape(obj[k], depth + 1)}" for k in keys[:8])
        more = f", ...(+{len(keys) - 8})" if len(keys) > 8 else ""
        return "{" + shown + more + "}"
    if isinstance(obj, list):
        inner = _json_shape(obj[0], depth + 1) if obj else "empty"
        return f"list[{len(obj)} of {inner}]"
    return type(obj).__name__


def distill_json_file(path: Path) -> DistillResult:
    """Profile JSON or JSONL schema without dumping large arrays or records."""
    raw = path.read_text(encoding="utf-8", errors="ignore")
    if len(raw) <= 1200:
        out = f"JSON {path.name} ({len(raw)} chars):\n{raw.strip()}"
        return DistillResult(out, len(raw), len(out), estimate_tokens(raw), estimate_tokens(out))

    parts = [f"JSON {path.name} ({len(raw)} chars):"]
    if path.suffix.lower() == ".jsonl":
        lines = [ln for ln in raw.splitlines() if ln.strip()]
        parts.append(f"  records: {len(lines)}")
        if lines:
            try:
                first_obj = json.loads(lines[0])
                parts.append(f"  schema[0]: {_json_shape(first_obj)}")
            except json.JSONDecodeError:
                parts.append(f"  first_line: {lines[0][:180]}")
    else:
        try:
            data = json.loads(raw)
            parts.append(f"  schema: {_json_shape(data)}")
        except json.JSONDecodeError as exc:
            parts.append(f"  parse_error: {exc}")

    out = "\n".join(parts)
    return DistillResult(out, len(raw), len(out), estimate_tokens(raw), estimate_tokens(out))


def distill_npz(path: Path) -> DistillResult:
    """Profile .npz / .npy binary arrays into compact shape/dtype/non-finite/range summaries."""
    file_size = path.stat().st_size
    try:
        import numpy as np  # type: ignore
    except ImportError:
        out = f"NPZ {path.name}: {file_size:,} bytes (install numpy for array statistics)"
        return DistillResult(out, file_size, len(out), max(1, file_size // 4), estimate_tokens(out))

    parts: List[str] = [f"ARRAY {path.name} ({file_size:,} bytes):"]

    def _fmt_arr(key: str, arr: "np.ndarray") -> str:
        is_float = np.issubdtype(arr.dtype, np.floating)
        if is_float:
            finite_mask = np.isfinite(arr)
            n_bad = int(np.sum(~finite_mask))
            finite = arr[finite_mask]
        else:
            n_bad = 0
            finite = arr.ravel()
        if finite.size > 0 and (is_float or np.issubdtype(arr.dtype, np.integer)):
            stats = f"min={float(np.min(finite)):.4g}, med={float(np.median(finite)):.4g}, max={float(np.max(finite)):.4g}"
        else:
            stats = f"size={arr.size}"
        return f"  {key}: shape={arr.shape}, dtype={arr.dtype}, non_finite={n_bad} ({stats})"

    if path.suffix.lower() == ".npy":
        arr = np.load(path, allow_pickle=False)
        parts.append(_fmt_arr("array", arr))
    else:
        with np.load(path, allow_pickle=False) as data:
            for k in data.files:
                parts.append(_fmt_arr(f"key='{k}'", data[k]))

    out = "\n".join(parts)
    return DistillResult(
        text=out,
        raw_chars=file_size,
        distilled_chars=len(out),
        raw_tokens_est=max(1, file_size // 4),
        distilled_tokens_est=estimate_tokens(out),
        metadata={"bytes": file_size},
    )


def _is_not_implemented_stub(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Raise) and sub.exc is not None:
            exc = sub.exc
            if isinstance(exc, ast.Name) and exc.id == "NotImplementedError":
                return True
            if isinstance(exc, ast.Call) and isinstance(exc.func, ast.Name) and exc.func.id == "NotImplementedError":
                return True
    return False


def _node_start_line(node: ast.AST) -> int:
    """Return the first line of a function/class including any decorators."""
    lineno = getattr(node, "lineno", 1)
    decs = getattr(node, "decorator_list", ())
    if decs:
        return min(lineno, *(getattr(d, "lineno", lineno) for d in decs))
    return lineno


def _format_func_sig(node: ast.AST, include_full_doc: bool = True) -> List[str]:
    assert isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    args = []
    for a in node.args.args:
        ann = f": {ast.unparse(a.annotation)}" if hasattr(ast, "unparse") and a.annotation else ""
        args.append(f"{a.arg}{ann}")
    if node.args.vararg:
        args.append(f"*{node.args.vararg.arg}")
    if node.args.kwarg:
        args.append(f"**{node.args.kwarg.arg}")
    ret = f" -> {ast.unparse(node.returns)}" if hasattr(ast, "unparse") and node.returns else ""
    stub_tag = " [STUB]" if _is_not_implemented_stub(node) else ""
    start_ln = _node_start_line(node)
    header = f"  - def {node.name}({', '.join(args)}){ret} (L{start_ln}-{node.end_lineno}){stub_tag}"
    out = [header]
    doc = ast.get_docstring(node)
    if doc:
        if include_full_doc:
            doc_lines = doc.splitlines()
            for dln in doc_lines[:18]:
                out.append(f"      | {dln}")
            if len(doc_lines) > 18:
                out.append(f"      | ... (+{len(doc_lines) - 18} doc lines)")
        else:
            out.append(f"      | {doc.splitlines()[0][:100]}")
    return out


def _find_local_imports(path: Path, tree: ast.AST) -> List[Path]:
    """Resolve 1-hop local sibling/package Python imports for a target file."""
    parent = path.parent
    found: List[Path] = []
    seen = {path.resolve()}
    for node in ast.walk(tree):
        candidates: List[str] = []
        if isinstance(node, ast.Import):
            candidates.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            candidates.append(node.module)
        for mod in candidates:
            rel_parts = mod.split(".")
            for base in (parent, parent.parent):
                cand_py = (base / Path(*rel_parts)).with_suffix(".py")
                cand_pkg = base / Path(*rel_parts) / "__init__.py"
                for c in (cand_py, cand_pkg):
                    if c.exists() and c.resolve() not in seen:
                        seen.add(c.resolve())
                        found.append(c.resolve())
                        break
    return found


def distill_python(path: Path, inline_max_chars: int = 900, include_full_doc: bool = True) -> DistillResult:
    """Build an L1 contract skeleton: signatures + docstrings + 1-hop local deps, folding bodies.

    Use `zoom_target(path, symbol=...)` to expand a specific function or class body on demand.
    """
    raw = path.read_text(encoding="utf-8", errors="ignore")
    lines = raw.splitlines()
    try:
        tree = ast.parse(raw)
    except SyntaxError as exc:
        out = f"PY {path.name} ({len(lines)} lines) [SyntaxError L{exc.lineno}: {exc.msg}]"
        return DistillResult(out, len(raw), len(out), estimate_tokens(raw), estimate_tokens(out))

    imports: List[str] = []
    defs: List[str] = []
    stubs: List[str] = []
    symbols: List[str] = []

    for node in tree.body:
        if isinstance(node, ast.Import):
            imports.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            imports.append(f"{mod}({','.join(a.name for a in node.names[:4])})")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            symbols.append(node.name)
            sig_lines = _format_func_sig(node, include_full_doc=include_full_doc)
            defs.extend(sig_lines)
            if "[STUB]" in sig_lines[0]:
                stubs.append(node.name)
        elif isinstance(node, ast.ClassDef):
            symbols.append(node.name)
            methods = [
                n.name for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
            shown_m = methods[:10]
            extra_m = f" (+{len(methods) - 10} more)" if len(methods) > 10 else ""
            start_ln = _node_start_line(node)
            defs.append(
                f"  - class {node.name} (L{start_ln}-{node.end_lineno}): methods={shown_m}{extra_m}"
            )
            cdoc = ast.get_docstring(node)
            if cdoc:
                for dln in cdoc.splitlines()[:6]:
                    defs.append(f"      | {dln}")

    local_deps = _find_local_imports(path, tree)
    parts = [f"PY {path.name} ({len(lines)} lines) [L1 skeleton; use `zoom` for bodies]"]
    if imports:
        parts.append(f"  imports: {', '.join(imports[:14])}")
    if local_deps:
        parts.append(f"  local_deps: {', '.join(d.name for d in local_deps[:8])}")
    if defs:
        parts.extend(defs)
    if len(raw) <= inline_max_chars:
        parts.append("  source:")
        parts.extend(f"    {i:3d}| {ln}" for i, ln in enumerate(lines, start=1))

    out = "\n".join(parts)
    return DistillResult(
        text=out,
        raw_chars=len(raw),
        distilled_chars=len(out),
        raw_tokens_est=estimate_tokens(raw),
        distilled_tokens_est=estimate_tokens(out),
        metadata={
            "lines": len(lines),
            "stubs": stubs,
            "symbols": symbols,
            "local_deps": [str(d) for d in local_deps],
        },
    )


def distill_with_deps(target_file: Path, max_deps: int = 6, include_target: bool = True) -> DistillResult:
    """Compile focused L1 context around a target file plus its 1-hop local imports."""
    tp = Path(target_file).resolve()
    primary = distill_file(tp)
    dep_paths = [Path(p) for p in primary.metadata.get("local_deps", []) if Path(p).exists()][:max_deps]

    if not include_target and not dep_paths:
        return DistillResult("", 0, 0, 0, 0, metadata={"target": str(tp), "deps": []})

    sections: List[str] = []
    raw_chars = 0
    raw_tok = 0
    if include_target:
        sections.append(f"=== FOCUSED 1-HOP CONTEXT ({tp.name}) ===")
        sections.append(f"[target: {tp.name}]\n{primary.text}")
        raw_chars += primary.raw_chars
        raw_tok += primary.raw_tokens_est
    else:
        sections.append(f"=== 1-HOP LOCAL DEPENDENCIES ({len(dep_paths)} file(s)) ===")

    for dp in dep_paths:
        dres = distill_python(dp, inline_max_chars=0, include_full_doc=False)
        sections.append(f"[dep: {dp.name}]\n{dres.text}")
        raw_chars += dres.raw_chars
        raw_tok += dres.raw_tokens_est

    out = "\n\n".join(sections)
    return DistillResult(
        text=out,
        raw_chars=raw_chars,
        distilled_chars=len(out),
        raw_tokens_est=raw_tok,
        distilled_tokens_est=estimate_tokens(out),
        metadata={"target": str(tp), "deps": [d.name for d in dep_paths]},
    )


def zoom_target(
    path: Path,
    symbol: Optional[str] = None,
    start_line: Optional[int] = None,
    end_line: Optional[int] = None,
    context_lines: int = 2,
    with_deps: bool = False,
) -> DistillResult:
    """Expand only the requested function/class (including decorators) or line range from a file.

    Set `with_deps=True` to append compact L1 signatures of 1-hop local imports in the same call,
    avoiding extra agent tool round-trips.
    """
    fp = Path(path).resolve()
    raw = fp.read_text(encoding="utf-8", errors="ignore")
    lines = raw.splitlines()
    n_lines = len(lines)

    if symbol and re.fullmatch(r"\d+-\d+", symbol.strip()):
        a, b = symbol.strip().split("-", 1)
        start_line, end_line = int(a), int(b)
        symbol = None

    if symbol:
        tree = ast.parse(raw)
        target_node: Optional[ast.AST] = None
        if "." in symbol:
            cls_name, meth_name = symbol.split(".", 1)
            for node in tree.body:
                if isinstance(node, ast.ClassDef) and node.name == cls_name:
                    for sub in node.body:
                        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and sub.name == meth_name:
                            target_node = sub
                            break
        else:
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == symbol:
                    target_node = node
                    break
        if target_node is None:
            avail = [
                n.name
                for n in tree.body
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            ]
            raise ValueError(f"Symbol `{symbol}` not found in {fp.name}. Available: {avail}")
        node_lo = _node_start_line(target_node)
        lo = max(1, node_lo - context_lines)
        hi = min(n_lines, (target_node.end_lineno or target_node.lineno) + context_lines)
        header = f"=== ZOOM {fp.name}:{symbol} (L{lo}-{hi} of {n_lines}) ==="
    elif start_line is not None:
        lo = max(1, start_line)
        hi = min(n_lines, end_line if end_line is not None else lo + 40)
        header = f"=== ZOOM {fp.name}:L{lo}-{hi} (of {n_lines}) ==="
    else:
        lo, hi = 1, n_lines
        header = f"=== ZOOM {fp.name} (full {n_lines} lines) ==="

    body = [f"{i:4d}| {lines[i - 1]}" for i in range(lo, hi + 1)]
    out = header + "\n" + "\n".join(body)
    raw_chars = len(raw)
    raw_tok = estimate_tokens(raw)
    deps_included: List[str] = []

    if with_deps and fp.suffix.lower() == ".py":
        deps = distill_with_deps(fp, include_target=False)
        if deps.text:
            out = out + "\n\n" + deps.text
            raw_chars += deps.raw_chars
            raw_tok += deps.raw_tokens_est
            deps_included = list(deps.metadata.get("deps", []))  # type: ignore[arg-type]

    return DistillResult(
        text=out,
        raw_chars=raw_chars,
        distilled_chars=len(out),
        raw_tokens_est=raw_tok,
        distilled_tokens_est=estimate_tokens(out),
        metadata={
            "file": str(fp),
            "symbol": symbol,
            "start_line": lo,
            "end_line": hi,
            "total_lines": n_lines,
            "deps": deps_included,
        },
    )


def distill_file(path: Path) -> DistillResult:
    """Dispatch any supported file to the appropriate deterministic distiller."""
    suffix = path.suffix.lower()
    if suffix in (".npz", ".npy"):
        return distill_npz(path)
    if suffix in BINARY_EXTS:
        size = path.stat().st_size
        out = f"BINARY {path.name} ({size:,} bytes, skipped)"
        return DistillResult(out, size, len(out), 0, estimate_tokens(out), metadata={"binary": True, "bytes": size})
    if suffix in (".log", ".out", ".txt"):
        return distill_log(path.read_text(encoding="utf-8", errors="ignore"), name=path.name)
    if suffix in (".csv", ".tsv"):
        return distill_csv(path)
    if suffix in (".json", ".jsonl"):
        return distill_json_file(path)
    if suffix == ".py":
        return distill_python(path)

    raw = path.read_text(encoding="utf-8", errors="ignore")
    if len(raw) <= 1500:
        out = f"FILE {path.name} ({len(raw)} chars):\n{raw.strip()}"
    else:
        lines = raw.splitlines()
        head = "\n".join(lines[:15])
        tail = "\n".join(lines[-8:])
        out = f"FILE {path.name} ({len(lines)} lines, {len(raw)} chars):\n{head}\n...\n{tail}"
    return DistillResult(out, len(raw), len(out), estimate_tokens(raw), estimate_tokens(out))


def _load_gitignore_rules(root: Path) -> List[Tuple[bool, bool, str]]:
    """Parse root .gitignore into (is_negated, dir_only, pattern) tuples using pure stdlib."""
    gi = root / ".gitignore"
    if not gi.exists() or not gi.is_file():
        return []
    rules: List[Tuple[bool, bool, str]] = []
    for raw in gi.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        neg = line.startswith("!")
        if neg:
            line = line[1:].strip()
        dir_only = line.endswith("/")
        pat = line.strip("/")
        if pat:
            rules.append((neg, dir_only, pat))
    return rules


def _is_gitignored(rel: Path, rules: Sequence[Tuple[bool, bool, str]]) -> bool:
    if not rules:
        return False
    rel_posix = rel.as_posix()
    parts = rel.parts
    ignored = False
    for neg, dir_only, pat in rules:
        if dir_only:
            # Matches any parent directory segment of this file
            matched = any(fnmatch.fnmatch(part, pat) for part in parts[:-1]) or (
                "/" in pat and fnmatch.fnmatch("/".join(parts[:-1]), pat)
            )
        elif "/" in pat:
            matched = fnmatch.fnmatch(rel_posix, pat)
        else:
            matched = fnmatch.fnmatch(rel.name, pat) or any(fnmatch.fnmatch(part, pat) for part in parts[:-1])
        if matched:
            ignored = not neg
    return ignored


def distill_workspace(
    root: Path,
    max_files: int = 25,
    pattern: Optional[str] = None,
    exclude_names: Optional[Sequence[str]] = None,
    respect_gitignore: bool = True,
) -> DistillResult:
    """Walk a workspace or file and produce a high-signal compiled overview.

    Respects root `.gitignore`, prioritizes Python source and structured data/log files,
    skips binary artifacts cleanly, and reports omitted files when truncated by `max_files`.
    """
    root = root.resolve()
    if root.is_file():
        return distill_file(root)

    excluded = set(exclude_names or ())
    gi_rules = _load_gitignore_rules(root) if respect_gitignore else []
    matched: List[Path] = []
    for p in root.rglob("*"):
        rel = p.relative_to(root)
        if any(part in IGNORE_DIRS or part.startswith(".") for part in rel.parts):
            continue
        if not p.is_file() or p.name in excluded:
            continue
        if _is_gitignored(rel, gi_rules):
            continue
        if pattern:
            rel_posix = rel.as_posix()
            if not (fnmatch.fnmatch(rel_posix, pattern) or fnmatch.fnmatch(p.name, pattern)):
                continue
        matched.append(p)

    matched.sort(key=lambda fp: (_PRIORITY_BY_EXT.get(fp.suffix.lower(), 5), fp.relative_to(root).as_posix()))
    total_matched = len(matched)
    files = matched[:max_files]
    omitted = max(0, total_matched - len(files))

    pat_tag = f", glob='{pattern}'" if pattern else ""
    sections = [
        f"=== DISTILLED WORKSPACE ({root.name}, {len(files)}/{total_matched} files{pat_tag}) ==="
    ]
    total_raw_chars = 0
    total_raw_tok = 0

    for fp in files:
        rel = fp.relative_to(root)
        try:
            res = distill_file(fp)
        except Exception as exc:
            sections.append(f"[{rel}]\nFILE {rel.name}: (skipped: {type(exc).__name__}: {exc})")
            continue
        total_raw_chars += res.raw_chars
        total_raw_tok += res.raw_tokens_est
        sections.append(f"[{rel}]\n{res.text}")

    if omitted > 0:
        sections.append(
            f"... (+{omitted} additional files omitted by max_files={max_files}; "
            "pass a glob pattern or inspect a subdirectory to view them)"
        )

    out = "\n\n".join(sections)
    distilled_tok = estimate_tokens(out)
    return DistillResult(
        text=out,
        raw_chars=total_raw_chars,
        distilled_chars=len(out),
        raw_tokens_est=total_raw_tok,
        distilled_tokens_est=distilled_tok,
        metadata={
            "files": len(files),
            "total_matched": total_matched,
            "omitted": omitted,
            "root": str(root),
            "pattern": pattern,
        },
    )


def classify_error(raw_output: str) -> str:
    """Deterministically classify execution failure: syntax | assertion | runtime | timeout | unknown."""
    if "TimeoutExpired" in raw_output or "timed out" in raw_output.lower():
        return "timeout"
    if any(k in raw_output for k in ("SyntaxError", "IndentationError", "TabError")):
        return "syntax"
    if any(k in raw_output for k in ("AssertionError", "NotImplementedError", "FAILED", "mismatch")):
        return "assertion"
    if "Error:" in raw_output or "Traceback" in raw_output or "CommandNotFound" in raw_output:
        return "runtime"
    return "unknown"


def error_signature(raw_output: str) -> str:
    """Stable short fingerprint of the root error to detect repeated stuck loops."""
    tail = "\n".join(ln.strip() for ln in raw_output.strip().splitlines()[-4:] if ln.strip())
    return hashlib.sha1(tail.encode("utf-8", errors="ignore")).hexdigest()[:10]


_SKIP_TRACEBACK_SEGMENTS = (
    "site-packages",
    "dist-packages",
    "/unittest/",
    "\\unittest\\",
    "/_pytest/",
    "\\_pytest\\",
    "/pluggy/",
    "\\pluggy\\",
)


def distill_error(
    raw_output: str,
    workdir: Optional[Path] = None,
    radius: int = 6,
    max_chars: int = 1200,
    skip_filenames: Sequence[str] = (),
) -> DistillResult:
    """Extract root-cause failure lines and pin +-radius lines around the crashing source frame."""
    text = raw_output.strip()
    lines = text.splitlines()

    if len(text) > max_chars:
        key_lines = [
            ln
            for ln in lines
            if any(
                tok in ln
                for tok in ("Error:", "AssertionError", "File ", "line ", "FAILED", "PASS:", "FAIL", "E   ")
            )
        ]
        tail = lines[-14:]
        core = "\n".join(key_lines[-10:] + ["--- tail ---"] + tail)[-max_chars:]
    else:
        core = text

    pinned_file: Optional[str] = None
    pinned_line: Optional[int] = None
    if workdir is not None:
        skip_set = set(skip_filenames)
        matches = re.findall(r'File "([^"]+\.py)", line (\d+)', text)
        for fpath_str, lineno_str in reversed(matches):
            if any(seg in fpath_str for seg in _SKIP_TRACEBACK_SEGMENTS):
                continue
            fp = Path(fpath_str)
            if fp.name in skip_set:
                continue
            cand = fp if fp.exists() else (workdir / fp.name)
            if cand.exists() and cand.is_file():
                src_lines = cand.read_text(encoding="utf-8", errors="ignore").splitlines()
                ln = int(lineno_str)
                lo = max(1, ln - radius)
                hi = min(len(src_lines), ln + radius)
                snippet = [f"--- Crash Context ({cand.name} L{lo}-{hi}) ---"]
                for i in range(lo, hi + 1):
                    mark = ">>>" if i == ln else "   "
                    snippet.append(f"{mark} {i:3d}| {src_lines[i - 1]}")
                core = core + "\n\n" + "\n".join(snippet)
                pinned_file = cand.name
                pinned_line = ln
                break

    return DistillResult(
        text=core,
        raw_chars=len(raw_output),
        distilled_chars=len(core),
        raw_tokens_est=estimate_tokens(raw_output),
        distilled_tokens_est=estimate_tokens(core),
        metadata={
            "error_kind": classify_error(raw_output),
            "signature": error_signature(raw_output),
            "pinned_file": pinned_file,
            "pinned_line": pinned_line,
        },
    )


def run_and_distill(
    command: Sequence[str],
    cwd: Optional[Path] = None,
    timeout: int = 30,
) -> Tuple[int, DistillResult]:
    """Execute a command and return (exit_code, distilled_output)."""
    work = Path(cwd).resolve() if cwd else Path.cwd()
    try:
        proc = subprocess.run(
            list(command),
            cwd=str(work),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        combined = (proc.stdout + ("\n" + proc.stderr if proc.stderr else "")).strip()
        if proc.returncode == 0:
            if len(combined) > 1500:
                res = distill_log(combined, name=" ".join(command[:3]))
            else:
                res = DistillResult(
                    text=combined or "(no output)",
                    raw_chars=len(combined),
                    distilled_chars=len(combined),
                    raw_tokens_est=estimate_tokens(combined),
                    distilled_tokens_est=estimate_tokens(combined),
                    metadata={"exit_code": 0},
                )
            res.metadata["exit_code"] = 0
            return 0, res
        err_res = distill_error(combined, workdir=work)
        err_res.metadata["exit_code"] = proc.returncode
        return proc.returncode, err_res
    except FileNotFoundError:
        msg = f"CommandNotFound: executable `{command[0]}` not found in PATH"
        res = distill_error(msg, workdir=work)
        res.metadata["exit_code"] = 127
        return 127, res
    except subprocess.TimeoutExpired:
        msg = f"TimeoutExpired: command timed out after {timeout}s ({' '.join(command)})"
        res = distill_error(msg, workdir=work)
        res.metadata["exit_code"] = 124
        return 124, res
