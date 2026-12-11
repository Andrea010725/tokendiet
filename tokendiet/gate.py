"""Three-layer numerical verification gate and structured evidence receipts.

Design principle:
    "No test failed" != "Semantically verified."

Every check is tagged into one of three orthogonal evidence layers:
1. CONTRACT          -- signatures, shapes/dtypes, boundary and extreme-value stability
2. SELF_CONSISTENCY  -- internal mathematical invariants (gradcheck, conservation, invariance, idempotence)
3. DEFINITION_ANCHOR -- independent semantic grounding (degenerate limit, analytical closed form, naive reference)

Decisions are strictly three-valued:
- ACCEPT                : 0 failures AND every required layer has >= 1 passing check.
- FAIL                  : >= 1 check failed (returns distilled +-6 line crash context).
- INSUFFICIENT_EVIDENCE : 0 failures, but >= 1 required layer has no passing evidence.
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from tokendiet.distill import distill_error


class EvidenceLayer(str, Enum):
    CONTRACT = "contract"
    SELF_CONSISTENCY = "self_consistency"
    DEFINITION_ANCHOR = "definition_anchor"


class CheckStatus(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    ERROR = "ERROR"
    SKIPPED = "SKIPPED"


class GateDecision(str, Enum):
    ACCEPT = "ACCEPT"
    FAIL = "FAIL"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


ALL_LAYERS: Tuple[EvidenceLayer, ...] = (
    EvidenceLayer.CONTRACT,
    EvidenceLayer.SELF_CONSISTENCY,
    EvidenceLayer.DEFINITION_ANCHOR,
)


@dataclass
class CheckResult:
    name: str
    layer: EvidenceLayer
    status: CheckStatus
    detail: str = ""
    duration_ms: float = 0.0
    error_context: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "layer": self.layer.value,
            "status": self.status.value,
            "detail": self.detail,
            "duration_ms": round(self.duration_ms, 2),
            "error_context": self.error_context,
        }


@dataclass
class EvidenceReceipt:
    target: str
    decision: GateDecision
    mode: str  # "structured_gate" | "plain_script"
    required_layers: List[EvidenceLayer]
    checks: List[CheckResult] = field(default_factory=list)
    missing_layers: List[EvidenceLayer] = field(default_factory=list)
    reason: str = ""
    duration_ms: float = 0.0

    def layer_summary(self) -> Dict[EvidenceLayer, str]:
        out: Dict[EvidenceLayer, str] = {}
        for layer in ALL_LAYERS:
            lc = [c for c in self.checks if c.layer == layer]
            if not lc:
                out[layer] = "MISSING"
            elif any(c.status in (CheckStatus.FAIL, CheckStatus.ERROR) for c in lc):
                n_fail = sum(1 for c in lc if c.status in (CheckStatus.FAIL, CheckStatus.ERROR))
                out[layer] = f"FAIL ({n_fail}/{len(lc)})"
            elif any(c.status == CheckStatus.PASS for c in lc):
                n_pass = sum(1 for c in lc if c.status == CheckStatus.PASS)
                out[layer] = f"PASS ({n_pass})"
            else:
                out[layer] = "SKIPPED"
        return out

    def first_failure_context(self) -> str:
        for c in self.checks:
            if c.status in (CheckStatus.FAIL, CheckStatus.ERROR):
                return c.error_context or c.detail
        return ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "target": self.target,
            "decision": self.decision.value,
            "mode": self.mode,
            "reason": self.reason,
            "required_layers": [layer.value for layer in self.required_layers],
            "missing_layers": [layer.value for layer in self.missing_layers],
            "layer_summary": {k.value: v for k, v in self.layer_summary().items()},
            "checks": [c.to_dict() for c in self.checks],
            "duration_ms": round(self.duration_ms, 2),
        }

    def render(self) -> str:
        ls = self.layer_summary()
        labels = {
            EvidenceLayer.CONTRACT: "[1] Contract       ",
            EvidenceLayer.SELF_CONSISTENCY: "[2] Self-Consistent",
            EvidenceLayer.DEFINITION_ANCHOR: "[3] Def-Anchor     ",
        }
        lines = [
            f"=== EVIDENCE RECEIPT ({self.target}) ===",
            f"Mode: {self.mode} | Elapsed: {self.duration_ms:.1f} ms",
        ]
        if self.mode == "structured_gate" or self.required_layers:
            for layer in ALL_LAYERS:
                status_str = ls[layer]
                lc = [c for c in self.checks if c.layer == layer]
                details = "; ".join(
                    f"{c.name}: {c.detail}" if c.detail else c.name for c in lc[:3]
                )
                suffix = f" ({details})" if details else ""
                lines.append(f"  {labels[layer]}  {status_str:<10}{suffix}")

        lines.append(f"Decision: {self.decision.value}")
        if self.reason:
            lines.append(f"Reason  : {self.reason}")

        fail_ctx = self.first_failure_context()
        if fail_ctx:
            lines.append("")
            lines.append(fail_ctx)
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Authoring decorators for .gate.py files
# ---------------------------------------------------------------------------


def _tag_check(layer: EvidenceLayer, description: str = "") -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        setattr(fn, "_tokendiet_layer", layer)
        setattr(fn, "_tokendiet_desc", description or (fn.__doc__.splitlines()[0].strip() if fn.__doc__ else ""))
        return fn

    return decorator


def contract(fn_or_desc: Any = None) -> Any:
    """Tag a check as CONTRACT evidence (signature, shape/dtype, boundary/extreme stability)."""
    if callable(fn_or_desc):
        return _tag_check(EvidenceLayer.CONTRACT)(fn_or_desc)
    return _tag_check(EvidenceLayer.CONTRACT, str(fn_or_desc or ""))


def self_consistency(fn_or_desc: Any = None) -> Any:
    """Tag a check as SELF_CONSISTENCY evidence (gradcheck, conservation, invariance, idempotence)."""
    if callable(fn_or_desc):
        return _tag_check(EvidenceLayer.SELF_CONSISTENCY)(fn_or_desc)
    return _tag_check(EvidenceLayer.SELF_CONSISTENCY, str(fn_or_desc or ""))


def definition_anchor(fn_or_desc: Any = None) -> Any:
    """Tag a check as DEFINITION_ANCHOR evidence (degenerate limit, closed form, independent reference)."""
    if callable(fn_or_desc):
        return _tag_check(EvidenceLayer.DEFINITION_ANCHOR)(fn_or_desc)
    return _tag_check(EvidenceLayer.DEFINITION_ANCHOR, str(fn_or_desc or ""))


# ---------------------------------------------------------------------------
# Built-in numerical verification primitives (require optional numpy)
# ---------------------------------------------------------------------------


def check_finite_and_shape(
    arr: Any,
    expected_shape: Optional[Tuple[int, ...]] = None,
    name: str = "output",
) -> str:
    """Assert array/scalar is finite and matches expected_shape."""
    import numpy as np  # type: ignore

    a = np.asarray(arr)
    if not np.all(np.isfinite(a)):
        bad = int(np.sum(~np.isfinite(a)))
        raise AssertionError(f"{name} contains {bad} non-finite (NaN/Inf) entries")
    if expected_shape is not None and tuple(a.shape) != tuple(expected_shape):
        raise AssertionError(f"{name} shape mismatch: got {a.shape}, expected {expected_shape}")
    return f"{name} finite, shape={a.shape}, dtype={a.dtype}"


def check_gradcheck(
    fn: Callable[..., Any],
    x: Any,
    *args: Any,
    eps: float = 1e-6,
    atol: float = 1e-6,
    rtol: float = 1e-5,
    **kwargs: Any,
) -> float:
    """Central finite-difference gradient check for fn(x, *args, **kwargs) -> (scalar_loss, grad_x)."""
    import numpy as np  # type: ignore

    x_arr = np.asarray(x, dtype=np.float64)
    loss0, grad = fn(x_arr.copy(), *args, **kwargs)
    loss0_f = float(loss0)
    grad_arr = np.asarray(grad, dtype=np.float64)
    if not np.isfinite(loss0_f):
        raise AssertionError(f"Non-finite loss: {loss0_f}")
    if grad_arr.shape != x_arr.shape:
        raise AssertionError(f"Grad shape {grad_arr.shape} != input shape {x_arr.shape}")

    num_grad = np.zeros_like(x_arr)
    it = np.nditer(x_arr, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        xp = x_arr.copy()
        xm = x_arr.copy()
        xp[idx] += eps
        xm[idx] -= eps
        lp = float(fn(xp, *args, **kwargs)[0])
        lm = float(fn(xm, *args, **kwargs)[0])
        num_grad[idx] = (lp - lm) / (2.0 * eps)
        it.iternext()

    abs_err = np.abs(grad_arr - num_grad)
    tol = atol + rtol * np.abs(num_grad)
    max_err = float(np.max(abs_err))
    if np.any(abs_err > tol):
        raise AssertionError(
            f"Finite-difference gradcheck failed: max_abs_err={max_err:.3e} (atol={atol:.1e}, rtol={rtol:.1e})"
        )
    return max_err


def check_degenerate_limit(
    fn: Callable[..., Any],
    ref_fn: Callable[..., Any],
    *args: Any,
    atol: float = 1e-7,
    rtol: float = 1e-6,
    label: str = "degenerate_limit",
    **kwargs: Any,
) -> float:
    """Verify fn matches an independent reference ref_fn on a limiting/degenerate special case."""
    import numpy as np  # type: ignore

    got = fn(*args, **kwargs)
    ref = ref_fn(*args, **kwargs)
    if isinstance(got, tuple) and isinstance(ref, tuple):
        if len(got) != len(ref):
            raise AssertionError(f"{label}: tuple length mismatch {len(got)} vs {len(ref)}")
        errs = []
        for idx, (g, r) in enumerate(zip(got, ref)):
            ga, ra = np.asarray(g, dtype=np.float64), np.asarray(r, dtype=np.float64)
            err = float(np.max(np.abs(ga - ra)))
            if not np.allclose(ga, ra, atol=atol, rtol=rtol):
                raise AssertionError(f"{label}[{idx}] mismatch vs reference: max_err={err:.3e}")
            errs.append(err)
        return max(errs) if errs else 0.0

    ga, ra = np.asarray(got, dtype=np.float64), np.asarray(ref, dtype=np.float64)
    err = float(np.max(np.abs(ga - ra)))
    if not np.allclose(ga, ra, atol=atol, rtol=rtol):
        raise AssertionError(f"{label} mismatch vs reference: max_err={err:.3e}")
    return err


def check_permutation_invariance(
    fn: Callable[..., Any],
    x: Any,
    axis: int = 0,
    atol: float = 1e-7,
    seed: int = 0,
) -> float:
    """Verify output of fn is invariant under row/element permutation along `axis`."""
    import numpy as np  # type: ignore

    arr = np.asarray(x)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(arr.shape[axis])
    permuted = np.take(arr, perm, axis=axis)
    v1 = np.asarray(fn(arr), dtype=np.float64)
    v2 = np.asarray(fn(permuted), dtype=np.float64)
    err = float(np.max(np.abs(v1 - v2)))
    if not np.allclose(v1, v2, atol=atol):
        raise AssertionError(f"Permutation invariance violated: max_err={err:.3e}")
    return err


def check_idempotent(fn: Callable[..., Any], x: Any, atol: float = 1e-7) -> float:
    """Verify fn(fn(x)) == fn(x)."""
    import numpy as np  # type: ignore

    y1 = np.asarray(fn(x), dtype=np.float64)
    y2 = np.asarray(fn(y1), dtype=np.float64)
    err = float(np.max(np.abs(y1 - y2)))
    if not np.allclose(y1, y2, atol=atol):
        raise AssertionError(f"Idempotence violated: max_err={err:.3e}")
    return err


def check_conservation(
    fn: Callable[..., Any],
    x: Any,
    invariant_fn: Callable[[Any], Any],
    atol: float = 1e-7,
) -> float:
    """Verify invariant_fn(fn(x)) == invariant_fn(x)."""
    import numpy as np  # type: ignore

    before = np.asarray(invariant_fn(x), dtype=np.float64)
    after = np.asarray(invariant_fn(fn(x)), dtype=np.float64)
    err = float(np.max(np.abs(before - after)))
    if not np.allclose(before, after, atol=atol):
        raise AssertionError(f"Conservation invariant violated: max_err={err:.3e}")
    return err


# ---------------------------------------------------------------------------
# Decision logic and programmatic runner
# ---------------------------------------------------------------------------


def _decide(
    target: str,
    mode: str,
    checks: List[CheckResult],
    required_layers: Sequence[EvidenceLayer],
    duration_ms: float,
) -> EvidenceReceipt:
    req = list(required_layers)
    failed = [c for c in checks if c.status in (CheckStatus.FAIL, CheckStatus.ERROR)]
    passed_layers = {c.layer for c in checks if c.status == CheckStatus.PASS}
    missing = [layer for layer in req if layer not in passed_layers]

    if failed:
        names = ", ".join(f"{c.layer.value}:{c.name}" for c in failed[:3])
        return EvidenceReceipt(
            target=target,
            decision=GateDecision.FAIL,
            mode=mode,
            required_layers=req,
            checks=checks,
            missing_layers=missing,
            reason=f"{len(failed)} check(s) failed ({names})",
            duration_ms=duration_ms,
        )

    if missing:
        miss_names = ", ".join(m.value for m in missing)
        return EvidenceReceipt(
            target=target,
            decision=GateDecision.INSUFFICIENT_EVIDENCE,
            mode=mode,
            required_layers=req,
            checks=checks,
            missing_layers=missing,
            reason=(
                f"0 failures, but missing required evidence layer(s): [{miss_names}]. "
                "Passing partial checks does not establish semantic correctness."
            ),
            duration_ms=duration_ms,
        )

    return EvidenceReceipt(
        target=target,
        decision=GateDecision.ACCEPT,
        mode=mode,
        required_layers=req,
        checks=checks,
        missing_layers=[],
        reason="All required evidence layers (contract, self_consistency, definition_anchor) passed.",
        duration_ms=duration_ms,
    )


class GateSuite:
    """Programmatic three-layer gate runner for in-process Python usage."""

    def __init__(
        self,
        name: str = "gate",
        required_layers: Sequence[EvidenceLayer] = ALL_LAYERS,
    ) -> None:
        self.name = name
        self.required_layers = list(required_layers)
        self._checks: List[Tuple[EvidenceLayer, str, Callable[[], Any]]] = []

    def add(self, layer: EvidenceLayer, fn: Callable[[], Any], name: Optional[str] = None) -> None:
        self._checks.append((layer, name or getattr(fn, "__name__", "check"), fn))

    def run(self, workdir: Optional[Path] = None) -> EvidenceReceipt:
        t0 = time.perf_counter()
        results: List[CheckResult] = []
        for layer, name, fn in self._checks:
            c0 = time.perf_counter()
            try:
                ret = fn()
                dt = (time.perf_counter() - c0) * 1000.0
                detail = str(ret) if ret is not None else ""
                results.append(CheckResult(name=name, layer=layer, status=CheckStatus.PASS, detail=detail, duration_ms=dt))
            except AssertionError as exc:
                import traceback

                dt = (time.perf_counter() - c0) * 1000.0
                err = distill_error(traceback.format_exc(), workdir=workdir)
                results.append(
                    CheckResult(
                        name=name,
                        layer=layer,
                        status=CheckStatus.FAIL,
                        detail=str(exc) or "AssertionError",
                        duration_ms=dt,
                        error_context=err.text,
                    )
                )
            except Exception as exc:
                import traceback

                dt = (time.perf_counter() - c0) * 1000.0
                err = distill_error(traceback.format_exc(), workdir=workdir)
                results.append(
                    CheckResult(
                        name=name,
                        layer=layer,
                        status=CheckStatus.ERROR,
                        detail=f"{type(exc).__name__}: {exc}",
                        duration_ms=dt,
                        error_context=err.text,
                    )
                )
        total_ms = (time.perf_counter() - t0) * 1000.0
        return _decide(self.name, "structured_gate", results, self.required_layers, total_ms)


# ---------------------------------------------------------------------------
# Subprocess-isolated gate execution
# ---------------------------------------------------------------------------

_SUBPROCESS_HARNESS = r"""
import importlib.util, json, os, sys, time, traceback
from pathlib import Path

gate_path = Path(sys.argv[1]).resolve()
repo_root = Path(sys.argv[2]).resolve()
cwd_path = Path(os.getcwd()).resolve()
for p in (cwd_path / "src", cwd_path, repo_root, gate_path.parent):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

spec = importlib.util.spec_from_file_location("_td_gate_mod", str(gate_path))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

tagged = []
for name, obj in vars(mod).items():
    layer = getattr(obj, "_tokendiet_layer", None)
    if callable(obj) and layer is not None:
        tagged.append((name, layer.value if hasattr(layer, "value") else str(layer), obj))

out = []
for name, layer_val, fn in tagged:
    t0 = time.perf_counter()
    try:
        ret = fn()
        dt = (time.perf_counter() - t0) * 1000.0
        out.append({"name": name, "layer": layer_val, "status": "PASS", "detail": "" if ret is None else str(ret), "duration_ms": dt, "tb": ""})
    except AssertionError as exc:
        dt = (time.perf_counter() - t0) * 1000.0
        out.append({"name": name, "layer": layer_val, "status": "FAIL", "detail": str(exc) or "AssertionError", "duration_ms": dt, "tb": traceback.format_exc()})
    except Exception as exc:
        dt = (time.perf_counter() - t0) * 1000.0
        out.append({"name": name, "layer": layer_val, "status": "ERROR", "detail": f"{type(exc).__name__}: {exc}", "duration_ms": dt, "tb": traceback.format_exc()})

print("__TOKENDIET_GATE_JSON__" + json.dumps(out))
"""


def _has_structured_decorators(src: str) -> bool:
    return bool(re.search(r"@(?:contract|self_consistency|definition_anchor)\b", src))


def run_gate(
    gate_file: Path,
    cwd: Optional[Path] = None,
    timeout: int = 25,
    required_layers: Sequence[EvidenceLayer] = ALL_LAYERS,
) -> EvidenceReceipt:
    """Execute a structured three-layer .gate.py file, or report untagged scripts honestly."""
    gate_path = Path(gate_file).resolve()
    work = Path(cwd).resolve() if cwd else gate_path.parent
    repo_root = Path(__file__).resolve().parent.parent

    if not gate_path.exists():
        return EvidenceReceipt(
            target=str(gate_path),
            decision=GateDecision.FAIL,
            mode="structured_gate",
            required_layers=list(required_layers),
            reason=f"Gate file not found: {gate_path}",
        )

    src = gate_path.read_text(encoding="utf-8", errors="ignore")
    t0 = time.perf_counter()

    if _has_structured_decorators(src):
        try:
            proc = subprocess.run(
                [sys.executable, "-B", "-W", "ignore::RuntimeWarning", "-c", _SUBPROCESS_HARNESS, str(gate_path), str(repo_root)],
                cwd=str(work),
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            dt = (time.perf_counter() - t0) * 1000.0
            c = CheckResult(
                name="gate_execution",
                layer=EvidenceLayer.CONTRACT,
                status=CheckStatus.ERROR,
                detail=f"Timed out after {timeout}s",
                duration_ms=dt,
            )
            return _decide(gate_path.name, "structured_gate", [c], required_layers, dt)

        dt = (time.perf_counter() - t0) * 1000.0
        marker = "__TOKENDIET_GATE_JSON__"
        raw_out = proc.stdout + ("\n" + proc.stderr if proc.stderr else "")
        if marker not in proc.stdout:
            err = distill_error(raw_out, workdir=work, skip_filenames=(gate_path.name,))
            c = CheckResult(
                name="import_or_setup",
                layer=EvidenceLayer.CONTRACT,
                status=CheckStatus.ERROR,
                detail=f"Gate script failed before checks ran (exit {proc.returncode})",
                duration_ms=dt,
                error_context=err.text,
            )
            return _decide(gate_path.name, "structured_gate", [c], required_layers, dt)

        payload_str = proc.stdout.split(marker, 1)[1].strip().splitlines()[0]
        raw_checks = json.loads(payload_str)
        checks: List[CheckResult] = []
        for item in raw_checks:
            tb = item.get("tb", "")
            err_ctx = (
                distill_error(tb, workdir=work, skip_filenames=(gate_path.name,)).text
                if tb
                else ""
            )
            checks.append(
                CheckResult(
                    name=item["name"],
                    layer=EvidenceLayer(item["layer"]),
                    status=CheckStatus(item["status"]),
                    detail=item.get("detail", ""),
                    duration_ms=float(item.get("duration_ms", 0.0)),
                    error_context=err_ctx,
                )
            )
        return _decide(gate_path.name, "structured_gate", checks, required_layers, dt)

    # Plain untagged test script: never guess layer coverage via regex heuristics.
    try:
        proc = subprocess.run(
            [sys.executable, "-B", "-W", "ignore::RuntimeWarning", str(gate_path)],
            cwd=str(work),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        dt = (time.perf_counter() - t0) * 1000.0
        c = CheckResult(
            name=gate_path.name,
            layer=EvidenceLayer.CONTRACT,
            status=CheckStatus.ERROR,
            detail=f"Timed out after {timeout}s",
            duration_ms=dt,
        )
        return _decide(gate_path.name, "plain_script", [c], required_layers, dt)

    dt = (time.perf_counter() - t0) * 1000.0
    combined = (proc.stdout + ("\n" + proc.stderr if proc.stderr else "")).strip()

    if proc.returncode != 0:
        err = distill_error(combined, workdir=work, skip_filenames=(gate_path.name,))
        c = CheckResult(
            name=gate_path.name,
            layer=EvidenceLayer.CONTRACT,
            status=CheckStatus.FAIL,
            detail=f"Script exited with code {proc.returncode}",
            duration_ms=dt,
            error_context=err.text,
        )
        return _decide(gate_path.name, "plain_script", [c], required_layers, dt)

    return EvidenceReceipt(
        target=gate_path.name,
        decision=GateDecision.INSUFFICIENT_EVIDENCE,
        mode="plain_script",
        required_layers=list(required_layers),
        checks=[],
        missing_layers=list(required_layers),
        reason=(
            "Plain script exited 0, but checks are untagged so three-layer coverage is unknown. "
            "Tag checks with @contract / @self_consistency / @definition_anchor, or use `tokendiet run-cmd` for plain pass/fail."
        ),
        duration_ms=dt,
    )


def find_sibling_gate(edited_file: Path) -> Optional[Path]:
    """Locate a matching `.gate.py` file for an edited Python file, or return None."""
    fp = Path(edited_file)
    if fp.suffix.lower() != ".py":
        return None
    if fp.name.endswith(".gate.py"):
        return fp.resolve() if fp.exists() else None
    candidates = [
        fp.parent / f"{fp.stem}.gate.py",
        fp.parent / "tests" / f"{fp.stem}.gate.py",
        fp.parent.parent / "tests" / f"{fp.stem}.gate.py",
    ]
    for cand in candidates:
        if cand.exists() and cand.is_file():
            return cand.resolve()
    return None


def scaffold_gate(target_file: Path, output_file: Optional[Path] = None) -> str:
    """Generate a starter three-layer `.gate.py` template from a Python module's public functions.

    When `output_file` is in a different directory than `target_file` (for example `tests/loss.gate.py`
    for `src/loss.py`, or `/tmp/focal_loss.gate.py`), emits a portable `sys.path` setup so the gate
    imports the target module cleanly from anywhere.
    """
    fp = Path(target_file).resolve()
    src = fp.read_text(encoding="utf-8", errors="ignore")
    tree = ast.parse(src)
    funcs = [
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_")
    ]
    mod_name = fp.stem
    primary = funcs[0] if funcs else "target_fn"
    imports_str = ", ".join(funcs[:6]) if funcs else primary

    path_setup = ""
    run_hint = f"{mod_name}.gate.py"
    if output_file is not None:
        out_p = Path(output_file).resolve()
        run_hint = str(output_file)
        if out_p.parent != fp.parent:
            try:
                common = Path(os.path.commonpath([str(fp.parent), str(out_p.parent)]))
                rel_dir = os.path.relpath(fp.parent, out_p.parent)
                rel_parts = Path(rel_dir).parts
                # Use portable relative path only when sharing a non-root ancestor within 2 parent hops
                if common.parent != common and rel_parts.count("..") <= 2:
                    path_expr = f"(Path(__file__).resolve().parent / {rel_dir!r}).resolve()"
                else:
                    path_expr = f"Path({str(fp.parent)!r})"
            except ValueError:
                path_expr = f"Path({str(fp.parent)!r})"
            path_setup = (
                "import sys\n"
                "from pathlib import Path\n\n"
                f"_TARGET_DIR = {path_expr}\n"
                "if str(_TARGET_DIR) not in sys.path:\n"
                "    sys.path.insert(0, str(_TARGET_DIR))\n\n"
            )

    return (
        f'"""Three-layer verification gate for `{fp.name}`.\n\n'
        f"Run with: tokendiet gate {run_hint}\n"
        f'"""\n\n'
        f"from __future__ import annotations\n\n"
        f"{path_setup}"
        f"from {mod_name} import {imports_str}\n"
        f"from tokendiet.gate import (\n"
        f"    contract,\n"
        f"    definition_anchor,\n"
        f"    self_consistency,\n"
        f")\n\n\n"
        f"@contract\n"
        f"def test_{primary}_contract() -> str:\n"
        f'    """Verify shapes, dtypes, and boundary / extreme-value stability."""\n'
        f"    # TODO: call {primary}(...) on boundary/extreme inputs and assert finite shapes/dtypes\n"
        f'    raise NotImplementedError("Fill in @contract check for {primary}")\n\n\n'
        f"@self_consistency\n"
        f"def test_{primary}_invariants() -> str:\n"
        f'    """Verify internal invariants (e.g. check_gradcheck, permutation invariance, conservation)."""\n'
        f"    # TODO: check mathematical self-consistency of {primary}\n"
        f'    raise NotImplementedError("Fill in @self_consistency check for {primary}")\n\n\n'
        f"@definition_anchor\n"
        f"def test_{primary}_definition_anchor() -> str:\n"
        f'    """Ground semantics via a degenerate limit, analytical closed form, or naive reference."""\n'
        f"    # TODO: compare {primary} against an independent analytical point or reference\n"
        f'    raise NotImplementedError("Fill in @definition_anchor check for {primary}")\n'
    )
