"""Comprehensive test suite for tokendiet (distill, gate, CLI, and MCP server).

Runs cleanly both in pure-stdlib environments (auto-skipping optional numpy tests)
and with numpy installed.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np  # type: ignore

    HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore
    HAS_NUMPY = False

from tokendiet import __version__
from tokendiet.distill import (
    distill_file,
    distill_log,
    distill_stream,
    distill_with_deps,
    distill_workspace,
    run_and_distill,
    zoom_target,
)
from tokendiet.gate import (
    EvidenceLayer,
    GateDecision,
    GateSuite,
    check_conservation,
    check_idempotent,
    check_permutation_invariance,
    run_gate,
    scaffold_gate,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestDistill(unittest.TestCase):
    def test_unsupervised_log_clustering_and_stream(self) -> None:
        lines = ["# training run metadata"]
        for i in range(1, 401):
            lines.append(f"2026-12-01T12:00:{i % 60:02d}Z worker=0 step={i} loss={2.5 / i:.4f} lr=0.001")
        lines.insert(150, "2026-12-01T12:02:30Z CHECKPOINT saved to ckpt_150.pt")
        lines.insert(260, "2026-12-01T12:04:20Z WARNING grad_norm=NaN detected at layer=3")
        raw = "\n".join(lines)

        res = distill_log(raw, name="train.log")
        self.assertGreater(res.savings_pct, 75.0)
        self.assertIn("x400", res.text)
        self.assertIn("CHECKPOINT saved", res.text)
        self.assertIn("grad_norm=NaN", res.text)

        s_res = distill_stream(raw, name="stdin")
        self.assertIn("x400", s_res.text)
        self.assertIn("grad_norm=NaN", s_res.text)

    def test_csv_python_and_binary_skip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            csv_p = td / "metrics.csv"
            csv_p.write_text("# comment\nx,y,w\n1.0,2.0,1.0\n2.0,N/A,0.5\n3.0,6.0,1.0\n", encoding="utf-8")
            c_res = distill_file(csv_p)
            self.assertIn("missing=1", c_res.text)

            methods = "\n".join(f"    def m{i}(self): return {i}" for i in range(12))
            py_p = td / "mod.py"
            py_p.write_text(
                f"import math\nclass Big:\n{methods}\n\ndef foo(x: float) -> float:\n    raise NotImplementedError\n",
                encoding="utf-8",
            )
            p_res = distill_file(py_p)
            self.assertIn("[STUB]", p_res.text)
            self.assertIn("(+2 more)", p_res.text)
            self.assertEqual(p_res.metadata.get("stubs"), ["foo"])

            ckpt_p = td / "weights.pt"
            ckpt_p.write_bytes(b"\x80\x04\x95\x00\x00\x00\x00\x00\x00\x00" * 64)
            b_res = distill_file(ckpt_p)
            self.assertIn("BINARY weights.pt", b_res.text)
            self.assertTrue(b_res.metadata.get("binary"))

            ws_res = distill_workspace(td)
            self.assertEqual(ws_res.metadata.get("files"), 3)

    @unittest.skipUnless(HAS_NUMPY, "numpy not installed")
    def test_npz_profiling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            npz_p = Path(tmp) / "arr.npz"
            np.savez(npz_p, a=np.array([1.0, np.nan, 3.0]), b=np.arange(6).reshape(2, 3))
            n_res = distill_file(npz_p)
            self.assertIn("non_finite=1", n_res.text)
            self.assertIn("shape=(2, 3)", n_res.text)

    def test_workspace_gitignore_glob_priority_and_truncation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            (td / ".gitignore").write_text("outputs/\n*.tmp\n", encoding="utf-8")
            (td / "outputs").mkdir()
            (td / "outputs" / "huge.log").write_text("ignored\n" * 100, encoding="utf-8")
            (td / "scratch.tmp").write_text("ignored\n", encoding="utf-8")
            for i in range(5):
                (td / f"note_{i}.txt").write_text(f"note {i}\n", encoding="utf-8")
            (td / "core.py").write_text("def run() -> int:\n    return 1\n", encoding="utf-8")

            ws = distill_workspace(td, max_files=2)
            self.assertEqual(ws.metadata.get("files"), 2)
            self.assertEqual(ws.metadata.get("omitted"), 4)
            self.assertIn("[core.py]", ws.text)
            self.assertNotIn("huge.log", ws.text)
            self.assertNotIn("scratch.tmp", ws.text)
            self.assertIn("4 additional files omitted", ws.text)

            ws_no_gi = distill_workspace(td, max_files=20, respect_gitignore=False)
            self.assertIn("outputs/huge.log", ws_no_gi.text)

            ws_py = distill_workspace(td, pattern="*.py")
            self.assertEqual(ws_py.metadata.get("files"), 1)
            self.assertIn("[core.py]", ws_py.text)

    def test_zoom_includes_decorators_and_one_hop_deps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            (td / "helper_math.py").write_text(
                "def safe_div(a: float, b: float) -> float:\n    '''Return a/b safely.'''\n    return a / b if b else 0.0\n",
                encoding="utf-8",
            )
            (td / "unrelated.py").write_text("X = " + "1 + " * 400 + "0\n", encoding="utf-8")
            main_p = td / "pipeline.py"
            main_p.write_text(
                "from helper_math import safe_div\n\n"
                "def tag(fn):\n    return fn\n\n"
                "def unused_big() -> int:\n" + "    x = 1\n" * 40 + "    return x\n\n"
                "@tag\n"
                "def ratio(x: float, y: float) -> float:\n    return safe_div(x, y)\n",
                encoding="utf-8",
            )

            z = zoom_target(main_p, symbol="ratio", context_lines=0, with_deps=True)
            self.assertIn("@tag", z.text)
            self.assertIn("def ratio", z.text)
            self.assertNotIn("def unused_big", z.text)
            self.assertIn("helper_math.py", z.text)
            self.assertNotIn("unrelated.py", z.text)
            self.assertEqual(z.metadata.get("deps"), ["helper_math.py"])

            ctx = distill_with_deps(main_p)
            self.assertIn("helper_math.py", ctx.text)
            self.assertNotIn("unrelated.py", ctx.text)

    def test_error_pinning_and_missing_executable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            script = td / "boom.py"
            script.write_text(
                "def inner(x):\n    y = x + 1\n    return 1 / (y - 1)\n\ninner(0)\n",
                encoding="utf-8",
            )
            code, res = run_and_distill([sys.executable, str(script)], cwd=td)
            self.assertNotEqual(code, 0)
            self.assertEqual(res.metadata["error_kind"], "runtime")
            self.assertIn(">>>   3|     return 1 / (y - 1)", res.text)
            self.assertIn("passthrough", res.format_header("run-cmd"))

            miss_code, miss_res = run_and_distill(["__nonexistent_tokendiet_binary_xyz__"], cwd=td)
            self.assertEqual(miss_code, 127)
            self.assertIn("CommandNotFound", miss_res.text)


class TestEvidenceGate(unittest.TestCase):
    @unittest.skipUnless(HAS_NUMPY, "numpy not installed")
    def test_example_gates_accept_reference(self) -> None:
        r_focal = run_gate(REPO_ROOT / "examples" / "focal_loss.gate.py")
        self.assertEqual(r_focal.decision, GateDecision.ACCEPT, msg=r_focal.render())
        self.assertEqual(r_focal.missing_layers, [])

        r_attn = run_gate(REPO_ROOT / "examples" / "masked_attention.gate.py")
        self.assertEqual(r_attn.decision, GateDecision.ACCEPT, msg=r_attn.render())
        self.assertEqual(r_attn.missing_layers, [])

    @unittest.skipUnless(HAS_NUMPY, "numpy not installed")
    def test_three_layer_gate_catches_vacuous_and_plain_ce(self) -> None:
        gate_src = (REPO_ROOT / "examples" / "focal_loss.gate.py").read_text(encoding="utf-8")

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            gate_p = td / "focal_loss.gate.py"
            gate_p.write_text(gate_src, encoding="utf-8")

            # Case 1: Vacuous zero loss passes contract + gradcheck, caught by definition_anchor
            (td / "focal_loss.py").write_text(
                "import numpy as np\n"
                "def multiclass_focal_loss_and_grad(logits, targets, gamma=2.0):\n"
                "    return 0.0, np.zeros_like(logits, dtype=np.float64)\n",
                encoding="utf-8",
            )
            r1 = run_gate(gate_p, cwd=td)
            self.assertEqual(r1.decision, GateDecision.FAIL)
            ls1 = r1.layer_summary()
            self.assertTrue(ls1[EvidenceLayer.CONTRACT].startswith("PASS"))
            self.assertTrue(ls1[EvidenceLayer.SELF_CONSISTENCY].startswith("PASS"))
            self.assertTrue(ls1[EvidenceLayer.DEFINITION_ANCHOR].startswith("FAIL"))

            # Case 2: Plain cross-entropy ignores gamma, caught by gamma=2 analytical anchor
            (td / "focal_loss.py").write_text(
                "import numpy as np\n"
                "def multiclass_focal_loss_and_grad(logits, targets, gamma=2.0):\n"
                "    z = np.asarray(logits, dtype=np.float64)\n"
                "    z = z - np.max(z, axis=1, keepdims=True)\n"
                "    lse = np.log(np.sum(np.exp(z), axis=1, keepdims=True))\n"
                "    log_p = z - lse\n"
                "    p = np.exp(log_p)\n"
                "    n = z.shape[0]\n"
                "    loss = float(-np.mean(log_p[np.arange(n), targets]))\n"
                "    grad = p.copy()\n"
                "    grad[np.arange(n), targets] -= 1.0\n"
                "    return loss, grad / n\n",
                encoding="utf-8",
            )
            r2 = run_gate(gate_p, cwd=td)
            self.assertEqual(r2.decision, GateDecision.FAIL)
            self.assertTrue(r2.layer_summary()[EvidenceLayer.DEFINITION_ANCHOR].startswith("FAIL"))

    def test_untagged_script_returns_insufficient_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            plain = td / "verify.py"
            plain.write_text("assert 1 + 1 == 2\n", encoding="utf-8")
            receipt = run_gate(plain, cwd=td)
            self.assertEqual(receipt.mode, "plain_script")
            self.assertEqual(receipt.decision, GateDecision.INSUFFICIENT_EVIDENCE)
            self.assertEqual(len(receipt.missing_layers), 3)

    def test_scaffold_gate_generates_valid_three_layer_python(self) -> None:
        code = scaffold_gate(REPO_ROOT / "examples" / "focal_loss.py")
        ast.parse(code)
        self.assertIn("from focal_loss import multiclass_focal_loss_and_grad", code)
        self.assertIn("@contract", code)
        self.assertIn("@self_consistency", code)
        self.assertIn("@definition_anchor", code)

    def test_init_gate_cross_directory_imports_work_with_gate_and_hook(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            src_dir = td / "src"
            src_dir.mkdir()
            loss_py = src_dir / "loss.py"
            loss_py.write_text("def sq(x: int) -> int:\n    return x * x\n", encoding="utf-8")
            tests_gate = td / "tests" / "loss.gate.py"

            # 1. Exact SKILL.md layout: src/loss.py -> tests/loss.gate.py
            p_init = subprocess.run(
                [sys.executable, "-m", "tokendiet", "init-gate", str(loss_py), "-o", str(tests_gate)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(p_init.returncode, 0, msg=p_init.stderr)
            self.assertTrue(tests_gate.exists())
            scaffold_text = tests_gate.read_text(encoding="utf-8")
            self.assertIn("../src", scaffold_text)

            # Replace NotImplementedError placeholders and run via BOTH `gate` and `hook-gate`
            filled = (
                scaffold_text.replace('raise NotImplementedError("Fill in @contract check for sq")', 'assert isinstance(sq(2), int); return "ok"')
                .replace('raise NotImplementedError("Fill in @self_consistency check for sq")', 'assert sq(-3) == sq(3); return "ok"')
                .replace('raise NotImplementedError("Fill in @definition_anchor check for sq")', 'assert sq(4) == 16; return "ok"')
            )
            tests_gate.write_text(filled, encoding="utf-8")

            rec = run_gate(tests_gate)
            self.assertEqual(rec.decision, GateDecision.ACCEPT, msg=rec.render())

            p_hook = subprocess.run(
                [sys.executable, "-m", "tokendiet", "hook-gate"],
                cwd=str(REPO_ROOT),
                input=json.dumps({"tool_name": "Edit", "tool_input": {"file_path": str(loss_py)}}),
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(p_hook.returncode, 0, msg=p_hook.stderr)
            self.assertIn("ACCEPT", p_hook.stdout)

            # 2. External output directory (like `-o /tmp/foo.gate.py`): must import target cleanly without ModuleNotFoundError
            with tempfile.TemporaryDirectory() as ext_tmp:
                ext_gate = Path(ext_tmp) / "external_loss.gate.py"
                p_ext = subprocess.run(
                    [sys.executable, "-m", "tokendiet", "init-gate", str(loss_py), "-o", str(ext_gate)],
                    cwd=str(REPO_ROOT),
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(p_ext.returncode, 0, msg=p_ext.stderr)
                rec_ext = run_gate(ext_gate)
                self.assertEqual(rec_ext.decision, GateDecision.FAIL)
                self.assertNotIn("ModuleNotFoundError", rec_ext.render())
                self.assertIn("NotImplementedError", rec_ext.render())

    @unittest.skipUnless(HAS_NUMPY, "numpy not installed")
    def test_programmatic_gate_suite_and_math_primitives(self) -> None:
        suite = GateSuite(name="math_suite")
        suite.add(EvidenceLayer.CONTRACT, lambda: "ok", name="c1")
        suite.add(
            EvidenceLayer.SELF_CONSISTENCY,
            lambda: check_permutation_invariance(np.sum, np.array([1.0, 2.0, 3.0])),
            name="perm",
        )
        suite.add(
            EvidenceLayer.SELF_CONSISTENCY,
            lambda: check_idempotent(lambda x: np.clip(x, 0.0, 1.0), np.array([-2.0, 0.5, 3.0])),
            name="idem",
        )
        suite.add(
            EvidenceLayer.SELF_CONSISTENCY,
            lambda: check_conservation(lambda x: x[::-1], np.array([1.0, 2.0, 3.0]), np.sum),
            name="cons",
        )
        suite.add(EvidenceLayer.DEFINITION_ANCHOR, lambda: "anchor ok", name="a1")
        rec = suite.run()
        self.assertEqual(rec.decision, GateDecision.ACCEPT)


class TestCLIAndMCP(unittest.TestCase):
    def test_cli_subcommands_and_stdin_pipe(self) -> None:
        p_ver = subprocess.run(
            [sys.executable, "-m", "tokendiet", "--version"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(p_ver.returncode, 0)
        self.assertIn(__version__, p_ver.stdout)

        log_text = (REPO_ROOT / "examples" / "sample_train.log").read_text(encoding="utf-8")
        p_stdin = subprocess.run(
            [sys.executable, "-m", "tokendiet", "inspect", "-"],
            cwd=str(REPO_ROOT),
            input=log_text,
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(p_stdin.returncode, 0, msg=p_stdin.stderr)
        self.assertIn("val_loss=NaN", p_stdin.stdout)
        self.assertIn("-91.", p_stdin.stdout)

        p_init = subprocess.run(
            [sys.executable, "-m", "tokendiet", "init-gate", "examples/masked_attention.py"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(p_init.returncode, 0, msg=p_init.stderr)
        self.assertIn("@definition_anchor", p_init.stdout)

    def test_agent_skill_and_plugin_manifests_are_valid(self) -> None:
        skill_path = REPO_ROOT / "skills" / "tokendiet" / "SKILL.md"
        self.assertTrue(skill_path.exists())
        text = skill_path.read_text(encoding="utf-8")
        self.assertTrue(text.startswith("---\n"))
        self.assertIn("name: tokendiet", text)
        self.assertIn("description:", text)
        self.assertIn("When NOT to Use", text)

        plugin_json = json.loads((REPO_ROOT / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
        self.assertEqual(plugin_json["name"], "tokendiet")
        self.assertEqual(plugin_json["version"], __version__)
        hooks_json = json.loads((REPO_ROOT / "hooks" / "hooks.json").read_text(encoding="utf-8"))
        self.assertIn("PostToolUse", hooks_json["hooks"])

    def test_hook_gate_silent_noop_accept_and_blocking_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            # 1. File without sibling .gate.py -> silent exit 0
            plain_py = td / "plain.py"
            plain_py.write_text("x = 1\n", encoding="utf-8")
            p_noop = subprocess.run(
                [sys.executable, "-m", "tokendiet", "hook-gate"],
                cwd=str(REPO_ROOT),
                input=json.dumps({"tool_name": "Edit", "tool_input": {"file_path": str(plain_py)}}),
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(p_noop.returncode, 0)
            self.assertEqual(p_noop.stdout.strip(), "")
            self.assertEqual(p_noop.stderr.strip(), "")

            # 2. File with sibling .gate.py passing -> exit 0
            mod_py = td / "calc.py"
            mod_py.write_text("def double(x):\n    return x * 2\n", encoding="utf-8")
            gate_py = td / "calc.gate.py"
            gate_py.write_text(
                "from calc import double\n"
                "from tokendiet.gate import contract, self_consistency, definition_anchor\n"
                "@contract\ndef c1(): assert isinstance(double(2), int)\n"
                "@self_consistency\ndef c2(): assert double(2 + 3) == double(2) + double(3)\n"
                "@definition_anchor\ndef c3(): assert double(5) == 10\n",
                encoding="utf-8",
            )
            p_pass = subprocess.run(
                [sys.executable, "-m", "tokendiet", "hook-gate"],
                cwd=str(REPO_ROOT),
                input=json.dumps({"tool_name": "Write", "tool_input": {"file_path": str(mod_py)}}),
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(p_pass.returncode, 0, msg=p_pass.stderr)
            self.assertIn("ACCEPT", p_pass.stdout)

            # 3. Broken edit -> exit 2 (blocking agent hook feedback on stderr)
            mod_py.write_text("def double(x):\n    return x * 3\n", encoding="utf-8")
            p_fail = subprocess.run(
                [sys.executable, "-m", "tokendiet", "hook-gate"],
                cwd=str(REPO_ROOT),
                input=json.dumps({"tool_name": "Edit", "tool_input": {"file_path": str(mod_py)}}),
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(p_fail.returncode, 2)
            self.assertIn("Decision: FAIL", p_fail.stderr)

    def test_mcp_stdio_roundtrip(self) -> None:
        reqs = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "tokendiet_inspect",
                    "arguments": {"path": str(REPO_ROOT / "examples" / "sample_train.log")},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "tokendiet_zoom",
                    "arguments": {
                        "path": str(REPO_ROOT / "tokendiet" / "cli.py"),
                        "symbol": "_cmd_zoom",
                        "with_deps": True,
                    },
                },
            },
        ]
        stdin_payload = "\n".join(json.dumps(r) for r in reqs) + "\n"
        proc = subprocess.run(
            [sys.executable, "-m", "tokendiet", "mcp"],
            cwd=str(REPO_ROOT),
            input=stdin_payload,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        replies = [json.loads(ln) for ln in proc.stdout.strip().splitlines() if ln.strip()]
        self.assertEqual(len(replies), 4)
        self.assertEqual(replies[0]["result"]["serverInfo"]["name"], "tokendiet")
        self.assertEqual(replies[0]["result"]["serverInfo"]["version"], __version__)
        tool_names = [t["name"] for t in replies[1]["result"]["tools"]]
        self.assertEqual(
            tool_names,
            ["tokendiet_inspect", "tokendiet_zoom", "tokendiet_run_cmd", "tokendiet_gate"],
        )
        # Ensure MCP inspect description steers agents toward native grep for known symbol searches
        inspect_desc = replies[1]["result"]["tools"][0]["description"]
        self.assertIn("grep", inspect_desc)
        self.assertFalse(replies[2]["result"]["isError"])
        self.assertIn("tokendiet_inspect", replies[2]["result"]["content"][0]["text"])
        self.assertFalse(replies[3]["result"]["isError"])
        self.assertIn("1-HOP LOCAL DEPENDENCIES", replies[3]["result"]["content"][0]["text"])


if __name__ == "__main__":
    unittest.main()
