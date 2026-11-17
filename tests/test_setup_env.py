"""用标准库测试环境配置脚本，无需安装 PyTorch 或连接显卡。"""

import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import setup_env


class SetupEnvTests(unittest.TestCase):
    def run_setup(self, *args, gpus=(), platform="linux", compiler=True, results=(0, 0, 0)):
        """模拟全新环境，记录两次同步和最后自检的命令。"""
        output = io.StringIO()
        with (
            patch.object(setup_env.sys, "argv", ["setup_env.py", *args]),
            patch.object(setup_env.sys, "platform", platform),
            patch.object(setup_env.platform, "machine", return_value="AMD64"),
            patch.object(setup_env, "detect_gpus", return_value=gpus),
            patch.object(setup_env, "package_installed", return_value=False),
            patch.object(setup_env, "has_cxx_compiler", return_value=compiler),
            patch.dict(os.environ, {"UV": "uv"}),
            patch.object(setup_env.subprocess, "call", side_effect=results) as call,
            redirect_stdout(output),
        ):
            code = setup_env.main()
        return code, [item.args[0] for item in call.call_args_list], output.getvalue()

    def test_propagate_failures(self):
        for results in [(5,), (0, 4), (0, 0, 3)]:
            with self.subTest(results=results):
                code, commands, _ = self.run_setup(results=results)
                self.assertEqual(code, results[-1])
                self.assertEqual(len(commands), len(results))

    def test_windows_without_compiler(self):
        gpu = ("NVIDIA GeForce RTX 3060", (8, 6), "610.88")
        code, commands, output = self.run_setup("--frozen", gpus=[gpu], platform="win32", compiler=False)
        self.assertEqual(code, 0)
        sync = ["uv", "sync", "--extra", "cu128", "--frozen", "--no-install-package", "llama-cpp-python"]
        self.assertEqual(commands[0], sync + ["--no-install-package", "gptqmodel"])
        self.assertEqual(commands[1], sync)
        self.assertEqual(commands[2][:4], ["uv", "run", "--no-sync", "python"])
        self.assertIn("cuda12.6-", output)

    def test_manual_extra_keeps_driver_and_sync_warnings(self):
        gpu = ("RTX 4090", (8, 9), "560.42")
        for args in [("--extra", "cu128"), ("--extra=cu128",)]:
            with self.subTest(args=args):
                _, commands, output = self.run_setup(*args, gpus=[gpu])
                self.assertEqual(" ".join(commands[1]).replace("=", " "), "uv sync --extra cu128")
                self.assertIn("570", output)
                self.assertIn("uv run --no-sync", output)

    def test_manual_cu126_overrides_automatic_selection(self):
        gpus = [("GTX 1080", (6, 1), "565.01"), ("RTX 5090", (12, 0), "565.01")]
        _, commands, output = self.run_setup("--extra", "cu126", gpus=gpus)
        self.assertEqual(commands[1], ["uv", "sync", "--extra", "cu126"])
        self.assertIn("PyTorch：CUDA 12.6 版", output)
        self.assertIn("需要 CUDA 12.8", output)
        self.assertNotIn("优先保证新显卡", output)
        self.assertNotIn("570", output)

    def test_partial_capabilities(self):
        gpus = [("RTX 4090", (8, 9), "575.01"), ("RTX 5090", None, "575.01")]
        _, commands, output = self.run_setup("--dry-run", gpus=gpus)
        self.assertFalse(commands)
        self.assertIn("将执行：uv sync --extra cu128", output)
        self.assertIn("无法读取以下显卡的计算能力", output)
        self.assertNotIn("hoperj/quickstart", output)

    def test_rtx_5000_is_not_a_geforce_50_series_card(self):
        gpu = ("NVIDIA RTX 5000 Ada Generation", None, "575.01")
        extra, _, _ = setup_env.choose_torch("linux", "x86_64", [gpu])
        self.assertIsNone(extra)

    def test_automatic_selection(self):
        for system, cap, extra, image in [
            ("linux", (8, 9), None, "12.6"),
            ("linux", (12, 0), "cu128", "12.8"),
            ("windows", (6, 1), "cu128", "12.6"),
            ("windows", (12, 0), "cu128", "12.8"),
        ]:
            with self.subTest(system=system, cap=cap):
                gpus = [("NVIDIA GPU", cap, "575.01")]
                self.assertEqual(setup_env.choose_torch(system, "x86_64", gpus)[0], extra)
                self.assertEqual(setup_env.choose_image(system, "x86_64", gpus)[0], setup_env.IMAGE.format(image))

    def test_linux_arm(self):
        gpu = ("NVIDIA GPU", (9, 0), "575.01")
        extra, label, notes = setup_env.choose_torch("linux", "aarch64", [gpu])
        self.assertIsNone(extra)
        self.assertIn("CPU", label)
        self.assertIn("triton", " ".join(notes))

    def test_existing_environment_must_match_project_python(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"UV_PROJECT_ENVIRONMENT": folder}):
            root = Path(folder)
            for version in ("3.11", "3.12"):
                (root / "pyvenv.cfg").write_text(f"version_info = {version}.0\n")
                lib = Path("Lib") if os.name == "nt" else Path("lib", f"python{version}")
                module = root / lib / "site-packages" / "torch"
                module.mkdir(parents=True, exist_ok=True)
                (module / "__init__.py").touch()
                self.assertEqual(setup_env.package_installed("torch"), version == "3.12")
