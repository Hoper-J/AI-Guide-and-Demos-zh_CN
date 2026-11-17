# /// script
# requires-python = "==3.12.*"
# dependencies = []
# ///
# ===============================================================
# 根据系统和显卡选择合适的 PyTorch 版本，然后同步项目依赖
#
# 使用方法：
#   uv run setup_env.py                # 检测后执行 uv sync
#   uv run setup_env.py --extra cu128  # 手动选择 CUDA 12.8 版
#   uv run setup_env.py --dry-run      # 只查看检测结果、将要执行的命令和推荐的 Docker 镜像
#   python3 setup_env.py --dry-run     # 没有安装 uv 时也可以查看
#
# 其余参数会原样传给 uv sync，例如：uv run setup_env.py --frozen
#
# 脚本只用到标准库，开头声明的 Python 版本与项目保持一致，这样 uv 不需要额外下载其他版本的 Python
# ===============================================================

import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
PROJECT_PYTHON = "3.12"
IMAGE = "hoperj/quickstart:dl-torch2.7.1-cuda{}-cudnn9-devel"

# 各系统安装 C++ 编译器的方法
COMPILER_HINTS = {
    "windows": "安装 Visual Studio 生成工具并勾选“使用 C++ 的桌面开发”",
    "linux": "安装编译工具（Ubuntu 下执行 sudo apt install build-essential）",
    "macos": "执行 xcode-select --install 安装命令行工具",
}

# 安装完成后检查 PyTorch 能否使用显卡
CHECK_CODE = """
import torch
if torch.cuda.is_available():
    device = torch.cuda.get_device_name(0)
elif torch.backends.mps.is_available():
    device = "MPS"
else:
    device = "CPU"
print(f"PyTorch {torch.__version__}，使用设备：{device}")
"""


def parse_version(text):
    """
    将版本号转换为整数元组，便于比较大小。

    参数:
        text (str): 形如 "8.6" 或 "610.88" 的版本号

    返回:
        tuple: 例如 (8, 6)，无法解析时返回 None
    """
    try:
        return tuple(int(part) for part in text.split("."))
    except ValueError:
        return None


def format_version(version):
    """将整数元组形式的版本号还原为字符串。"""
    return ".".join(str(part) for part in version) if version else "未知"


def detect_gpus():
    """
    通过 nvidia-smi 获取 NVIDIA 显卡的信息。

    返回:
        list: 每张显卡的 (名称, 计算能力, 驱动版本)，计算能力形如 (8, 6)，驱动版本保留原始字符串，
            没有显卡或驱动时返回空列表
    """
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return []
    try:
        result = subprocess.run(
            [exe, "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if result.returncode != 0:
        return []
    gpus = []
    for line in result.stdout.decode("utf-8", "replace").splitlines():
        # 显卡名称中可能有逗号，所以从右边切分
        fields = [field.strip() for field in line.rsplit(",", 2)]
        if len(fields) == 3:
            name, cap, driver = fields
            gpus.append((name, parse_version(cap), driver))
    return gpus


def choose_torch(system, machine, gpus, requested=None):
    """
    根据系统和显卡选择 PyTorch 版本。

    PyPI 上的 PyTorch 只有 Linux x86_64 版带 CUDA（12.6），支持 GTX 900 系列到 RTX 40 系列等显卡，
    Windows 和 ARM 版都是 CPU 版。CUDA 12.8 版（cu128）在 Linux 上支持 GTX 16 系列到 RTX 50 系列等显卡，
    Windows 版还额外支持 GTX 900 和 GTX 10 系列。

    参数:
        system (str): 操作系统，取值为 "linux"、"windows" 或 "macos"
        machine (str): CPU 架构，例如 "x86_64"、"amd64" 或 "arm64"
        gpus (list): detect_gpus() 的返回值
        requested (str): 手动指定的依赖组，未指定时根据显卡选择

    返回:
        tuple: (extra, PyTorch 版本说明, 提示列表)，extra 为 None 时使用默认安装
    """
    notes = []
    if system == "macos":
        version = parse_version(platform.mac_ver()[0])
        if machine != "arm64" or (version and version < (14,)):
            notes.append("项目锁定的 bitsandbytes 需要 Apple Silicon 和 macOS 14 及以上版本")
        if requested == "cu128":
            notes.append("macOS 无法安装 CUDA 版 PyTorch，请去掉 --extra cu128")
            return requested, "CUDA 12.8 版", notes
        return requested, "官方默认版本（支持 MPS）", notes
    if system == "linux" and machine in ("aarch64", "arm64"):
        notes.append("项目锁定的 triton 没有 Linux ARM64 版，请使用默认的 CPU 版 PyTorch")
        return requested, "CUDA 12.8 版" if requested == "cu128" else "CPU 版", notes

    default_has_cuda = system == "linux" and machine in ("x86_64", "amd64")
    caps = [cap for _, cap, _ in gpus if cap]
    unknown = [name for name, cap, _ in gpus if not cap]
    if unknown:
        notes.append(f"无法读取以下显卡的计算能力，请核对所选版本：{', '.join(unknown)}。RTX 50 系列需要 --extra cu128")
    oldest = min(caps) if caps else None
    if oldest and oldest < (5, 0):
        notes.append("Kepler 及更早的显卡已不受 PyTorch 支持")

    # 只在计算能力缺失时通过型号识别 RTX 5050 到 5090，避免误判专业卡 RTX 5000。
    needs_cu128 = any(cap >= (10, 0) for cap in caps) or any(
        re.search(r"\bRTX\s+50[5-9]0\b", name, re.I) for name in unknown
    )
    extra = requested
    if not requested and (needs_cu128 or (system == "windows" and oldest and oldest >= (5, 0))):
        extra = "cu128"
    if extra == "cu128":
        label = "CUDA 12.8 版"
        if default_has_cuda and oldest and oldest < (7, 5):
            notes.append("Linux 版 CUDA 12.8 的 PyTorch 不支持计算能力低于 7.5 的显卡")
    else:
        label = "CUDA 12.6 版" if default_has_cuda else "CPU 版"
        if needs_cu128:
            notes.append("当前显卡需要 CUDA 12.8 版 PyTorch，请使用 --extra cu128")
    if default_has_cuda or extra == "cu128":
        note = driver_note(extra, gpus)
        if note:
            notes.append(note)
    return extra, label, notes


def driver_note(extra, gpus):
    """
    检查驱动版本是否满足所选 PyTorch 的要求。

    返回:
        str: 驱动版本偏低时的提示，满足要求或未检测到驱动时返回 None
    """
    drivers = []
    for _, _, text in gpus:
        version = parse_version(text)
        if version:
            drivers.append((version, text))
    if not drivers:
        return None
    cuda, required = ("12.8", 570) if extra == "cu128" else ("12.6", 560)
    oldest, text = min(drivers)
    if oldest < (required,):
        return f"当前驱动版本为 {text}，CUDA {cuda} 版的 PyTorch 建议使用 {required} 及以上的驱动"
    return None


def choose_image(system, machine, gpus):
    """
    推荐 Docker 镜像的标签。

    返回:
        tuple: (镜像名, 说明)，不适合使用镜像时镜像名为 None
    """
    if system == "macos":
        return None, "macOS 上的 Docker 无法使用显卡，建议直接使用 uv 配置的环境"
    if machine not in ("x86_64", "amd64"):
        return None, "镜像只提供 x86_64 版本"
    if not gpus:
        return None, "未检测到 NVIDIA 显卡，请先通过 nvidia-smi 检查显卡和驱动"
    caps = [cap for _, cap, _ in gpus]
    if not all(caps):
        return None, "无法读取所有显卡的计算能力，请根据 README 中的显卡型号选择镜像"
    if min(caps) < (5, 0):
        return None, "镜像中的 PyTorch 不支持计算能力低于 5.0 的显卡"
    # Windows 上的 Docker 也使用 Linux 版 PyTorch
    if max(caps) >= (10, 0):
        if min(caps) < (7, 5):
            return None, "没有同时支持这些显卡的镜像，请按显卡分别选择镜像，并用 --gpus 指定对应的显卡"
        return IMAGE.format("12.8"), None
    return IMAGE.format("12.6"), None


def package_installed(module):
    """
    检查项目环境中是否已经安装了某个包。

    参数:
        module (str): 包的导入名，例如 "torch"、"llama_cpp"

    返回:
        bool: 已安装时返回 True
    """
    env_dir = PROJECT_DIR / (os.environ.get("UV_PROJECT_ENVIRONMENT") or ".venv")
    # Python 版本不匹配时 uv 会重建环境，旧环境中的包不能用于此次构建。
    try:
        config = (env_dir / "pyvenv.cfg").read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return False
    version = re.search(r"^version(?:_info)?\s*=\s*(\d+\.\d+)\b", config, re.MULTILINE)
    if not version or version.group(1) != PROJECT_PYTHON:
        return False
    lib = env_dir / "Lib" if os.name == "nt" else env_dir / "lib" / f"python{PROJECT_PYTHON}"
    return (lib / "site-packages" / module / "__init__.py").is_file()


def has_cxx_compiler(system):
    """
    检查是否有可用的 C++ 编译器，llama-cpp-python 需要从源码编译。

    参数:
        system (str): 操作系统，取值为 "linux"、"windows" 或 "macos"

    返回:
        bool: 找到编译器时返回 True
    """
    if system != "windows":
        return any(shutil.which(name) for name in ("c++", "g++", "clang++"))
    if shutil.which("cl"):
        return True
    # 通过 vswhere 查找安装了 C++ 生成工具的 Visual Studio
    vswhere = os.path.join(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
                           "Microsoft Visual Studio", "Installer", "vswhere.exe")
    if not os.path.exists(vswhere):
        return False
    try:
        result = subprocess.run(
            [vswhere, "-latest", "-products", "*", "-requires",
             "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return bool(result.stdout.strip())


def main():
    parser = argparse.ArgumentParser(
        allow_abbrev=False,
        description="根据系统和显卡选择合适的 PyTorch 版本，然后执行 uv sync，其余参数会原样传给 uv sync。"
    )
    parser.add_argument("--dry-run", action="store_true", help="只查看检测结果和将要执行的命令，不进行安装")
    parser.add_argument("--extra", action="append", choices=("cu126", "cu128"), help="手动选择 PyTorch 依赖组")
    argv = sys.argv[1:]
    if "--" in argv:
        argv.remove("--")
    args, uv_args = parser.parse_known_args(argv)
    if args.extra and len(set(args.extra)) > 1:
        parser.error("cu126 和 cu128 只能选择其中一个")

    if sys.platform == "win32":
        system, system_label = "windows", "Windows"
    elif sys.platform == "darwin":
        system, system_label = "macos", "macOS"
    else:
        system, system_label = "linux", "Linux"
    machine = platform.machine().lower()
    gpus = detect_gpus()

    requested = args.extra[0] if args.extra else None
    extra, label, notes = choose_torch(system, machine, gpus, requested)
    image, image_note = choose_image(system, machine, gpus)

    sync = ["sync"] + (["--extra", extra] if extra else []) + uv_args
    skip_llama = not package_installed("llama_cpp") and not has_cxx_compiler(system)
    if skip_llama:
        sync += ["--no-install-package", "llama-cpp-python"]
        notes.append(f"未检测到 C++ 编译器，暂时跳过 llama-cpp-python（GGUF 相关的内容会用到），{COMPILER_HINTS[system]}后重新运行本脚本即可补装")
    steps = [sync]
    if not package_installed("torch"):
        # gptqmodel 构建时需要用到 torch，全新环境先安装其余依赖
        steps.insert(0, sync + ["--no-install-package", "gptqmodel"])

    print(f"系统：{system_label} {machine}")
    if gpus:
        for name, cap, driver in gpus:
            print(f"显卡：{name}（计算能力 {format_version(cap)}，驱动 {driver}）")
    else:
        print("显卡：未检测到 NVIDIA 显卡")
    print(f"PyTorch：{label}")
    print(f"Docker 镜像：{image or image_note}")
    for line in notes:
        print(f"提示：{line}")
    for step in steps:
        print("将执行：uv " + " ".join(step))
    if args.dry_run:
        return 0

    uv = os.environ.get("UV") or shutil.which("uv")
    if uv is None:
        print("未找到 uv，请先参考 README 安装 uv")
        return 1
    env = dict(os.environ)
    # 通过 uv run 运行时，VIRTUAL_ENV 指向脚本自己的临时环境，传下去会让 uv sync 发出警告
    env.pop("VIRTUAL_ENV", None)
    # 与 Dockerfile 一致：gptqmodel 不编译 CUDA 扩展（否则需要 CUDA 工具链），也不从 GitHub 下载预编译包
    env.setdefault("BUILD_CUDA_EXT", "0")
    env.setdefault("GPTQMODEL_FORCE_BUILD", "1")
    # uv 默认 30 秒无响应就判定下载超时，从 PyTorch 官方源下载时容易触发
    env.setdefault("UV_HTTP_TIMEOUT", "300")
    for step in steps:
        print(f"\n>>> uv {' '.join(step)}", flush=True)
        returncode = subprocess.call([uv] + step, cwd=PROJECT_DIR, env=env)
        if returncode != 0:
            print(f"\nuv sync 执行失败（返回码 {returncode}）")
            return returncode

    print()
    returncode = subprocess.call([uv, "run", "--no-sync", "python", "-c", CHECK_CODE], cwd=PROJECT_DIR, env=env)
    if returncode != 0:
        print(f"PyTorch 环境检查失败（返回码 {returncode}）")
        return returncode
    if extra == "cu128" or skip_llama:
        # uv run 默认会先执行一次 uv sync，把 PyTorch 换回默认版本，或者尝试编译被跳过的 llama-cpp-python
        print("注意：当前环境与项目的默认配置不同，之后请先激活虚拟环境再执行命令，或者使用 uv run --no-sync，否则 uv run 会按默认配置重新同步环境。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
