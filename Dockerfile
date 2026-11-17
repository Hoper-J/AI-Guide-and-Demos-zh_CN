ARG BASE_IMAGE=nvidia/cuda:12.6.3-devel-ubuntu24.04
FROM ${BASE_IMAGE}

ARG APT_MIRROR=mirrors.tuna.tsinghua.edu.cn
ARG DEBIAN_FRONTEND=noninteractive

ENV TZ=Asia/Shanghai \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8

RUN rm -f /etc/apt/sources.list.d/cuda*.list \
 && if [ -n "$APT_MIRROR" ]; then \
      sed -i "s@http://archive.ubuntu.com@http://${APT_MIRROR}@g; s@http://security.ubuntu.com@http://${APT_MIRROR}@g" /etc/apt/sources.list.d/ubuntu.sources; \
    fi \
 && apt-get update \
 && apt-get install -y --no-install-recommends \
      python3.12 python3.12-dev python3.12-venv \
      build-essential cmake ninja-build pkg-config libssl-dev \
      git git-lfs wget curl ca-certificates aria2 openssh-client \
      sudo zsh zsh-autosuggestions zsh-syntax-highlighting zoxide \
      vim nano zip unzip jq htop tmux screen tree rsync lsof \
      iputils-ping iproute2 net-tools \
      ffmpeg libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

ARG PYPI_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
ARG UV_VERSION=0.13.7

RUN python3.12 -m venv /opt/uv \
 && /opt/uv/bin/pip install --no-cache-dir -i "$PYPI_INDEX" "uv==${UV_VERSION}" \
 && ln -s /opt/uv/bin/uv /usr/local/bin/uv

ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_HTTP_TIMEOUT=300

WORKDIR /opt/project
COPY pyproject.toml uv.lock ./

# PyTorch 的 CUDA 版本（cu126 或 cu128），RTX 50 系列显卡需要 cu128，同时将基础镜像换成 CUDA 12.8
ARG TORCH_CUDA=cu126

# gptqmodel 免隔离构建，需要先装好 torch
# llama-cpp-python 从源码编译，关闭 GGML_NATIVE 后不再针对构建机的 CPU 优化，镜像换到其他机器上也能运行
RUN --mount=type=cache,target=/root/.cache/uv \
    CMAKE_ARGS="-DGGML_NATIVE=OFF" uv sync --frozen --extra "$TORCH_CUDA" --no-install-project --no-install-package gptqmodel

# 默认不编译 gptqmodel 的 CUDA 扩展（取值 0 或 1），开启时用后两个参数指定 GPU 架构和并行数
ARG GPTQMODEL_CUDA_EXT=0
ARG CUDA_ARCH_LIST="7.5;8.0;8.6;8.9;9.0"
ARG MAX_JOBS=1

# 不使用缓存，修改上面的参数后才会重新编译
RUN BUILD_CUDA_EXT="${GPTQMODEL_CUDA_EXT:-0}" GPTQMODEL_FORCE_BUILD=1 \
    uv sync --frozen --extra "$TORCH_CUDA" --no-install-project --no-cache

RUN /opt/venv/bin/python -m ipykernel install --sys-prefix --name ai --display-name "ai"

# sudo 默认的搜索路径不包含 /opt/venv/bin
RUN echo 'Defaults secure_path="/opt/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"' > /etc/sudoers.d/venv-path \
 && chmod 440 /etc/sudoers.d/venv-path \
 && printf '%s\n' \
      'HISTFILE=~/.zsh_history' \
      'HISTSIZE=10000' \
      'SAVEHIST=10000' \
      'PROMPT="%F{cyan}%~%f %# "' \
      'autoload -Uz compinit && compinit' \
      'source /usr/share/zsh-autosuggestions/zsh-autosuggestions.zsh' \
      'eval "$(zoxide init zsh)"' \
      'source /usr/share/zsh-syntax-highlighting/zsh-syntax-highlighting.zsh' > /root/.zshrc

ARG HF_ENDPOINT=https://hf-mirror.com
# hf-mirror 不代理 Xet 存储
ARG HF_HUB_DISABLE_XET=1

ENV VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    SHELL=/bin/zsh \
    PIP_INDEX_URL=$PYPI_INDEX \
    HF_ENDPOINT=$HF_ENDPOINT \
    HF_HUB_DISABLE_XET=$HF_HUB_DISABLE_XET \
    GRADIO_SERVER_NAME=0.0.0.0

# 跳过基础镜像对宿主机驱动版本的检查
ENV NVIDIA_DISABLE_REQUIRE=1

WORKDIR /workspace
EXPOSE 8888 7860
CMD ["zsh"]
