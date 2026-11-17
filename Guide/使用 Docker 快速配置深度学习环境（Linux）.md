# 使用 Docker 快速配置深度学习环境（Linux）

> 深度学习环境的配置过于繁琐，所以我制作了一个基础的镜像，希望可以帮助你节省时间。镜像和本地环境使用同一份 `pyproject.toml` 和 `uv.lock`，你可以直接拉取镜像，也可以使用仓库根目录的 [Dockerfile](../Dockerfile) 在本地构建。
>
> 如果你已经配置好了Docker，只需两行命令即可完成深度学习环境的搭建。对于没有 Docker 的同学，也不用担心，本文将提供详细的安装指引，帮助你一步步完成环境配置（仅介绍命令行的配置和安装，图形界面的逻辑是一致的）。
>
> P.S. 命令在 Ubuntu 18.04/20.04/22.04 下可以顺利执行，其余系统可通过文内链接跳转安装。

## 目录

- [镜像介绍](#镜像介绍)

- [快速配置环境（两行命令）](#快速配置环境两行命令)
  - [1. 获取镜像（二选一）](#1-获取镜像二选一)
    - [拉取镜像](#拉取镜像)
    - [本地构建](#本地构建)
  - [2. 运行容器](#2-运行容器)
- [安装 Docker Engine](#安装-docker-engine)
  - [卸载旧版本](#卸载旧版本)
  - [使用 apt 仓库安装](#使用-apt-仓库安装)
- [GPU 驱动安装](#gpu-驱动安装)
- [安装 NVIDIA Container Toolkit](#安装-nvidia-container-toolkit)
- [拉取并运行深度学习 Docker 镜像](#拉取并运行深度学习-docker-镜像)

## 镜像介绍

镜像通过仓库根目录的 [Dockerfile](../Dockerfile) 构建，使用 uv 按照 `pyproject.toml` 和 `uv.lock` 安装依赖：

- **基础环境**：Ubuntu 24.04、CUDA 12.6 或 12.8（包含 `nvcc`）、Python 3.12 和 PyTorch 2.7.1。
- **Python 环境**：位于 `/opt/venv`，进入容器后可以直接使用，并注册了名为 `ai` 的 Jupyter 内核。
- **常用工具**：预装了 `sudo`、`git`、`wget`、`curl`、`aria2`、`jq`、`vim` 和 `tmux` 等常用工具，同时集成了 `zsh` 和一些实用的命令行插件（命令自动补全、语法高亮、以及目录跳转工具 `z`）。
- **国内源**：apt 和 pip 默认使用清华源，并预配置了 Hugging Face 的国内镜像地址。

镜像分为两个版本，根据显卡进行选择：

| 镜像标签                              | 适用显卡                                                | 驱动版本   |
| ------------------------------------- | ------------------------------------------------------- | ---------- |
| `dl-torch2.7.1-cuda12.6-cudnn9-devel` | GTX 10 系列 ~ RTX 40 系列，以及 V100、T4、A100、H100 等 | 560 及以上 |
| `dl-torch2.7.1-cuda12.8-cudnn9-devel` | GTX 16 系列 ~ RTX 50 系列，以及 T4、A100、H100 等       | 570 及以上 |

RTX 50 系列显卡只能使用 CUDA 12.8 版，GTX 10 系列和 V100 只能使用 CUDA 12.6 版，两个版本都支持的显卡推荐使用 CUDA 12.6 版。更老的 GTX 900 系列也可以使用 CUDA 12.6 版运行 PyTorch，但 bitsandbytes 和 gptqmodel 这两个量化库不支持。

下文以 CUDA 12.6 版为例。如果使用 CUDA 12.8 版，拉取镜像和运行容器时只需将标签中的 `cuda12.6` 替换为 `cuda12.8`。如果是在本地构建，请使用下方 [本地构建](#本地构建) 中对应的命令，因为修改标签并不会改变镜像中的 CUDA 和 PyTorch 版本。

**链接**：

- [quickstart](https://hub.docker.com/repository/docker/hoperj/quickstart/general)，位于 Docker Hub，对应于下方的 pull 命令。
- [Dockerfile](../Dockerfile)，对应于下方的本地构建。

> [!note]
>
> 旧版的 **base** 和 **dl** 镜像（基于 PyTorch 2.5.1 和 Python 3.11）已经停止更新，与项目当前的依赖版本不一致，不再推荐使用。

## 快速配置环境（两行命令）

> 如果遇到报错，查阅《[Docker 基础命令介绍和常见报错解决](../Guide/Docker%20基础命令介绍和常见报错解决.md#解决常见报错)》。

### 1. 获取镜像（二选一）

假设你已经安装并配置好了 Docker，那么只需两行命令即可完成深度学习的环境配置，拉取镜像，然后运行容器。下面的两条 `docker pull` 命令根据显卡选择其中一条执行即可。

#### 拉取镜像

```bash
sudo docker pull hoperj/quickstart:dl-torch2.7.1-cuda12.6-cudnn9-devel

# RTX 50 系列显卡拉取 CUDA 12.8 版
sudo docker pull hoperj/quickstart:dl-torch2.7.1-cuda12.8-cudnn9-devel
```

国内网络可以在镜像名前加上镜像站的地址进行拉取，然后重新打上原来的标签：

```bash
sudo docker pull docker.1ms.run/hoperj/quickstart:dl-torch2.7.1-cuda12.6-cudnn9-devel
sudo docker tag docker.1ms.run/hoperj/quickstart:dl-torch2.7.1-cuda12.6-cudnn9-devel hoperj/quickstart:dl-torch2.7.1-cuda12.6-cudnn9-devel
```

> [!note]
>
> 如果镜像有更新版本，可通过 `docker pull` 拉取最新镜像。

#### 本地构建

```bash
git clone https://github.com/Hoper-J/AI-Guide-and-Demos-zh_CN.git
cd AI-Guide-and-Demos-zh_CN
sudo docker build -t hoperj/quickstart:dl-torch2.7.1-cuda12.6-cudnn9-devel .
```

最好预留 30 GB 以上的磁盘空间。

如果使用 CUDA 12.8 版，将上面的 `sudo docker build` 命令换成下面这条，同时指定基础镜像和 PyTorch 的 CUDA 版本。这一版的 PyTorch 需要从 PyTorch 官方源下载，国内速度较慢，建议直接拉取镜像。

```bash
sudo docker build --build-arg BASE_IMAGE=nvidia/cuda:12.8.1-devel-ubuntu24.04 --build-arg TORCH_CUDA=cu128 -t hoperj/quickstart:dl-torch2.7.1-cuda12.8-cudnn9-devel .
```

如果拉取基础镜像超时，可以用 `--build-arg BASE_IMAGE` 指定镜像站中的基础镜像，下面两条命令根据显卡选择其中一条执行即可：

```bash
# CUDA 12.6
sudo docker build --build-arg BASE_IMAGE=docker.1ms.run/nvidia/cuda:12.6.3-devel-ubuntu24.04 -t hoperj/quickstart:dl-torch2.7.1-cuda12.6-cudnn9-devel .

# CUDA 12.8
sudo docker build --build-arg BASE_IMAGE=docker.1ms.run/nvidia/cuda:12.8.1-devel-ubuntu24.04 --build-arg TORCH_CUDA=cu128 -t hoperj/quickstart:dl-torch2.7.1-cuda12.8-cudnn9-devel .
```

### 2. 运行容器

镜像中不包含仓库代码，运行时需要将仓库挂载到容器中（本地构建时已经克隆过仓库，在仓库目录下直接运行即可）：

```bash
git clone https://github.com/Hoper-J/AI-Guide-and-Demos-zh_CN.git
cd AI-Guide-and-Demos-zh_CN
sudo docker run --gpus all -it --name ai --shm-size 8g \
  -p 127.0.0.1:8888:8888 -p 127.0.0.1:7860:7860 \
  -v "$(pwd)":/workspace \
  hoperj/quickstart:dl-torch2.7.1-cuda12.6-cudnn9-devel
```

其中，`-p` 将 Jupyter Lab 和 Gradio 的端口映射到主机的 `127.0.0.1`，方便在本机访问，`-v` 将仓库挂载到容器的工作目录 `/workspace`，`--shm-size` 为多进程加载数据提供足够的共享内存。

> 如果你是在远程服务器上运行容器，可以通过 SSH 将服务器上的 8888 和 7860 端口转发到本地，不需要对外开放这两个端口。

> [!tip]
>
> **常用操作提前看**：
>
> - **启动容器**：`docker start <容器名>`
> - **运行容器**：`docker exec -it <容器名> /bin/zsh`
>   - **容器内退出**：`Ctrl + D` 或 `exit`。
> - **停止容器**：`docker stop <容器名>`
> - **删除容器**：`docker rm <容器名>`

---

**如果还没有安装 Docker，继续阅读，可以根据实际情况通过目录快速跳转。**

## 安装 Docker Engine

> 对于图形界面来说，可以跳过下面的命令直接安装 Desktop 版本（其中会提供 Docker Engine），这是最简单的方法。根据系统访问：
>
> - [Linux](https://docs.docker.com/desktop/setup/install/linux/)
> - [Mac](https://docs.docker.com/desktop/setup/install/mac-install/)
> - [Windows](https://docs.docker.com/desktop/setup/install/windows-install/)
>
> 以下是命令行的安装命令，在 Ubuntu 上运行，其余系统参考[官方文档](https://docs.docker.com/engine/install)。

### 卸载旧版本

在安装 Docker Engine 之前，需要卸载所有有冲突的包，运行以下命令：

```bash
for pkg in docker.io docker-doc docker-compose docker-compose-v2 podman-docker containerd runc; do sudo apt-get remove $pkg; done
```

`apt-get` 可能会报告没有安装这些包，忽略即可。

注意，卸载 Docker 的时候，存储在 /var/lib/docker/ 中的镜像、容器、卷和网络不会被自动删除。如果你想从头开始全新安装，请阅读 [Uninstall Docker Engine 部分](https://docs.docker.com/engine/install/ubuntu/#uninstall-docker-engine)。

### 使用 `apt` 仓库安装

首次安装 Docker Engine 之前，需要设置 Docker 的 `apt` 仓库。

1. **设置 Docker 的 `apt` 仓库**

   ```bash
   # 添加 Docker 的官方 GPG 密钥：
   sudo apt-get update
   sudo apt-get install ca-certificates curl
   sudo install -m 0755 -d /etc/apt/keyrings
   sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
   sudo chmod a+r /etc/apt/keyrings/docker.asc
   
   # 将仓库添加到 Apt 源：
   echo \
     "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu \
     $(. /etc/os-release && echo "$VERSION_CODENAME") stable" | \
     sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
   sudo apt-get update
   ```

   > [!note]
   >
   > 如果你使用的是 Ubuntu 的衍生发行版，例如 Linux Mint，可能需要使用 `UBUNTU_CODENAME` 而不是 `VERSION_CODENAME`。
   >
   > 如果 `sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc` 执行失败，可以尝试以下命令：
   >
   > ```bash
   >sudo wget -qO- https://download.docker.com/linux/ubuntu/gpg | sudo tee /etc/apt/keyrings/docker.asc
   > ```


2. **安装 Docker 包**

   ```console
   sudo apt-get install docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
   ```

3. **通过运行 `hello-world` 镜像来验证安装是否成功**

   ```console
   sudo docker run hello-world
   ```

   这个命令会下载测试镜像并运行，如果你看到以下输出，那么恭喜你安装成功：
   
   ![image-20241113173220588](./assets/image-20241113173220588.png)

## GPU 驱动安装

如果需要使用 GPU 的话，先安装适用于你的系统的 NVIDIA GPU 驱动程序，访问任一链接进行：

- [NVIDIA CUDA Installation Guide for Linux](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/)
- [Official Drivers](https://www.nvidia.com/en-us/drivers/)

CUDA 12.6 版的镜像要求驱动为 560 及以上的版本，CUDA 12.8 版要求 570 及以上。

这部分配置文章很多，偷个懒 :) 就不开新环境演示了，下面讲点可能不同的。

## 安装 NVIDIA Container Toolkit

> 为了在 Docker 容器中使用 GPU，需要安装 NVIDIA Container Toolkit。
>
> 注意，我们现在不再需要安装 [nvidia-docker](https://github.com/NVIDIA/nvidia-docker?tab=readme-ov-file)，官方在 2023.10.20 指出其已被 [NVIDIA Container Toolkit](https://github.com/NVIDIA/nvidia-container-toolkit) 所取代，过去的配置命令可能已不再适用。

以下命令使用 Apt 完成，Yum 等其他命令访问参考链接：[Installing the NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html#installing-with-apt)。

1. **设置仓库和 GPG 密钥**

   设置 NVIDIA 的软件源仓库和 GPG 密钥，确保我们可以从官方源安装 NVIDIA Container Toolkit。

   ```bash
   curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg \
     && curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
       sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
       sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
   ```

2. **安装 NVIDIA Container Toolkit**

   ```bash
   sudo apt-get update
   sudo apt-get install -y nvidia-container-toolkit
   ```

3. **配置 Docker**

   使用 `nvidia-ctk` 工具将 NVIDIA 容器运行时配置为 Docker 的默认运行时。

   ```bash
   sudo nvidia-ctk runtime configure --runtime=docker
   ```

4. **重启 Docker**

   ```bash
   sudo systemctl restart docker
   ```

## 拉取并运行深度学习 Docker 镜像

> 现在可以拉取深度学习（[quickstart](https://hub.docker.com/repository/docker/hoperj/quickstart/general)）镜像，命令和之前一致，RTX 50 系列显卡将标签中的 `cuda12.6` 替换为 `cuda12.8`。

1. **拉取镜像**

   ```bash
   sudo docker pull hoperj/quickstart:dl-torch2.7.1-cuda12.6-cudnn9-devel
   ```

2. **运行镜像**

   ```bash
   sudo docker run --gpus all -it hoperj/quickstart:dl-torch2.7.1-cuda12.6-cudnn9-devel
   ```

3. **检查 GPU**

   在容器内运行：

   ```bash
   nvidia-smi
   ```

   如果正确显示代表成功。不过对于实际使用来说，还需要了解基础命令和报错的解决方法。使用 `Ctrl + D` 或者命令行输入 `exit` 并回车退出容器，继续阅读《[Docker 基础命令介绍和常见报错解决](../Guide/Docker%20基础命令介绍和常见报错解决.md)》。

