# PEAR 优化版推理服务

整个目录可复制到另一台同型机器。服务从 `models/NVFP4/` 加载主模型、tokenizer、官方聊天模板和视觉处理器，从 `models/DFlash2/` 加载草稿模型。`runtime/` 包含 Python、vLLM、PyTorch、FlashInfer、CUDA 编译工具、NUMA 工具、HTTP 入口，以及已编译的 SM120 FlashInfer 算子。迁移时请复制整个目录，Git 只保存启动代码、说明和校验清单。

## 从 GitHub 恢复服务

克隆后，把已验收服务包中的两个目录 `models/` 和 `runtime/` 放到仓库根目录。需要能读取制品的共享盘，或从有权限的机器取得这两个目录。制品合计约 34.2 GiB，另需本机磁盘用于解包和编译缓存。源码、清单、接口测试和原始验收结果均包含在 Git 仓库中。

```bash
git clone git@github.com:songshuguifish/pear-optimized-service.git
cd pear-optimized-service
# PEAR_ARTIFACT_DIR 指向含 models/ 和 runtime/ 的已验收服务包
cp -a -- "${PEAR_ARTIFACT_DIR:?}/models" "$PEAR_ARTIFACT_DIR/runtime" .
(cd runtime && sha256sum -c ../runtime.sha256)
./serve.sh --verify-models
```

## 启动

适用环境为 Linux x86-64，实测宿主为 Ubuntu 24.04、NVIDIA 驱动 580.126.20 和 RTX PRO 5000 Blackwell 72 GB。宿主需要 NVIDIA 驱动及可见的 GPU、系统 C/C++ 编译器、可用的共享内存，以及允许 NUMA 绑核和内存绑定。每四卡一组，组内位于同一 NUMA 节点。

```bash
./serve.sh --check
./serve.sh --gpus 0,1,2,3,4,5,6,7 --port 8000 --prefix-cache-retention-interval 6656
```

四卡可使用 `--gpus 0,1,2,3`。八卡启动两个独立 TP4 副本，客户端统一连接 `http://127.0.0.1:8000/v1`。对 VPC 内调用方提供服务时，用 `--host 0.0.0.0` 绑定节点网卡，并使用部署侧的访问控制。每个副本还需空闲的本机端口，八卡默认使用 8001、8002 和从 8100、8200 起的引擎通信端口。

首次启动会校验并解包运行时，之后复用按 SHA-256 标识的本机缓存。可通过 `PEAR_RUNTIME_CACHE` 指定可执行的本机磁盘目录，另需预留 JIT 编译缓存空间。可用 `./serve.sh --verify-models` 对模型文件逐一校验。两个上游 checkpoint 的固定 revision 和文件校验值见 `models.lock.json`。

## 换 harness 或仿真环境

普通客户端向 `POST /v1/chat/completions` 提交有序的 `messages`。同一个 user 消息可包含多个 `image_url`，支持 PNG/JPEG data URL，也可跨消息携带历史图片。客户端负责决定发送哪些观测，服务负责分词、套用 PEAR 模板、编码图像和生成。模型名为 `Qwen3.8-27B-PEAR`。需要固定推理档位时，可发送 `"chat_template_kwargs":{"reasoning_effort":"xhigh"}`；上下文和动作的构造由各 harness 决定。

```json
{
  "model": "Qwen3.8-27B-PEAR",
  "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,<第一张图>"}},
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,<第二张图>"}},
    {"type": "text", "text": "分别描述两张图。"}
  ]}],
  "chat_template_kwargs": {"reasoning_effort": "xhigh"},
  "stream": true
}
```

- `POST /tokenize`、`POST /detokenize` 提供服务器端分词和解码。已有 PEAR harness 可继续使用 `POST /inference/v1/generate` 提交原始 token 和图像，保留逐请求采样参数和硬 token 屏蔽。
- 一个请求中的文本、全部图像展开后的视觉 token 和输出共享 262,144 token 的窗口。`--max-images` 可降低每个请求的图片数量上限，实际可用张数取决于分辨率、历史和输出预算。
- 多轮客户端可在同一会话的各请求设置相同的 `X-PEAR-Session` 请求头，网关据此选择同一健康副本，便于复用前缀和图像缓存。省略时在健康副本间轮询。只发送图片 UUID 的客户端需要保留原图，用于缓存驱逐或副本重启后补传。
- `GET /health` 检查可用性，`GET /v1/models` 查询模型。启动完毕后，用下列命令从任意有 Python 3 的机器测试。测试会生成图片，校验服务端分词往返、原始 token 屏蔽、图像顺序和流式结束信号。

```bash
python3 smoke.py --url http://127.0.0.1:8000 --images 64
```

## 固定的优化配置

采用八卡实验选中的 NVFP4 主模型、FP8 E4M3 KV cache 和 DFlash2，每步提议 7 个 token。每个 TP4 副本配置 64 个序列槽位、8,192 个批调度 token、90% GPU 显存利用率，并启用 FlashInfer PCIe IPC all-reduce。该组合使用 vLLM 0.34.0、PyTorch 2.14.0 和 FlashInfer 0.7.3，NVFP4 GEMM、attention 和 GDN prefill 走该版本实测的 FlashInfer 路径。

## TI-ONE 单节点部署

线上配置使用 1 个 Pod，分配 8 张 RTX PRO 5000 72 GB、64 vCPU 和 384 GiB 内存。把含有 `serve.sh`、`models/` 和 `runtime/` 的目录挂为 CFS 卷根目录。容器入口按固定的 `runtime.sha256` 指纹找到服务包，在本机 `/tmp/pear-optimized-runtime` 解包，然后启动统一网关。服务监听 8000 端口，HTTP 健康检查路径为 `/health`。评测通过启用鉴权的 VPC 入口访问。

上一次 2,000 局全量评测在前 164 局评分后，将两个 TP4 的混合缓存检查点间隔从 0 调为 6,656 token。当前部署复用该轮结束时的服务端，物理块为 1,664 token，GDN 缓存为 `align`，KV 为 `fp8_e4m3`。启动器使用 vLLM 默认调度。生产命令和启动文件指纹见 [TI-ONE 部署清单](deploy/affinity32-retention6656.json)。较早的 [双副本亲和验证](deploy/affinity32-validation.json) 记录了切换间隔前的启动器。

在仓库根目录执行以下命令会校验部署文件，并输出 TI-ONE 的 `CommandBase64` 值。命令内联了按运行时指纹定位挂载卷的入口。

```bash
python3 - <<'PYTHON'
import base64
import hashlib
import json
from pathlib import Path

spec = json.loads(Path("deploy/affinity32-retention6656.json").read_text())
for name, digest in spec["source_sha256"].items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
command = spec["command"].encode()
assert hashlib.sha256(command).hexdigest() == spec["command_sha256"]
print(base64.b64encode(command).decode())
PYTHON
```

## 双副本各 32 路多轮会话

`client/` 收录线上评测使用的两个模型客户端模块。一个调度进程共享一个 `ReplicaSessions` 池。首个生成请求在仍有名额的副本中选择负载最低的一个。负载取该副本 vLLM 正在处理和排队的请求数之和与本地在途请求数两者的较大值，平局时优先分给活跃会话较少的副本。后续轮次、模板渲染和重试沿用同一个 `X-PEAR-Session`。会话结束或取消后归还名额。每副本 32 是该客户端池的会话上限，vLLM 每副本仍有 64 个序列槽位。多个独立进程各自创建池时，名额会累加。

启动前为两个健康后端分别验证一个亲和请求头值。可以在服务空闲时，用候选值请求 `GET /metrics` 记录各自的 `vllm:generation_tokens_total`，再用第一个值生成 1 个 token。等引擎指标刷新后，两个值读到的增量应为 `[1, 0]`。若两个计数同时增长，换一个候选值再测。后端拓扑变更后需重新验证映射。模型服务重建 Pod 清缓存时，实测先确认两端 KV 占用、前缀和多模态查询、命中及输出计数均为零，再做此项验证。

以下 Python 示例在同一事件循环中共享 HTTP 连接和会话池。`conversations` 中每项为一个会话的可迭代对象，依次提供各轮完整的 `messages`。使用 Python 3.12 安装 `python3 -m pip install -r client/requirements.txt`，并在环境变量中设置 VPC 根地址、鉴权和已验证的两个亲和值。

```python
import asyncio
import os
from uuid import uuid4

import aiohttp
from client.chat_completions import ChatCompletions
from client.replica_sessions import ReplicaSessions


async def generate_conversations(conversations):
    keys = [os.environ["PEAR_REPLICA_A"], os.environ["PEAR_REPLICA_B"]]
    timeout = aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=3600)
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=128), timeout=timeout) as http:
        model = ChatCompletions(http, os.environ["PEAR_BASE_URL"], os.environ["PEAR_API_KEY"],
                                "Qwen3.8-27B-PEAR", session_header="X-PEAR-Session")
        pool = ReplicaSessions(keys, 32, sample_load=model.replica_loads)

        async def run(turns):
            async with pool.session(model, lambda *_: None) as bound:
                return [await bound.generate(messages, {}, uuid4().hex) for messages in turns]

        return await asyncio.gather(*(run(turns) for turns in conversations))
```

在 2026-12-01 的 LIBERO 在线评测中确认两个副本同时各有 32 个活跃会话。北京时间 17:57:10 至 18:02:10，两个引擎各有 30 个十秒采样，平均输出分别为 1,645.9 和 1,639.6 token/s，合计 **3,285.5 token/s**。该值对应本次五分钟窗口的引擎输出。冷启动计数、亲和探针、采样窗口及实跑代码指纹见[验收记录](deploy/affinity32-validation.json)。

客户端测试可在仓库根目录运行 `python3 -m unittest discover -s tests`。

## 实机验证

2026-12-01 在八张 RTX PRO 5000 上，从空的运行时和模型缓存启动了两个 TP4 副本。标准库客户端经统一入口正确识别跨两轮的四图顺序，以及单请求 64 图的首尾颜色。一个副本还通过了 128 图测试，共使用 8,482 个输入 token。回放真实 PEAR 双图请求时，首次发送图片，第二次只发送 UUID，两次贪心输出的 8 个 token 一致。原始接口验证结果见 `validation.json`。
