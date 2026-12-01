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
./serve.sh --gpus 0,1,2,3,4,5,6,7 --port 8000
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

## 实机验证

2026-12-01 在八张 RTX PRO 5000 上，从空的运行时和模型缓存启动了两个 TP4 副本。标准库客户端经统一入口正确识别跨两轮的四图顺序，以及单请求 64 图的首尾颜色。一个副本还通过了 128 图测试，共使用 8,482 个输入 token。回放真实 PEAR 双图请求时，首次发送图片，第二次只发送 UUID，两次贪心输出的 8 个 token 一致。原始接口验证结果见 `validation.json`。
