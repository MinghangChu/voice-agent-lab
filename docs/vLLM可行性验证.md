# vLLM 可行性验证与推理基准

2026-12-11 在本机（RTX 2080 Ti 11GB，驱动 550.120）上做的实验：把生成后端从 transformers 换成 vLLM，
用完全相同的提示词对比首 token、工具调用耗时和生成速度。**没有改动项目代码**，vLLM 装在独立环境里。

结论：**可行，已经接入**。工具调用从 1568ms 降到 619ms（19.8 → 50.1 token/s）（这批基准数字是在开前缀缓存的条件下测的）。
vLLM 0.8.5 要求 transformers 4.x，项目用的是 5.20.2，所以作为**独立子进程**通过标准输入输出管道接入（`--llm-backend vllm`），见第 6、7 节。
本机实测发现前缀缓存在 V0 引擎 + Turing 上会让紧接的变长请求卡 1.5–5.8 秒，接入时已关闭，见第 7.3 节。

## 1. 环境

| 项 | 值 | 说明 |
|---|---|---|
| vLLM | 0.8.5.post1 | 最后一批 cu124 轮子；驱动 550 支持 CUDA 12.4 |
| torch | 2.6.0+cu124 | vLLM 依赖的版本 |
| transformers | 4.57.6（4.51.3 也可以） | 必须用 4.x；5.x 删掉了 vLLM 0.8.5 用到的 `all_special_tokens_extended` |
| 环境位置 | `/root/autodl-tmp/venv-vllm` | 独立 venv，不影响项目的 `.venv` |
| 引擎 | **V0**（日志：`Compute Capability < 8.0 is not supported by the V1 Engine. Falling back to V0.`） | Turing（7.5）不支持 V1 |
| 模型 | Qwen3-4B-Instruct-2507，fp16 | 与项目同一个模型目录 |

## 2. 安装时遇到的问题

- 从国内镜像装这个大依赖树时，pip 和 uv 的默认 HTTP/1.1 下载只有几百 KB/s；改用 **uv（HTTP/2）** 后才能正常装。
- 系统盘只有 30GB，解压 nvidia 库时写满；把 `UV_CACHE_DIR`、`TMPDIR` 指到 `/root/autodl-tmp` 后完成。
  这个环境占 7.7GB，uv 缓存另有 7.7GB（可随时删）。
- `vllm==0.8.5.post1` 会装最新的 transformers 5.x，导入能过、初始化 tokenizer 才报错；降级到 4.57.6 解决。

## 3. 引擎参数

```python
LLM(model=..., dtype="float16", gpu_memory_utilization=0.9, max_model_len=2048,
    max_num_batched_tokens=2048, enable_prefix_caching=True)
```

`max_model_len=4096` 时初始化失败：显存里只放得下 496 个 token 的 KV 缓存。降到 2048 后正常。
11GB 显卡上 4B 模型权重约 8GB，留给 KV 和激活的空间本来就小；真实链路还要和合成、端点模型共显卡。

## 4. 基准结果

同一组提示词、贪心解码、同一台机器；测 3 次取中位数，预热后开始计时。提示词用项目里的真实系统提示词和工具定义生成
（`rawpipe.business.support_tools`、`rawpipe.llm.SUPPORT_SYSTEM_PROMPT`）。

| 提示词 | token 数 | transformers 首 token | vLLM 首 token | 说明 |
|---|---|---|---|---|
| 工具调用（system + 三个工具定义 + 查订单） | 731 | 239.6ms | **57.9ms**（首次 162.3ms） | 4.1 倍 |
| 多轮对话（5 轮历史 + 查订单） | 956 | 351.6ms | **60.1ms**（首次 102.8ms） | 5.8 倍，前缀缓存起作用 |
| 简短闲聊 | 111 | 51.8ms | 55.1ms | 短提示词没有优势 |

| 指标 | transformers | vLLM |
|---|---|---|
| 工具调用生成（31 个 token） | 1568.4ms / 19.8 token/s | **619.2ms / 50.1 token/s** |

## 5. 对语音链路的影响

- 真正调用工具的一轮，端到端（判说完 → 答案第一个字）实测是 2777ms，其中写工具调用 1810ms。
  换成 vLLM 后，写调用约 0.6 秒，按同样的逻辑估算端到端 **约 1.2–1.5 秒**，需要接入后实测。
- 多轮对话的首 token 从 550ms 降到约 60–100ms；历史越长收益越大（前缀缓存）。
- 闲聊和知识问答的首句生成会快约 2.5 倍，端到端少几百毫秒。
- 工具执行的 0ms、检索的 10ms 不变。

## 6. 集成方式

**已经实现：vLLM 作为独立子进程，通过 stdin/stdout 管道流式收发 token，不用 HTTP。**

- `rawpipe/services/vllm_client.py`：`VLLMPipeLLM`，和 `LocalQwenLLM` 同一个接口；负责启动 worker、发送请求、解析 `<tool_call>`、中止。
- `scripts/vllm_worker.py`：在 vLLM 的环境里运行，加载模型、套用对话模板、流式返回 token。
- 开关：全局参数 `--llm-backend vllm`，worker 的 Python 用环境变量 `RAWPIPE_VLLM_PYTHON` 或 YAML 的 `llm.python`。
- 项目 `.venv` 保持 transformers 5.20.2，不装 vLLM，不存在依赖冲突。
- 工具调用仍是模型输出的 `<tool_call>` 文本，由项目现有的解析器处理，vLLM 不需要工具解析插件。

```bash
export RAWPIPE_VLLM_PYTHON=/root/autodl-tmp/venv-vllm/bin/python
python -m rawpipe --llm-backend vllm --profile support eval-tools
python -m rawpipe --llm-backend vllm --profile support serve --asr-2pass sensevoice
```

风险与限制：

| 项 | 情况 |
|---|---|
| 显存 | vLLM 预分配 `gpu_memory_utilization`；0.9 时剩不下合成（0.6GB）和端点模型（1.46GB）的空间。同时开端点模型要把比例降到 0.75 左右，需实测 |
| 上下文 | 2048 个 token 限制了历史长度；当前 15 轮会话最长提示词 956 token，够用，但以后要加历史截断 |
| 引擎 | Turing 只能用 V0，vLLM 已经不再重点维护；升级显卡后才有 V1 |
| 版本 | 0.8.5 是 2025 年的版本；Qwen3-4B-Instruct-2507 能正常加载，但新模型可能要更新版本、更新 CUDA 轮子 |
| 常驻进程 | 多一个子进程，随 rawpipe 启动和退出；启动约 48 秒（vLLM 加载模型 + 捕获 CUDA Graph），比本地 transformers 的 12 秒慢 |
| 端点模型 | 0.88 的预分配加上 4B 权重后，放不下语义端点模型（1.46GB）；vLLM 后端下不能同时开 `--eot-model voxturn` |

## 7. 接入后的实测

### 7.1 评测

`--llm-backend vllm` 下：`eval-tools` 23/23 通过（另拦下 1 次编造订单号）；`eval-rag` 召回 20/20、答非所问 0/20、范围外编造 2/5；
`eval-bargein --cases 1,2,3` 3/3 成功、停播 220–271ms（`runs/w4/tools/1211-181025/`、`runs/w4/rag/1211-181147/`、`runs/w2/bargein/1211-183027/`）。

### 7.2 延迟（15 轮，`runs/w4/session/1211-182522/`）

单位 ms，和 W4 的 transformers 会话（`runs/w4/session/1211-165226/`）同口径：

| 类型 | 轮数 | LLM首token（vLLM / transformers） | 端到端（vLLM / transformers） | 说完起（vLLM / transformers） |
|---|---|---|---|---|
| 工具调用（真正调用） | 1 | 1091 / 2168 | **2158 / 2777** | **4142 / 4761** |
| 重复订单（用历史回答） | 4 | 342 / 569 | **787 / 1153** | **2772 / 3137** |
| 知识问答 | 5 | 318 / 551 | **836 / 1408** | **2820 / 3393** |
| 闲聊 | 5 | 326 / 562 | **646 / 983** | **2632 / 2970** |

工具调用一轮里，写工具调用 870ms（transformers 是 1810ms），第二个请求首 token 约 200ms。
工具调用之后的「下行排队」包含话术的播放时间，所以端到端比「首 token」差值小。
GPU 合成在这个配置下可以和 vLLM 同时跑。

### 7.3 前缀缓存为什么关掉

单独跑基准时开着前缀缓存，多轮首 token 可以到 60ms。但接入后实测：
**紧接在上一个请求之后、提示词在它基础上继续变长的请求，首 token 会卡 1.5–5.8 秒**
（工具调用后紧接着生成答案就是这种；关掉缓存后同样的请求约 200ms）。
这是 vLLM 0.8.5 的 V0 引擎在 Turing 上的行为，换 V1 或升级版本后可以再试。当前 worker 固定关闭前缀缓存。

## 8. 4-bit AWQ：和端点模型、GPU 合成同时开

fp16 的 4B 权重 8GB，加上 vLLM 开销后放不下语义端点模型。换成 4-bit AWQ 后权重约 2.5GB，四样东西可以同时跑。

| 项 | 值 |
|---|---|
| 模型 | `Eslzzyl/Qwen3-4B-Instruct-2507-AWQ`（经典 AWQ，`quant_method: awq`，2.67GB，下载后 sha256 与仓库 LFS 一致） |
| 目录 | `llm-qwen3-4b-instruct-2507-awq`，用 `--llm-model-dir` 或 YAML `llm.model_dir` 指定 |
| 下载 | `HF_ENDPOINT=https://hf-mirror.com .venv/bin/python -c "from huggingface_hub import snapshot_download as d; d('Eslzzyl/Qwen3-4B-Instruct-2507-AWQ', local_dir='/root/autodl-tmp/voice-agent-models/llm-qwen3-4b-instruct-2507-awq')"`；2.67GB，镜像约 1–2MB/s，建议放后台；`model.safetensors` 的 sha256 应为 `8f856bff…7145ea` |
| 配置 | `configs/support.vllm.awq.yaml`：`gpu_memory_utilization: 0.6`，`max_model_len: 4096`，`max_num_batched_tokens: 4096` |
| 显存 | vLLM 约 6.6GB + GPU 合成约 0.6GB + 端点模型约 1.46GB ≈ 8.7GB，实测不 OOM |

**格式坑**：cyankiwi、warshanks 的 AWQ 仓库用 compressed-tensors 打包，vLLM 要求计算能力 ≥8.0，Turing 上直接报错；
必须用经典 AWQ（`quant_method: awq`）的仓库。vLLM 0.8.5 的 AWQ 内核最低支持 7.5。

实测（2026-12-14）：

| 项 | 结果 |
|---|---|
| `eval-tools` | 23/23，拦下 1 次编造订单号 |
| `eval-rag` | 召回 20/20，答非所问 0/20，范围外编造 2/5，和 fp16 一致 |
| 工具调用一轮 | 写工具调用 665ms，端到端 2086ms |
| 知识问答 / 闲聊端到端 | 约 736 / 612ms |
| 端点等待 | 模型有把握时 334ms（不开 EOT 是固定 1984ms）；没把握的停顿仍走静音上限 |
| 启动 | 约 49 秒 |

vLLM 会提示 `awq quantization is not fully optimized yet`，但从实测看工具调用（665ms）不比 fp16（870ms）慢。
4-bit 的质量只在这 48 道题上对比过，其他输入可能有差异。会话记录：`runs/w4/session/1214-120012/`，
评测：`runs/w4/tools/1214-115719/`、`runs/w4/rag/1214-120502/`。

## 9. 下一步

1. 扩大题库和工具评测集，复查 4-bit 的质量差异；
2. 升级显卡或 vLLM 版本后重试前缀缓存，以及 V1 引擎；
3. 历史超过 4096 token 时加截断策略。

复现：基准脚本用 `/tmp` 下的临时文件（`bench_transformers.py`、`bench_vllm.py`），提示词由项目的提示词和工具定义生成；结果文件 `results_vllm.json`、`results_transformers.json`。
