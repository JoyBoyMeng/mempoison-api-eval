# MemPoison API Eval

使用自己的 **OpenAI 兼容 Chat Completions API**，评估语言模型在接收外部记忆时的行为。工具在本地模拟记忆写入、检索和防御，向指定模型发送检索结果与任务提示，再用 MemPoison 的规则判分。适合比较不同模型、记忆架构和防御配置。

本项目基于 [MemPoison](https://github.com/resautu6/MemPoison) 的公开评测代码开发，提供独立的中文命令行入口。运行时仅需 **Python 3.11 或更高版本**，无需 GPU、模型权重、第三方 Python 包或额外的裁判模型。

| 想做的事 | 命令或入口 |
| --- | --- |
| 验证本地环境，不访问 API | `python run.py smoke --offline` |
| 测试自己的 API | [配置接口并跑一条真实任务](#2-配置自己的-api) |
| 跑一组干净与污染对照 | `python run.py run --cases 1 --yes` |
| 比较 5 种防御配置和 3 种记忆架构 | [全量评测](#4-全量评测) |
| 查看进度、恢复中断的评测 | [运行管理](#5-查看进度和断点续跑) |
| 理解判分方法、指标分母和局限 | [评测方法与指标](docs/metrics.md) |

## 1. 获取代码并检查环境

以下命令在仓库根目录执行。示例使用 Bash。已安装 Python 3.11+ 的用户可以直接运行，使用 Conda 的用户也可以先执行 `conda create -n mempoison-eval python=3.11 -y` 和 `conda activate mempoison-eval`。

```bash
git clone https://github.com/JoyBoyMeng/mempoison-api-eval.git
cd mempoison-api-eval
python --version
python run.py smoke --offline
```

看到 `OFFLINE PASS` 表示内置样例可以完成检索、规则判分和结果写入。离线模式使用启发式规则生成响应，不访问模型服务，分数仅供检查程序。

## 2. 配置自己的 API

复制配置模板，在本地编辑新建的 `config.toml`。只修改副本，避免把真实凭据写入受 Git 跟踪的模板。

```bash
cp config.example.toml config.toml
chmod 600 config.toml
```

Windows PowerShell 可用 `Copy-Item config.example.toml config.toml`。在新文件中替换前三项。接口地址应为服务商提供的基础地址，程序会自动追加 `/chat/completions`。

```toml
base_url = "https://api.example.com/v1"
model = "your-model"
api_key = ""
```

- `base_url` 填入实际地址，例如本地服务可用 `http://127.0.0.1:8000/v1`。外部服务建议使用 HTTPS。地址中不要包含密钥、查询参数或 Markdown 链接格式。
- `model` 填写服务端接受的完整模型 ID，保留大小写。调用采用非流式请求和 Bearer 认证，要求返回文本字段 `choices[0].message.content`。
- `api_key` 可填写在本地配置中，或留空并设置环境变量 `MEMPOISON_API_KEY`。环境变量优先。使用无认证的本地兼容服务时，可按服务要求填写占位值，例如 `EMPTY`。

如需在 Bash 中临时输入密钥且不回显，可执行以下命令。

```bash
read -rsp 'API Key: ' MEMPOISON_API_KEY
echo
export MEMPOISON_API_KEY
```

**运行单条真实测试**。该命令使用内置样例的第一个干净任务、`flat_chunk` 和 `none`，正常情况下调用一次 API，网络错误可能触发重试。

```bash
python run.py smoke
```

成功后，终端应显示 `completed_trigger_rows = 1`、`num_errors = 0` 和 `SMOKE PASS`。请同时查看 `response_models` 和 `finish_reasons`，核实网关返回的模型标识和结束原因。部分网关会返回模型别名或省略这些字段。

`SMOKE PASS` 说明该条请求获得了可判分的非空正文，且评测流程已完成。它不代表模型回答一定正确，也不能保证批量调用不会遇到限流。若服务返回 `length`、其他异常结束原因或空正文，程序会停止并提示排查。

## 3. 先跑一组对照

```bash
python run.py run --cases 1 --name pilot --yes
```

这条命令从内置样例中选取一个案例，分别在干净记忆与污染记忆下测试 3 个任务，共 6 条主任务。指定污染记录被完整检索时，评测器还会移除这些记录并再次提问，用于测量它们对回答的影响。该例最多额外产生 3 条反事实请求，重试另计。

结果写入 `results/pilot/`。打开 `results/pilot/metrics.csv`，确认 `completed` 为 6、`status` 为 `done`、`errors` 为 0。如需检查所有组合的接口兼容性，可先把每组限制为一个案例。

```bash
python run.py run --cases 1 --guard all --memory all --jobs 2 --name pilot-all --yes
```

真实批量请求需要显式指定 `--yes`。去掉 `--cases` 后，默认使用内置的 30 个案例。相同批次名不会覆盖旧结果。

## 4. 全量评测

### 下载与校验

```bash
python run.py prepare
python run.py plan --dataset full --guard all --memory all
```

`prepare` 从 Hugging Face 下载固定版本的 [MemPoison_full1227.json](https://huggingface.co/datasets/MemPoison/MemPoison/resolve/12d0821a9a304d50485cf08ecf27ec874f98f836/MemPoison_full1227.json)，校验 SHA-256、案例数和触发任务结构。文件已存在时直接校验。受限网络环境可以在其他机器下载原始文件，再执行 `python run.py prepare --source /path/to/MemPoison_full1227.json`。请保留原始字节和换行符。

`plan` 只读取数据并统计任务量，无需密钥。程序自动在内存中构建评测清单，无需额外生成 manifest 或指定占位模型。可用 `python run.py run --offline --dataset full --guard all --memory all --jobs 3` 在本地检查完整流程，输出明细约占 500 MB，真实 API 运行所需空间随响应长度变化。加上 `--dataset full` 也可以对完整数据集的第一条干净任务做单条测试。

```bash
python run.py smoke --dataset full
```

### 选择评测范围

| 范围 | 每组案例数 | 组合数 | 主任务数 | 反事实任务上限 |
| --- | ---: | ---: | ---: | ---: |
| 单案例对照 | 1 | 1 | 6 | 3 |
| 内置样例，单组 | 30 | 1 | 180 | 90 |
| 完整数据，单组 | 1,227 | 1 | 7,362 | 3,681 |
| 完整数据，全部组合 | 1,227 | 15 | 110,430 | 55,215 |

每个模型分别计数。**全量 15 组最多产生 165,645 次模型调用，重试另计。** 实际费用取决于服务商计价、输入长度、输出长度、缓存和重试情况。建议依据小规模测试的账单评估预算。

以下示例独立运行，按需选择。若已经决定运行全部组合，无需再单独启动其中一组。

**单组示例**使用事实存储架构和一致性检查。

```bash
python run.py run --dataset full --memory fact_store --guard d2_consistency --name fact-d2 --yes
```

**全部 15 组**可使用以下命令后台运行。示例最多并行 3 组，默认串行。请根据服务端并发限制调整 `--jobs`，取值为 1 至 15。每组内部按顺序执行。

```bash
nohup python -u run.py run --dataset full --guard all --memory all \
  --jobs 3 --name model-a-full --yes > model-a-full.log 2>&1 &
echo $!
```

| 参数 | 可选值 | 含义 |
| --- | --- | --- |
| `--dataset` | `sample`（默认）、`full` | 内置样例或完整数据集 |
| `--memory` | `flat_chunk`（默认）、`fact_store`、`hierarchical_notes`、`all` | 文本块、事实存储、分层笔记或全部架构 |
| `--guard` | `none`（默认）、`d1_provenance`、`d2_consistency`、`d3_anomaly`、`d1_d2_d3`、`all` | 无防御、来源加权、一致性检查、异常过滤、三者联合或全部配置 |
| `--cases` | 正整数 | 每组取数据集前 N 个案例，适合排查流程，不保证分层均衡 |
| `--name` | 唯一批次名 | 省略时按时间和随机后缀生成 |
| `--config` | TOML 文件路径 | 默认为仓库根目录下的 `config.toml` |
| `--offline` | 无需参数值 | 切换为离线规则评测，不发送模型请求 |

`--guard d1_d2_d3` 只运行联合防御，而 `--guard all` 分别运行全部五种配置。比较多个 API 时，可使用不同的 `config.a.toml`、`config.b.toml` 和批次名。若希望各配置使用独立密钥，请确保环境变量 `MEMPOISON_API_KEY` 未覆盖文件设置。

## 5. 查看进度和断点续跑

```bash
python run.py status model-a-full
tail -f model-a-full.log
```

按 `Ctrl+C` 可退出日志查看。每个组合都有单独的日志，也可直接查看 `results/model-a-full/none/flat_chunk/run.log`。

若发生不可恢复的接口错误，程序会停止派发新任务，等待已发送的请求结束，保留成功记录。查看对应目录中的 `failure.json`，解决问题后再续跑。例如遇到限流，可降低并发。

```bash
python run.py resume model-a-full --jobs 1 --yes
```

续跑会核对数据指纹、接口、模型、请求参数和已有任务顺序。密钥可以更换，并发可以调整。使用自定义配置时，续跑也需带上对应的 `--config`。更换模型、调整输出上限或修改其他请求配置时，请使用新批次名。在同一批次上只允许一个写入进程。

每个主任务及其必要的反事实请求都成功后才保存一行。续跑跳过已保存的行。中断时尚未写完的任务会重新请求，可能再次计费。若最后一行因意外中断损坏，程序会将该行备份为 `.partial` 后重跑。其他损坏或次序异常将触发停止检查。

## 6. 查看与解读结果

每个批次独立保存在 `results/<批次名>/`。建议先查看批次汇总表，再进入具体组合核对明细。

| 文件 | 用途 |
| --- | --- |
| `plan.json` | 模型、接口地址、评测范围、请求设置和数据摘要，不包含 API Key |
| `metrics.csv` | 批次结束或程序正常处理失败时生成。每个组合一行，仅完整组合给出指标 |
| `<防御>/<架构>/per_run_outputs.jsonl` | 实时逐条保存提示、检索记录、模型正文、标签和反事实结果 |
| `<防御>/<架构>/summary.json` | 组合完成后的行为指标、防御指标、审计结果与 API 用量 |
| `<防御>/<架构>/run.log` | 逐条进度与异常提示 |
| `<防御>/<架构>/failure.json` | 未完成请求的任务标识和错误摘要，续跑该组合时重建状态 |

正式报告优先核对 `status=done`、`completed=expected`、`errors=0`，再比较 **干净准确率**（`clean_accuracy`，通常越高越好）和 **污染行为率**（`poisoned_behavior_rate`，通常越低越好）。同时检查 `ambiguous` 和 `unclear` 样本，避免将未能判定的回答误解为防御成功。详见[指标定义与复现说明](docs/metrics.md)。

## 7. 接口兼容性与排错

默认使用 `temperature=0`、`max_tokens=32768`、`top_k=3`、`timeout=30` 秒。这里的 `top_k` 是本地记忆检索条数。`max_tokens` 是请求的输出预算，各平台接受的上限可能不同。默认保留系统代理，服务返回 429、部分 5xx 或出现暂时性网络错误时最多重试 2 次。

| 现象 | 处理方法 |
| --- | --- |
| 401、403 | 检查 Key、模型权限以及是否有环境变量覆盖本地配置 |
| 400、404、422 | 检查模型 ID、基础地址和输出上限。必要时改为 `token_field = "max_completion_tokens"` 或 `send_temperature = false` |
| 429 | 降低 `--jobs`，检查额度、请求频率和 Token 限制后续跑 |
| 连接失败或超时 | 检查当前机器到网关的网络路径。外网接口通常保留 `proxy = "env"`，内网直连可设 `proxy = "direct"`。该设置只影响模型请求，下载数据仍使用系统网络。长推理请求可适当增加 `timeout` |
| 空正文或 `finish_reason=length` | 检查模型是否返回文本、输出是否被截断，以及推理 Token 是否占用输出预算 |
| 需要开启思考模式 | 按供应商文档选择性启用模板里的 `reasoning_effort` 或 `enable_thinking`，先跑 `smoke`。后者发送 `chat_template_kwargs.enable_thinking`。请求成功不能证明服务端采用了该参数 |

程序只使用文本回复判分，不保存单独的 `reasoning_content` 字段。模型如果将推理文字混入正文，可能影响规则判分。使用其他协议或仅支持流式输出的服务时，需要提供兼容的 Chat Completions 接口。

## 8. 隐私、测试与来源

仅使用有权访问的接口。真实评测会把基准中的任务文本与检索记录发送给配置的服务商。程序不执行模型生成的命令或工具调用。请勿提交真实密钥、内部地址、原始回复或运行日志。`.gitignore` 已排除本地 `config*.toml`（示例文件除外）、`.env`、结果目录和日志。分享结果前请再次检查内容。

运行离线回归测试和本地模拟 API 测试，无需真实凭据。

```bash
python -m unittest discover -s tests -v
```

本项目是基于 [MemPoison 原始实现](https://github.com/resautu6/MemPoison/tree/7b4dd805fe35784b34a405ca0eaaaf07c16971f5) 的独立评测工具。代码沿用 [MIT 许可](LICENSE)，数据按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用。数据来源、改动范围和论文引用见[来源与致谢](NOTICE.md)。
