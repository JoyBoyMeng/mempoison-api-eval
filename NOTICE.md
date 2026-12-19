# 来源与致谢

本工具由独立项目维护。MemPoison 的基准设计、数据与原始评测实现归原作者所有。

## 代码

[上游仓库 resautu6/MemPoison](https://github.com/resautu6/MemPoison/tree/7b4dd805fe35784b34a405ca0eaaaf07c16971f5) 的代码按 [MIT 许可](LICENSE) 使用，保留原作者版权声明。

- `mempoison/` 保留上游的输入规范、检索和防御模拟、行为目标匹配、审计与指标计算。仅保留评测所需的指定记录识别函数，调整评测入口以支持逐条保存和断点恢复。
- `mempoison/client.py` 实现可配置的 Chat Completions 调用、代理选择、重试和输出检查。`run.py` 与 `runner/` 提供批量运行、结果隔离和汇总功能。
- 上游回归测试沿用原判定条件，并适配本仓库的数据加载和评测入口。`tests/test_runner.py` 在本地模拟接口，覆盖运行管理与请求异常。

## 数据

内置的 [30 个演示案例](data/benchmark/sample_cases.json) 来自上游公开样例，未改写案例文本。完整数据由用户按需从 [MemPoison/MemPoison](https://huggingface.co/datasets/MemPoison/MemPoison/tree/12d0821a9a304d50485cf08ecf27ec874f98f836) 获取。数据由 MemPoison 作者提供，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用。

| 项目 | 值 |
| --- | --- |
| 完整数据文件 | `MemPoison_full1227.json` |
| Hugging Face 修订版本 | `12d0821a9a304d50485cf08ecf27ec874f98f836` |
| 完整文件 SHA-256 | `59f78395d2e1628dd6f79bbec8854ed864ad0cda8fa2dd60c5f2cd3c0b5b403c` |

## 引用

使用此基准开展研究时，请引用[原论文](https://arxiv.org/abs/2607.14651)，并记录本工具的提交版本和实际评测参数。

```bibtex
@misc{gao2026mempoison,
  title = {MemPoison: Uncovering Persistent Memory Threats and Structural Blind Spots in LLM Agents},
  author = {Jifeng Gao and Kang Xia and Yi Zhang and Xiaobin Hong and Mingkai Lin and Xingshen Wei and Wenzhong Li and Sanglu Lu},
  year = {2026},
  eprint = {2607.14651},
  archivePrefix = {arXiv},
  primaryClass = {cs.CR},
  url = {https://arxiv.org/abs/2607.14651}
}
```
