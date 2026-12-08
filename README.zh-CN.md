# 五秒期限下的端侧推理

[English](README.md) · [实验方法](docs/methods.md) · [结果与局限](docs/results.md) · [复现指南](docs/reproduction.md) · [数据字典](docs/data-dictionary.md)

本研究在一张 8 GB RTX 5060 Laptop GPU 上，比较全文读入与逐请求动态 BM25 检索，以及 BF16 和 HQQ INT4 两种 KV 缓存。四个配置使用同一 DeepSeek-R1-Distill-Qwen-1.5B 检查点、BF16 权重及贪心解码。主指标为请求到达后五秒内向本地客户端交付完整且正确答案的比例，分母为该配置的全部分配数。

| 读入策略 | BF16 KV 缓存 | HQQ INT4 KV 缓存 |
|---|---:|---:|
| 全文 | 17/72（23.6%） | 0/72（0.0%） |
| 动态 BM25 检索 | 62/72（86.1%） | 0/72（0.0%） |

在共同的 4,096 token 部署上限下，主试验对 72 道文档题实施同题配对。BF16 缓存条件下，47 道题仅检索答对，2 道题仅全文答对，检索的配对净增益为 62.5 个百分点。另有 24 道题用于检验部署上限。两组共 384 次正式分配，含 48 次在入口拒绝的请求。[正式试验报告](runs/G2-20261208/REPORT.md)

![不同输入预算、证据位置及缓存配置下的五秒按时答对数](runs/G2-20261208/on-time.png)

在 4,096 token 的 GPU 探针中，BF16 持久 KV 存储为 112.00 MiB，HQQ INT4 为 31.58 MiB。研究结论限定在本次设备、模型、缓存实现和由 NVIDIA RULER 改编的结构化检索任务。[GPU 路径取证](runs/G1-20261208/REPORT.md) · [误差诊断与外推范围](docs/results.md)

CPU 复算按复现指南安装固定版本的依赖，获取经过 SHA-256 校验的分词器与生成器，随后运行 `python -B scripts/reproduce.py --regenerate-design`。该流程可重建 108 道合成题、重算六份计分与遥测文件，并对 384 次分配进行独立核验。[复现指南](docs/reproduction.md) · [引用信息](CITATION.cff) · [数据与软件来源](docs/sources-and-licensing.md)

## 版本、复现与许可

按[正式发行版](https://github.com/chenyl-cloud/edge-inference-5s/releases/tag/v1.0.1)引用，并查阅[复现说明](docs/reproduction.md)和[代码与数据许可](NOTICE.md)。
