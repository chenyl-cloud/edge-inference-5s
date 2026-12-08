# Sources and licensing

| Component | Recorded source and scope |
|---|---|
| NVIDIA RULER | The project uses the synthetic NIAH generator from commit `db43f92ff634bbce1c33d1fb15858aec4bba509a`, retrieved and verified at run time. The included corpus applies the project's own length calibration, evidence stratification, and prompt adapter. The upstream license is Apache-2.0. [Source manifest](../runs/G2-20261208/ruler-source.json) · [Upstream license](../runs/G2-20261208/RULER-LICENSE) |
| wonderwords | Version 2.2.0 supplied adjective and noun lists for the synthetic generator. The package license bundled in its distribution is MIT. The recorded metadata value for its license field is `UNKNOWN`. [Source manifest](../runs/G2-20261208/wordlist-sources.json) · [Bundled MIT license](../runs/G2-20261208/wonderwords-LICENSE) |
| DeepSeek-R1-Distill-Qwen-1.5B | The fixed revision is `ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562`. The model card describes the distilled Qwen2.5 base and lists a MIT license for this model revision. The checkpoint and tokenizer are obtained from upstream. [Pinned model card](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B/tree/ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562) · [Upstream license](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B/blob/ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562/LICENSE) · [File manifest](../runs/G1-20261208/model-sources.json) |
| Transformers, HQQ, and PyTorch | The project uses the libraries at the versions recorded in the dependency and backend fingerprints. Consult each upstream project's terms for redistributing its software. [Dependency record](../runs/G1-20261208/requirements-linux-py310.txt) · [Backend fingerprints](../runs/G1-20261208/backend-build.json) |

The distribution contains the project's code, generated synthetic data, measurement records, and reports. The third-party notices apply to the components they identify. The original software is available under MIT. [Software and artifact notices](../NOTICE.md)

## References

- Hsieh et al. (2024). RULER: What's the Real Context Size of Your Long-Context Language Models? [Paper](https://arxiv.org/abs/2404.06654) · [Pinned repository](https://github.com/NVIDIA/RULER/tree/db43f92ff634bbce1c33d1fb15858aec4bba509a)
- DeepSeek-AI et al. (2025). DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning. [Paper](https://arxiv.org/abs/2501.12948)
- mrmaxguns. Wonderwords 2.2.0. [Package](https://pypi.org/project/wonderwords/2.2.0/)
