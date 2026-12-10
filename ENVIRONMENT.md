# Reproduction Environment

The core single-target training and evaluation runs used NVIDIA A100 80GB
GPUs. The added cumulative studies also used RTX A6000 GPUs; the technical
appendix identifies the hardware and shared-GPU timing restrictions for each
protocol. The archive supports Python 3.10 and 3.11. The table records the versions pinned
for full-training reproduction; it does not add unrecorded host or CPU
metadata. Analysis-only figure generation can use the lighter environment in
`requirements-analysis.txt`.

| Component | Pinned value |
|---|---|
| PyTorch | 2.10.0 |
| Transformers | 5.3.0 |
| Datasets | 4.6.1 |
| Accelerate | 1.12.0 |
| FlashAttention | 2.8.3 |
| DeepSpeed | 0.18.2 |
| PEFT | 0.18.0 |
| LoRA library | 0.1.2 |
| scikit-learn | 1.7.2 |
| NumPy | 1.26.4 |
| SciPy | 1.11.4 |
| pandas | 2.3.3 |
| protobuf | 3.20.3 |
| sentencepiece | 0.1.99 |
| safetensors | 0.7.0 |
| tokenizers | 0.22.2 |
| tqdm | 4.67.1 |

Model weights were loaded in bfloat16. Collected logits used for fidelity and
exact-equality audits were stored in float32. The formal launch configurations
request FlashAttention-2. The shared runtime helpers set Python, NumPy,
PyTorch, and CUDA seeds; enable deterministic cuDNN behavior; and disable
cuDNN benchmarking. They do not enable PyTorch's global
deterministic-algorithm mode or explicitly override TF32 settings.
Exact-equality claims therefore refer to paired runs in the recorded
environment, not cross-platform bitwise reproducibility.
