# D2 局部／全局混合注意力

本分支从 f 创建，面向从头训练。默认 12 层布局为 [局部、移位局部、全局] × 4，全局层为第 3、6、9、12 层。所有 DiT 自注意力、风格交叉注意力和 caption 交叉注意力使用 PyTorch SDPA。

## 配置与运行

在 config/default.yaml 中：

```yaml
model:
  dit:
    patch_size: 4
    attention_pattern: "local_shift_global"
    window_size: [8, 8]
data:
  fit:
    max_patch: 512
```

保留其余原配置；以上片段不是可独立替代原文件的完整配置。沿用原训练命令，不传入恢复检查点参数，即从头训练。训练与推理必须使用相同的注意力布局、窗口大小和 FiT 配置。

全局基准只需将 attention_pattern 改为 global。两种模式参数形状相同，但行为不同，检查点的权重形状不能用于推断其训练时布局。推理时显式使用对应的配置。

## 窗口与掩码

window_size 的单位是 token，顺序为高度、宽度。默认 8×8；各轴窗口上限为对应网格尺寸。某轴有多个窗口时，移位层在该轴移动半个有效窗口；只有一个窗口时不移位。

RoPE 使用原图网格坐标，并在分窗前计算；保持 f 的位置编码配对规则。网格在内部补齐到窗口整数倍，注意力屏蔽补齐 key 和循环移位的首尾跨界连接，输出撤销移位后裁掉补齐部分。全 padding caption 的交叉注意力输出为零。

Q/K/V 采用一致的数据类型；推理时关闭注意力 dropout。SDPA 自动选择后端，不强制 FlashAttention。窗口掩码是否能使用融合内核取决于 PyTorch、CUDA 和 GPU；调用 SDPA 不等于保证使用 FlashAttention。

## 验证命令

```text
python scripts/test_local_attention.py
python scripts/smoke_test.py
python scripts/benchmark_attention.py --batch-size 4 --precision bf16
```

前两条可在 CPU 上运行，覆盖数值及梯度参考比较、窗口边界、512 token 的 12 层模型和现有离线训练／采样冒烟测试。

第三条需要 CUDA，默认比较 512、1024 token 的全局 SDPA 与 D2 SDPA，使用 12 层、768 维、12 个头、patch_size=4、8×8 窗口及 AdamW。输出每步耗时、样本吞吐、峰值已分配／预留显存以及 profiler 记录的注意力算子名称；可据名称辨认 flash、efficient 或 math 后端，不应只看 SDPA 包装算子名称。

性能脚本仅测 DiT 训练步骤及优化器，包含 256 token 的 caption 输入，排除 VAE、风格编码器和 caption 编码器。计时和显存测量与后端 profiling 分开；不是端到端训练显存结果。若 GPU 不支持 bf16，可使用 --precision fp32。显存不足会输出 OOM 结果，可降低 batch 后对两种模式重新比较。

本地验证环境为 torch 2.0.1+cpu，没有 CUDA。CUDA／bf16、融合内核和实际显存收益尚未实测；生成质量需正式训练后评估，不能由 CPU 正确性测试保证。
