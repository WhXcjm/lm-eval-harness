# 独立的 d-OPD 评测后端

`hf_dopd_xyf2.sh` 只调用 `hf-dopd`，不会调用或继承 `hf-diffusion` 的生成逻辑。
两条路径分别为：

- `hf-diffusion`：2026-10-12 的 hybrid block-diffusion 逻辑。Prompt prefill
  和完成 block 的 KV 写入使用 causal attention；当前待去噪 block 使用双向
  attention；每个 block 的第一个 token 由 AR 预测提供。
- `hf-dopd` 使用块级 staircase attention mask 和固定去噪步数。
  `response` 从全 MASK 回答块开始，`prompt` 把题面尾部和回答开头放入同一块。
  完成的块（包括最后一个或含 EOS 的块）通过 full-visible SAVING forward 写入 KV cache。

`hf_dopd_xyf2.sh` 管理模型转换、CANN 环境和 checkpoint 路径。默认运行完整的
GSM8K 5-shot，对齐方式可设 `BLOCK_ALIGNMENT=response`（默认）或 `BLOCK_ALIGNMENT=prompt`。
`LIMIT` 为空时评测全部 1,319 题，生成预算由 `MAX_NEW_TOKENS` 设置。

d-OPD 使用自己的：

- 模型注册名：`hf-dopd`
- 解码实现：`lm_eval/models/hf_dopd.py`
- 性能指标变量：`HF_DOPD_METRICS_DIR`
- 缓存版本：`standalone-hf-dopd-paper-c4-v1`
- 汇总程序：`scripts/summarize_dopd_metrics.py`

因此，修改普通 diffusion 的 block size、总扩散步数或阈值，不会改变
d-OPD 解码器；修改 d-OPD 的固定 block schedule，也不会进入普通
diffusion 的评测路径。

## 同口径 0-shot GSM8K 评测

`scripts/dopd_eval.py` 接收任意训练轮次导出的 Qwen3 HF 权重。`--dataset fixed200`
使用原 seed 42 固定子集并核验文件哈希，`--dataset full` 使用同一数据版本的完整 test split。
两档都使用 0-shot Qwen3 chat template、贪心解码和最后一个完整 `\boxed{}` 的 Math-Verify 评分。

```bash
python scripts/dopd_eval.py --model /path/to/hf-checkpoint --mode ar \
  --dataset fixed200 --output-dir /path/to/ar-fixed200

torchrun --standalone --nproc-per-node=8 scripts/dopd_eval.py \
  --model /path/to/hf-checkpoint --mode diffusion --block-alignment prompt --device npu \
  --dataset full --output-dir /path/to/diffusion-full
```

全量模式默认从固定提交读取测试集。离线机器可把已有的同版本 `test.jsonl` 通过
`--gsm8k-source /path/to/test.jsonl` 传入。两条路径都会校验 SHA-256。`--validate-only`
可在加载模型前核对数据、题号和预算。`--limit` 取所选数据集的前 N 道题，适合冒烟测试。

默认只生成一次并按前 256、1024 个 token 分别评分。可用
`--score-budgets 256 1024 4096` 扩到 4096，最后一个数同时是生成上限。
`samples.jsonl` 保存逐题原文、token 和分数，`summary.json` 记录数据哈希、实际题号、
预算、对齐方式和汇总。旧的 `scripts/dopd50_eval.py` 继续转发到同一入口，默认口径相同。
做跨模型对照时应固定数据集、预算和 tokenizer。
