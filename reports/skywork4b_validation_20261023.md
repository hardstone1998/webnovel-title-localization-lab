# Skywork-4B 与 RM 环境修复验收

后续已单独完成首轮弱监督试训，见 `reports/platform_rm_weak_trial_20261023.md`；本文的零优化器更新记录仅指安装技术验证阶段。

2026-10-23。安装和技术验证已完成；没有启动正式训练，没有执行优化器更新，没有新增偏好标签。

## 安装位置与版本

服务器：`<user>@<gpu-host>:2222`。目录：`~/title-lab-deploy/rm-skywork4b-20261022/`，其中 `.venv/` 是独立环境副本、`model/` 是完整模型、`data/` 是双平台未标注数据。

模型：`Skywork/Skywork-Reward-V2-Qwen3-4B`，官方 revision `fd958fef475f323f4e6b195930e3dd918485c668`。两份 safetensors 权重共 8,044,987,200 字节，已经直接对照此版本的 Hugging Face API LFS SHA256 验证；tokenizer.json 的 LFS SHA256 和其余 9 个小文件的 Git blob SHA1 也均匹配。第二份权重早先被判失败是手工预期哈希多录入一个 `4`，本次直接使用官方元数据纠正，并复用了实际正确的已下载文件。

依赖下载代理已恢复并完成安装，之后已关闭临时 SSH 代理通道。`uv pip check` 对 115 个已安装包检查通过，环境锁已保存。

| 包 | 实测版本 |
| --- | --- |
| Python | 3.14.4 |
| torch | 2.14.1，CUDA 构建 cu130 |
| transformers | 4.57.6 |
| trl | 0.23.1 |
| peft | 0.17.1 |
| accelerate | 1.15.0 |
| bitsandbytes | 0.50.2 |
| datasets | 5.0.1 |

PyTorch 沿用原有图像环境的独立副本，其本地 wheel 来源也保留在 `requirements.lock.txt`。锁文件记录的是此服务器实际环境；换机器重建时须确保对应 wheel 来源可用。源图像环境未被修改。

## 实际通过的验证

1. 小型随机 Qwen3：CUDA 可用、LoRA 梯度可计算、bitsandbytes NF4 运算输出有限值。
2. 真实 Skywork-4B：NF4 双重量化加载、BF16 计算、保留奖励 `score` 头，能返回有限的原始标量奖励。
3. 合成比较对：每次 1 对，分别验证 512 和 768 tokens 的 Bradley–Terry 损失及反向传播；梯度有限且非零。训练参数采用 q_proj/v_proj 的 rank-8 LoRA 及 score 头，共 2,951,680 个可训练参数。
4. 768-token 检查的适配器保存重载：相同准备流程下，重载前后分数均为 `4.023395538330078`。
5. TRL RewardTrainer 可构造，并能对合成 chosen/rejected 对话做预处理和 DataLoader 取批；没有调用 `trainer.train()`。
6. 本次 PyTorch 峰值预留显存为 5,406 MiB，约 5.28 GiB。该数字来自技术测试，尚不包含正式优化器 step 的显存测量。测试结束后总 GPU 占用回到约 544 MiB。

所有验证记录均为 `status=passed`、`optimizer_steps=0`。`completion.exit` 已更新为 0，旧失败状态保留在 `completion.before_repair.exit` 等历史文件中。

## 数据与初始长度配置

全部 1,080 个评分输入的哈希通过检查。实际模型 tokenizer 长度：最短 104、中位数 223、95 分位 361、最长 531 tokens；9 条超过 512，0 条超过 768。因此配置草案 `configs/platform_rm.skywork4b.draft.json` 的 `max_length` 已调整为 768，并同步服务器 `training_config.draft.json`。本批输入不必因长度被过滤。

这批数据仍是 WebNovel/TapRead 各 60 部、各 540 标题，rubric 和人工标签待定，正式训练偏好对为 0。官方/生成器身份仍仅留在审计文件。后续先确定两个平台的风格 rubric，再完成有效性确认、偏好标注和作品组分区。

## 结果文件与复验

本地结果包：`artifacts/skywork4b_validation_20261023/`。其中包括 `environment_result.json`、`smoke_result_512.json`、`smoke_result_768.json`、`tokenization_audit.json`、完整依赖锁、校验元数据和日志；`verification_manifest.json` 提供包内文件 SHA256。

在服务器进行同样的无参数更新技术检查：

```bash
cd ~/title-lab-deploy/rm-skywork4b-20261022
HF_HUB_OFFLINE=1 .venv/bin/python verify_environment.py
RM_SMOKE_LENGTH=768 HF_HUB_OFFLINE=1 .venv/bin/python smoke_skywork4b_rm.py
HF_HUB_OFFLINE=1 .venv/bin/python audit_tokenization.py
```

输出的 `smoke_adapter_UNTRAINED/` 是未经过优化器更新的技术测试适配器，不作为训练成果或正式风格模型。
