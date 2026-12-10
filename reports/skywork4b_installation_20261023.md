# 双平台 RM 数据格式与 Skywork-4B 安装记录

**最终状态：已修复并验收通过。** 最新结论见 `reports/skywork4b_validation_20261023.md`；下文失败和下载进度均为修复前历史记录。当前权重校验、环境、512/768-token 反向、适配器重载均通过，优化器更新次数为 0。

2026-10-23。目标是 WebNovel 与 TapRead 的标题风格条件奖励；rubric 后续制定。本轮没有生成偏好标签、没有执行优化器更新。

## 2026-10-23 修复前实查（历史记录）

通过上次保留的 SSH 会话读取了服务器实际状态；新 SSH 连接出现超时和重置，网络当前不稳定。

- `completion.exit=2`。最近一次依赖安装请求 PyPI 时失败，错误为下载代理隧道连接被拒绝；服务器没有 `17898` 代理监听。后台完整安装/验证流程已退出，不能称为仍在自动验证。
- 实际环境仍为 torch 2.14.1、Transformers 5.18.0（来自独立复制的基础环境）；TRL、PEFT、Accelerate、bitsandbytes、datasets 均 MISSING。
- `environment_result.json` 和 `smoke_result.json` 均不存在，没有环境、真实模型加载、反向或重载验证通过的证据。`requirements.lock.txt` 虽存在，不表示目标依赖安装成功。
- 重新执行 `verify_environment.py` 的退出码为 1；`recheck_environment.log` 明确报 `ModuleNotFoundError: No module named 'bitsandbytes'`。这是本次实跑结果。
- 两个分块下载父进程仍在运行，日志包含连接超时和 ModelScope DNS 解析失败。含活动 `.delta` 在内的字节统计约为第一份 2,427,370,530 / 4,967,215,360（48.9%）、第二份 2,474,033,152 / 3,077,771,840（80.4%）。这些只是临时下载字节，尚未完成最终组装与 SHA256 校验。
- `model/` 下两个 safetensors 仍只是此前单流下载留下的约 35MiB/33MiB 不完整文件，不能用于加载 Skywork-4B。

当前结论：数据格式已备齐；模型安装和 RM 依赖安装未完成，尚不能训练。应先恢复可靠的下载连接并续装依赖，再重启完整验证流程。

## 已完成

- 从 120 部作品导出 1,080 个单标题对话输入，两平台各 60 部/540 标题；去掉同作品同名比较后得到 4,316 个潜在比较。它们是待选择和标注的比较池，训练偏好对为 0。
- 有效性、偏好、rubric、作品组和 split 字段保持待定；来源身份另存私有审计文件，盲标记录及 A/B 顺序随机化。
- 数据目录 `data/processed/reward/dual_platform_rm_v1_20261022/` 已同步到服务器安装目录的 `data/`，服务器逐文件 SHA256 校验通过。
- 格式说明在 `docs/dual_platform_rm_data_format.md`，训练参数草案在 `configs/platform_rm.skywork4b.draft.json`。专项测试 1 项通过，验证来源隔离、同名排除和未标注状态保留。
- 服务器目录 `~/title-lab-deploy/rm-skywork4b-20261022/` 已创建。安装 uv 0.13.5，并从发现的 `~/qwen-image-2.1/.venv` 复制出独立 `.venv`；其 Python 为 3.14.4，torch 为 2.14.1+cu130。原环境没有被修改。新副本的启动脚本路径已修正。
- 固定官方模型 `Skywork/Skywork-Reward-V2-Qwen3-4B` 的 HF revision `fd958fef475f323f4e6b195930e3dd918485c668`。小文件已经下载；两份 safetensors 权重分别约 4.97GB 与 3.08GB。

## 修复前安装状态（历史记录）

服务器下载较慢。Python 依赖安装与权重分块下载已转为独立后台进程，SSH 会话断开后继续。依赖从阿里云 PyPI 镜像下载；权重从同名 ModelScope 仓库下载，使用与官方 HF 权重一致的 SHA256 验证内容。下载和组装尚未完成，因此尚无完整模型加载、奖励评分或全模型反向验证的成功证据。

需要安装的训练包包含 Transformers 4.x、TRL 0.23.x、PEFT 0.17.x、Accelerate、bitsandbytes、datasets。依赖解析成功，首次镜像安装因连接超时退出，已记录为 `completion.attempt1.*` 并重新启动较长超时和重试的安装。安装成功后才生成 `requirements.lock.txt`；最终版本以该文件及 `environment_result.json` 为准。依赖安装临时使用仅回环可访问的 SSH 代理通道；模型分块下载走服务器直连镜像。

后台 `complete_install.sh` 已安排以下顺序：执行依赖安装、`uv pip check` 和锁定依赖；在随机小型 Qwen3 上验证 CUDA、LoRA 梯度及 NF4 运算，写 `environment_result.json`；等待两份权重完成哈希验证和组装；用真实 Skywork-4B 做量化加载、512-token 合成反向传播、适配器保存/重载和 RewardTrainer 数据加载检查，写 `smoke_result.json`。这些检查没有优化器 step，也不使用本批作品的偏好标签。

## 在服务器检查状态

```bash
cd ~/title-lab-deploy/rm-skywork4b-20261022
tail -n 20 dependencies-aliyun.log
tail -n 5 multipart1.log
tail -n 5 multipart2.log
tail -n 30 completion.log
cat completion.exit
cat environment_result.json
cat smoke_result.json
```

`completion.exit` 不存在表示后台尚未退出；0 且两个 result 均 passed 才表示安装及验证完成。非零须查看 `completion.log`；21/22 表示对应分块下载未完成即退出。不能只凭 `.venv` 或模型目录存在判定就绪。

本轮权重校验预期：

- `model-00001-of-00002.safetensors`：`42342dd35b502b2c3fa9bfaaec82f3f080458a9b251292fcf2916c000771b898`
- `model-00002-of-00002.safetensors`：`3d66e9f0a3e6fc2a22c03101c78cad6f1d407fd932f5e3207c4a0cfd46284488`（后续直接读取官方元数据纠正了预期哈希多写一位的问题）

正式训练前仍需 rubric、作品实体分区、双方有效性确认及平台偏好标签。需区分作品来源平台和目标评分平台；后续可让同一语境下的相同标题对分别获得两平台判断，检验模型是否真正使用平台条件。
