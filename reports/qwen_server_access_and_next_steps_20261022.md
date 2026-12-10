# Qwen 服务器连通性与下一步数据试验

检查日期：2026-10-22。服务器地址由用户更新为 `<user>@<gpu-host>:2222`。

## 本次实际检查结果

- 旧地址 `<gpu-host-old>:2222` 连接超时；新地址的 SSH 服务可响应。
- 新地址提供的 SSH 主机密钥与旧地址保存的密钥匹配（通过 `HostKeyAlias` 严格校验）。
- 用本机现有 SSH 公钥以非交互方式登录时，服务端返回 `Permission denied (publickey,password)`；随后使用用户提供的密码成功登录。密码没有写入项目文件。
- 服务器是 Ubuntu 26.04.1 LTS / WSL2，主机名 `<wsl2-host>`；`ollama.service` 为 `active`。`ollama list` 包含 `qwen3-title-candidates-v1:latest`（ID `a819a431268b`，列表大小 5.0 GB）。
- 向本机 Ollama `/api/generate` 发送合成幻想故事标题请求（`stream=false`、`think=false`、`num_predict=48`），返回 HTTP 200，标题为 `Whispers of the Hidden Realm`，总耗时约 6.57 秒，其中模型加载约 6.27 秒。这证明当前别名能够完成一次推理；尚未证明批量生成稳定性。
- `nvidia-smi` 不在普通 `PATH`，但 `/usr/lib/wsl/lib/nvidia-smi` 可用。实测 GPU 为 NVIDIA GeForce RTX 4060 Ti，显存 16,380 MiB，检查时已用 6,227 MiB；推理后的 `ollama ps` 显示该模型 100% GPU、上下文 4096。
- `df -h ~` 显示 WSL 根文件系统可用约 907 GB。上述显存占用是模型加载后的瞬时值，不能当作第二个模型部署时的可用显存保证。

可在拥有密码的交互终端中沿用已核对的旧主机密钥访问新地址：

```powershell
ssh -o HostKeyAlias="[<gpu-host-old>]:2222" -p 2222 <user>@<gpu-host>
```

再次登录后可做只读检查：

```bash
hostname
systemctl is-active ollama
ollama list
ollama ps
/usr/lib/wsl/lib/nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
df -h ~
```

最小生成请求已通过。批量试验前还需核查模型摘要与项目文档所记的 GGUF SHA256、别名及参数版本；新模型或新配置用新实验 ID，不覆盖旧候选。

## 先跑哪些新样例

第一个小批次建议 24 部作品：WebNovel 与 TapRead 各选 Urban 6 部、Fantasy 6 部。当前本地无简介复核信号、无精确冻结标题重合的作品中，WebNovel 这两类分别有 19、20 部；TapRead 分别有 378、54 部，足以构成这个小批次。此选择只为在两平台共同题材上检验流程，不代表两个平台整体分布。

为每部作品固定修复后的同一份简介与题材，遮蔽官方标题自引用。分别让现有 Qwen 与一个不同模型家族在两种相同策略下各生成两个候选，总计约 `24 × 2 模型 × 2 策略 × 2 标题 = 192` 个候选。生成时不要提供官方标题；记录每次模型摘要、参数、prompt、当前语境哈希、结果与失败。允许合格的单词标题，避免重现旧脚本的长度捷径。

先验证 Qwen 在 WebNovel 新语境和修复后的 TapRead 语境上都能稳定输出；第二个模型在确认权重来源、许可证、量化大小和可用资源后再部署。16 GB GPU 和约 907 GB 可用磁盘空间现已在新地址核实。可考虑一个顺序运行的非 Qwen 7B/8B 量化生成模型；不要求两个模型同时常驻 GPU。模型家族和权重的具体选择须记录来源与版本。

## 为什么需要另一模型，但不急于部署奖励模型

旧数据的官方标题固定为 chosen，Qwen 候选固定为 rejected。增加一个生成器可降低“识别 Qwen”的捷径，但若新生成器也永远被判负，标签仍与来源绑定。因此先把多来源候选变成盲评池：在同一作品内比较 Qwen 对 Qwen、新模型对新模型、跨模型、官方对有效生成标题，允许任一侧胜出、平局或双方无效。先做情节忠实和英语有效性判断，再对双方都有效的标题标注平台风格偏好。

小批次验收：候选数量与来源完整；不存在标题泄漏进生成 prompt；同模型有效候选对可形成有意义偏好；失效候选有独立错误标签；WebNovel 与 TapRead 的结果按共同题材分别报告。验证通过后再扩展题材和作品数，并按 `docs/platform_reward_model_implementation_plan.md` 训练有效性模型与平台风格 RM。

当前不建议先在服务器部署另一款奖励模型。奖励模型的瓶颈是可靠标签、生成器泛化和目标平台评估集；现有 Qwen 已通过单条健康检查，下一步核对模型版本并跑跨平台小样，再为候选多样性增加一个独立生成家族，最后才按固定数据版本训练 RM。
