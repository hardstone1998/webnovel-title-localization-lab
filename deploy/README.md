# Skywork 4B RM 评分服务

启用独立配置后，主项目生成候选并完成原有格式校验和去重，然后调用 RM 的 `POST /v1/rewards`。GPU 服务返回原始奖励。当前 Skywork 实验配置通过 `min_fidelity_percentile` 将原候选池 F 百分位低于 20 的标题过滤，随后在通过筛选的候选池中重新计算各维度百分位。F 权重为 20%，其余维度的权重按原比例缩至原来的 8/9。门槛依据 RM 相对排名，独立事实审核仍关闭。GM 使用作品语境，平台画像和同题材书名参照为空。D2 权重为 0，跳过推理。

## 调用已部署服务

从 Windows 项目环境使用 SSH 转发。输入密码后保持该终端运行。

```powershell
ssh -N -o ExitOnForwardFailure=yes -p 2222 -L 127.0.0.1:8765:127.0.0.1:8765 <user>@<gpu-host>
```

在另一个终端启动项目 API：

```powershell
Invoke-RestMethod http://127.0.0.1:8765/readyz
$env:RM_CONFIG_PATH = "configs/reward.skywork_v3.json"
.venv/Scripts/python -m uvicorn app.main:app
```

继续使用项目的 `POST /v1/title-localizations`。生成端使用原有项目配置。响应中的 `score_type` 为 `rm_rank_percentile`，返回通过门槛的排名和池内相对分。CLI 使用 `--rm-config configs/reward.skywork_v3.json`，排名 JSON 保留所有候选的逐维原始奖励和原池 F 百分位。被过滤的候选标记为 `eligible: false`，综合分为空。配置中的 `weights` 为整数比例，除以 `weight_total` 后得到各维度权重，旧配置省略该字段时按 100 计。

## 在相同服务器上重新部署

服务位于 `~/title-lab-deploy/skywork-rm-api`。沿用已有训练环境、底座和 Pairwise adapter。将 `app/llm/rm_server.py`、`app/llm/rm_prompts.py` 复制到服务目录的 `app/llm/`，将 `deploy/skywork-rm.service` 放到 `~/.config/systemd/user/`。首次部署的 HTTP 依赖安装在服务专用目录。

```bash
cd ~/title-lab-deploy/skywork-rm-api
~/.local/bin/uv pip install --python ../rm-skywork4b-20261022/.venv/bin/python \
  --target deps 'fastapi==0.165.1' 'uvicorn==0.55.0'
systemctl --user daemon-reload
systemctl --user enable skywork-rm
systemctl --user restart skywork-rm
curl -fsS http://127.0.0.1:8765/readyz
journalctl --user -u skywork-rm -n 30 --no-pager
```
