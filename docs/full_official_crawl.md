# 全量官方目录采集

使用 `D:/Software/anaconda/anaconda/python.exe`（项目兼容的 Python 3.10）。
当前三个任务覆盖缓存官方 sitemap 中 TapRead 4278、Wuxiaworld 250、17K 20704 个 ID。
这些是官网目录条目，可能包含已下架作品，并不代表全部都有中文译本或英文译本。

每个站点独立运行以下命令，将 source 替换为 tapread、wuxiaworld 或 17k：

```powershell
& D:/Software/anaconda/anaconda/python.exe scripts/run_full_official_catalog.py --source 17k
```

中英文匹配及完整数据导出在本次任务期间每分钟执行一次，三站进入终止状态后退出：

```powershell
& D:/Software/anaconda/anaconda/python.exe scripts/watch_full_official_catalog.py
```

所有中间数据位于 `data/external/official_publisher_catalogs/`：

- `progress/{source}.json`：实时成功、完整、失败数量及当前 URL。
- `checkpoints/{source}/{id}.json`：每条成功记录的原子检查点，重启时自动恢复。
- `raw/books/`：页面原始响应；17K 保存正常浏览器渲染后的 HTML。
- `normalized/`：每 25 条刷新一次的详情集。
- `complete/`：标题、作者、分类、简介、来源链接全部非空的数据集。
- `full_run_report.json`：自动汇总与匹配状态。
- `logs/`：运行日志。

17K 通过普通浏览器会话 `full-17k` 导航采集。当页面无法提供有效作品元数据时，
该站会标记 `needs_attention`、写入当前 URL 并保留会话。人工打开对应页面正常处理
验证后，再执行该站命令可继续；脚本不自动作答验证码。网页下架、网络错误和验证
需要区分，不能仅凭缺少元数据就认为一定有验证码。

同一站点不能重复启动；`running.lock` 防止两个进程写同一文件。如果系统强制结束
进程，先核对 progress 内 PID 已退出，再移除该站遗留锁文件。不要在进程仍运行时删除锁。

本机需要保持运行和联网；系统休眠期间采集会暂停。匹配器目前支持起点和新采集的
17K 中文数据，使用双语参考标题、作者、出版社证据。完整字段不等于人工验证准确。
