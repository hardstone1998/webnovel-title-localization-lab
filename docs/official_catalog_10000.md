# 官方小说目录扩展到 10000 条

## 入口

目录抓取器只接受可追溯的作品 ID，不猜测数字 ID，也不绕过验证码：

- 已有的起点/WebNovel 配对 CSV；
- WebNovel 官方 sitemap URL 或手工保存的 XML/XML.GZ；
- 阅文开放平台导出的 CSV、JSON、JSONL；
- 一行一个作品 ID 的 TXT 文件。

默认上限是每个站点 10000 个唯一 ID。实际数量取决于输入中可发现的官方 ID 数量。

## 运行

从目前可公开访问的 TapRead、Wuxiaworld、17K 官方 sitemap 生成跨站 10000 条队列：

```powershell
python scripts/crawl_official_publisher_catalogs.py --target-total 10000 --discovery-only
```

只抓英文站各 100 条详情验证字段；后续重复执行会复用已落盘的 sitemap 和详情页：

```powershell
python scripts/crawl_official_publisher_catalogs.py `
  --target-total 10000 `
  --details-source tapread `
  --details-source wuxiaworld `
  --detail-limit 100
```

当前一次实跑发现 TapRead 4278 个、Wuxiaworld 250 个、17K 20704 个唯一作品 ID，
并选出 10000 条队列。17K 详情页会对普通 HTTP 客户端返回 JavaScript 防护页；脚本会保存
响应并标记失败，不尝试绕过。其 sitemap ID 仍然是有效、可追溯的官方目录数据。

把新英文站记录与现有起点官方数据通过唯一双语标题和作者/出版社证据匹配：

```powershell
python scripts/match_publisher_catalog_by_reference.py
```

先做目录发现，不下载作品详情：

```powershell
python scripts/crawl_official_catalog_10000.py --target 10000 --discovery-only
```

若在线 sitemap 被人机验证拦截，可在浏览器中正常访问后手工保存官方 XML，再运行：

```powershell
python scripts/crawl_official_catalog_10000.py `
  --target 10000 `
  --webnovel-input D:\downloads\webnovel-sitemap.xml `
  --no-webnovel-sitemap `
  --source webnovel
```

导入阅文开放平台提供的起点作品 ID，同时导入 WebNovel ID：

```powershell
python scripts/crawl_official_catalog_10000.py `
  --target 10000 `
  --qidian-input data\imports\qidian_book_ids.jsonl `
  --webnovel-input data\imports\webnovel_book_ids.txt `
  --no-webnovel-sitemap `
  --source all
```

生成跨站候选和高可信名单：

```powershell
python scripts/match_official_catalog_by_reference.py
```

## 中间数据

新三站目录抓取器写入：

- `data/external/official_publisher_catalogs/raw/sitemaps/`：官方 sitemap 原始响应；
- `data/external/official_publisher_catalogs/discovery/crawl_queue.csv`：10000 条去重队列；
- `data/external/official_publisher_catalogs/raw/books/`：详情页原始响应；
- `data/external/official_publisher_catalogs/normalized/`：标准化详情 JSONL；
- `data/external/official_publisher_catalogs/logs/`：逐请求发现和详情日志；
- `data/external/official_publisher_catalogs/manifest.json`：本次发现、选择、成功及失败统计。

- `data/external/official_novel_metadata/raw/discovery/`：原始 sitemap 或拦截响应；
- `data/external/official_novel_metadata/discovery/crawl_queue.csv`：去重后的抓取队列和来源；
- `data/external/official_novel_metadata/raw/qidian/`：起点原始详情页；
- `data/external/official_novel_metadata/raw/webnovel/`：WebNovel 原始详情 JSON；
- `data/external/official_novel_metadata/normalized/`：标准化 JSONL；
- `data/external/official_novel_metadata/logs/`：逐请求成功/失败日志；
- `data/external/official_novel_metadata/catalog_manifest.json`：目标数、发现数、成功数和失败原因。

## 匹配约束

自动新增的映射必须同时满足：

1. 起点官方中文标题唯一命中一条本地双语参考记录；
2. WebNovel 官方英文标题也唯一命中同一条参考记录；
3. 再用出版社、作者别名、章节数、完结状态和译者信息评分；
4. 章节比例低于 0.60 的冲突映射不会进入高可信名单。

本地 NovelUpdates 快照仅用于提供中英文别名桥，不作为最终元数据。最终标题、作者、分类、简介、状态和章节数均取自对应官网缓存。

阅文开放平台接入需要商务合作、审核、appKey 和 IP 白名单：<https://open.yuewen.com/docs/1000.html>。
