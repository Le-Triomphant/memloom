# memloom

[English](README.md) | 简体中文

**memloom** 是一个面向单机多 Agent 编程工作流（MCP 兼容 IDE / CLI 助手）的**本地优先、离线可退化、带安全护栏的共享记忆中枢**。

系统以人类可读的 Markdown/JSONL `vault/` 作为唯一真源，投影为随时可重建的 SQLite 索引（`FTS5` + `sqlite-vec`），通过 `stdio` 暴露 6 个 MCP 工具，并提供带严格溯源与人工审批门禁的睡眠整合（sleep consolidation）。

## 核心特性

- **双向量表与指纹隔离**：通过 `EmbeddingFingerprint` 严格隔离在线主表与本地 CPU 兜底副表，换模型不混空间；检索支持三级优雅退化：`hybrid_primary -> hybrid_offline_fallback -> fts_fallback`。
- **`local_only` 本地隐私硬分流**：标记 `local_only=True` 的记忆与 `mode="local"` 的查询仅走本地 CPU 副表与 `FTS5`，不触达云端嵌入或睡眠整合 API。
- **Markdown/JSONL 真源与可重建 SQLite 索引**：全部权威数据存放在 `vault/`（支持可选 Git 自动提交）。`cache/memory.db` 可随时删除并通过 `memloom rebuild` 确定性重建。
- **跨进程有序锁与安全护栏**：四级可重入跨进程锁（`tick -> maintenance -> vault -> db`，兼容 Windows `msvcrt` 与 POSIX `fcntl`）；写入前密钥检测与脱敏；检索显式区分 `untrusted_memory` 与 `procedural_rule`；睡眠整合使用严格 JSON Schema 校验，遇上游超时/HTTP 524/5xx 或字段校验失败时支持有界自适应缩批与结构化故障诊断（并严守模糊超时单次不重试的防重复计费护栏）；高风险变更强制进入 `review_queue` 等待人工审批。
- **本地回环 Web 控制台（`memloom web`）**：零新增第三方依赖的纯标准库本地 Web 控制台，复用 `agent_memory.config_wizard` 提供可视化配置中心（预设、只写不回显的 `.env` 密钥管理、`dry-run` 预览与连通性探测）、记忆浏览器（`hybrid` / `local` / `fts`、`scope`/归档/过期筛选、`local_only` 与 `procedural_rule` 标识、详情查看及 `pin`/`unpin`/`archive`/`unarchive` 生命周期操作）、`review_queue` 审批与 `status`/`doctor`/熔断器诊断面板。强制仅允许回环地址绑定，并对写接口实施 `Host`/`Origin` 白名单与启动期随机 Session Token 防护。
- **Schema 演化**：支持版本化数据库迁移、savepoint 回滚与启动兼容性检查（`memloom init` / `memloom doctor`）。
- **冷区软归档与长期免维护**：基于时间与命中率的冷区软归档（`pin` / `unpin` / `archive` / `unarchive` / `archive-cold`）、孤儿向量表安全回收（`gc-vectors`）、死信队列重试（`requeue-dead-letters`）以及电源感知低频维护（`maintain`：含 `git gc`、WAL checkpoint 与带磁盘余量护栏的 `VACUUM`）。
- **作用域与有效期**：支持项目/工作区 `scope` 过滤、精确匹配加权与严格隔离（`--strict-scope`），以及时间有效期过滤（`--include-expired` / `--as-of`）。
- **可移植脱敏导入导出**：支持跨平台 `.zip` 或目录迁移包（`memloom export` / `memloom import --dry-run`），校验哈希、清洗本机绝对路径，默认排除 `local_only` 数据。
- **中英文友好混合检索**：`jieba` 分词 + 双 `FTS5` 索引 + 条目级 RRF 融合，结合 `max_chunks_per_item` 与 `token_budget` 自动裁剪。
- **可选离线会话导入工具**：[`contrib/importers/`](contrib/importers/README.md) 提供独立脚本，用于离线提取、脱敏、TF-IDF 聚类打包精炼与跨源去重本地历史会话，与核心 MCP 服务完全解耦。

## 架构概览

```mermaid
flowchart LR
    A["MCP 客户端 / CLI / 本地 Web 控制台"] --> B["memloom (MCP stdio / CLI / 回环 Web)"]
    B --> C["安全护栏 (redact / block)"]
    C --> D["vault/ (Markdown + JSONL 真源)"]
    D --> E["SQLite 索引 (可重建)"]
    E --> F["FTS5 (jieba + trigram)"]
    E --> G["vec_primary (云端主表)"]
    E --> H["vec_offline_fallback (CPU ONNX)"]
    B --> I["睡眠整合器 (LLM + JSON Schema)"]
    I --> J["review_queue (人工审批)"]
    I --> D
```

## 安装

需要 Python 3.12+。

```bash
# 核心引擎（CLI + MCP 服务 + FTS5 + OpenAI 兼容云嵌入）
pip install -e .

# 可选：本地 CPU int8 离线兜底副表（硬锁 CPUExecutionProvider）
pip install -e ".[offline-cpu]"

# 可选：contrib/importers 多帧 zstd 解压支持
pip install -e ".[importers]"

# 开发与测试依赖
pip install -e ".[dev]"
```

安装后同时提供 `memloom` 与兼容别名 `agent-memory`，内部 Python 包名保持 `agent_memory`。

## 快速开始

1. 使用内置配置向导快捷配置向量嵌入与睡眠整合接口（原子写入 `MEMLOOM_HOME` 下的 `config.toml` 与 `.env`；未设置时默认回退 `~/.memloom`，并兼容读取 `AGENT_MEMORY_HOME`）：

   ```bash
   # 交互式配置向导（支持别名 `memloom setup`）
   memloom configure

   # 只读查看当前生效配置与脱敏密钥状态
   memloom configure --show

   # 非交互自动化预览与落盘（从环境变量读取密钥，避免明文留在 shell 历史）
   memloom configure --non-interactive \
     --embed-preset openai --embed-key-from-env OPENAI_API_KEY \
     --consolidate-preset deepseek --consolidate-key-from-env DEEPSEEK_API_KEY \
     --dry-run
   ```

   留空 API Key 也可正常工作（写入会进入云嵌入待补队列，检索自动退化至本地 CPU 副表或 `FTS5`）；如需手工编辑，也可直接复制 `config.example.toml` 与 `.env.example`，或启动本地回环 Web 控制台进行可视化配置、记忆浏览、审批与健康排查（复用同一套 `agent_memory.config_wizard` 预设目录、参数校验、无损写入与连通性探测引擎）：

   ```bash
   memloom web --host 127.0.0.1 --port 8765
   ```

2. 初始化目录、本地 Git 仓库与 SQLite 表结构：

   ```bash
   memloom init
   memloom status
   ```

3. 写入与检索记忆：

   ```bash
   memloom write "SQLite WAL 并发写入需配置 busy_timeout 避免锁超时。" --title "WAL timeout" --tags sqlite wal
   memloom search "SQLite 并发锁" --mode hybrid
   ```

   对于不允许离开本机的私密条目：

   ```bash
   memloom write "仅限本地保存的环境备注" --local-only --scope project:demo
   memloom search "环境备注" --mode local --scope project:demo
   ```

## 常用 CLI 命令

| 命令 | 说明 |
| --- | --- |
| `memloom configure`（`setup`） | 交互式或 `--non-interactive` 快捷配置接口与密钥（支持 `--show`、`--dry-run`、`--test`、`--json`） |
| `memloom web` | 启动本地回环 Web 控制台（`--host 127.0.0.1`、`--port 8765`、`--no-browser`），可视化管理配置、记忆、审批与健康状态 |
| `memloom init` | 初始化 `vault/` 目录、本地 Git 仓库与 SQLite Schema |
| `memloom write` | 写入记忆（`--layer`、`--title`、`--tags`、`--local-only`、`--pinned`、`--scope`、`--no-embed`） |
| `memloom search` | 检索记忆（`--mode hybrid\|local\|fts`、`--top-k`、`--budget`、`--scope`、`--strict-scope`、`--include-archived`、`--include-expired`、`--as-of`） |
| `memloom get <id>` | 按 ID 查看完整条目与溯源信息 |
| `memloom embed` | 补齐待处理的 `pending_embed` 向量队列 |
| `memloom consolidate` | 对待整理 `inbox` 条目执行睡眠整合 |
| `memloom tick` | 运行单实例短生命周期维护 tick |
| `memloom rebuild` | 从 `vault/` 确定性重建 `cache/memory.db` |
| `memloom status` | 查看积压、向量覆盖率、待审批与电源状态 |
| `memloom doctor` | 执行只读健康、Schema、WAL、Git 与死信检查 |
| `memloom requeue-dead-letters` | 将超过重试上限的 `pending_embed` 死信重新入队 |
| `memloom review` | 查看、批准或拒绝 `review_queue` 提议 |
| `memloom archive-cold` | 软归档长期未命中的冷区记忆（支持 `--dry-run`） |
| `memloom pin / unpin / archive / unarchive <id>` | 管理单条记忆的冷区生命周期 |
| `memloom gc-vectors` | 检查并安全清理孤儿向量表（支持 `--dry-run`） |
| `memloom maintain` | 低频防膨胀维护（`git gc`、WAL checkpoint、带护栏 `VACUUM`，支持 `--dry-run`） |
| `memloom import-memory-md` | 幂等导入 Markdown 笔记文件 |
| `memloom export <output>` | 导出脱敏可移植迁移包（`.zip` 或目录，默认排除 `local_only`） |
| `memloom import <input>` | 校验并幂等导入可移植迁移包（支持 `--dry-run`） |

## MCP 接入示例

在任意支持 MCP stdio 的客户端配置中添加：

```json
{
  "mcpServers": {
    "memloom": {
      "command": "python",
      "args": ["-m", "agent_memory.mcp_server"],
      "env": {
        "MEMLOOM_HOME": "/path/to/memloom-home"
      }
    }
  }
}
```

暴露的 6 个 MCP 工具：

- `memory_write`
- `memory_search`
- `memory_get`
- `memory_consolidate`
- `memory_review_list`
- `memory_status`

## Windows 计划任务

在 Windows 下可注册每 10 分钟运行一次的短生命周期交互式维护任务（零常驻内存）：

```powershell
pwsh -NoProfile -File scripts\register_task.ps1
# 卸载：
pwsh -NoProfile -File scripts\unregister_task.ps1
```

省略 `-RootDir` 时，`register_task.ps1` 会依次读取 `$env:MEMLOOM_HOME`、`$env:AGENT_MEMORY_HOME`，否则自动从 `scripts/` 向上推导项目根目录。

## 平台能力边界

- **电源与空闲探测（`power.py`）**：AC/电池与用户空闲探测使用 Windows 原生 API；在 Linux 与 macOS 下自动优雅降级，不报错崩溃。
- **纯 CPU 兜底**：可选 `[offline-cpu]` 后端硬锁 `CPUExecutionProvider`，避免唤醒独显。

## 离线 CPU 嵌入选型参考基准

> 单机笔记本 CPU 中文小样本参考基准（x86-64 移动处理器，ONNX `CPUExecutionProvider`，零独显分配）：

| 模型 | 量化 / 维度 | 硬盘体积 | 冷加载 | 单句延迟 | 100 条批处理 | 峰值 RSS | 中文同义 Top-1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `bge-small-zh-v1.5` | int8 / 512 | 23.3 MB | 0.19 s | 1.5 ms | 0.10 s | 171 MB | 6/6 |
| `Qwen3-Embedding-0.6B` | q4 / 1024 | 882.7 MB | 1.96 s | 59.3 ms | 7.30 s | 1485 MB | 6/6 |

默认离线兜底副表采用 `bge-small-zh-v1.5` int8（在该参考测试下体积约小 38 倍、单句约快 40 倍、峰值 RSS 约低 8.7 倍）。

## 运行测试

```bash
pytest
```

如需同时运行真实本地 ONNX CPU 兜底集成测试，可将 `MEMLOOM_TEST_MODEL_DIR` 指向本地 `bge-small-zh-v1.5` ONNX 模型目录；未设置时该用例自动跳过。

## 开源协议

[MIT](LICENSE)
