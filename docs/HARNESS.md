# Agent / 自动化测试接口（harness）

`scripts/harness.py` 是给玩家代理、回归脚本和外部程序用的**无头 JSON 接口**：
不需要解析中文终端输出，也不需要图形界面。所有子命令都直接复用正式游戏逻辑
（`Game.execute` / SQLite 存档），不绕过规则。

## 快速上手

```bash
# 新建世界（离线确定性 Mock，秒级）
python3 scripts/harness.py new --db data/h.db --seed 7 --mock

# 逐行执行指令（stdin 或 --script），每条输出一行 JSON
printf 'look\ninspect\ntalk\nquit\n' | \
  python3 scripts/harness.py repl --db data/h.db --mock

# 批量执行指令文件
python3 scripts/harness.py script scripts/demo.txt --db data/h.db --mock

# 结构化观察快照（玩家、周围 NPC/物体/格子、事件、规则补丁、动作）
python3 scripts/harness.py observe --db data/h.db --radius 8 --mock

# 结构化一致性审计（确定性检查；加 --llm 再跑模型语义审计）
python3 scripts/harness.py audit --db data/h.db --mock --fail-on medium

# 真实本地模型（配置指向 9931）
python3 scripts/harness.py new --db data/h9931.db \
  --config configs/local9931.json --seed 7
python3 scripts/harness.py repl --db data/h9931.db \
  --config configs/local9931.json --script scripts/demo.txt
```

通用参数：

| 参数 | 说明 |
| --- | --- |
| `--db PATH` | SQLite 存档路径（默认 `data/harness.db`） |
| `--config PATH` | 配置文件（如 `configs/local9931.json`） |
| `--cache PATH` | 覆盖 LLM 缓存路径 |
| `--mock` | 强制确定性 Mock 后端（零网络） |
| `--world-id N` | 指定世界 id（缺省取最新） |
| `--allow-mixed` | 允许用不同后端读写同一存档（默认拒绝） |
| `-v/--verbose` | 输出异常堆栈/详细日志到 stderr |

`repl`/`script` 默认执行 `Game.check_backend_matches()`：如果存档由真实模型生成而
当前用 Mock（或反之），会拒绝并返回错误，防止把真实文本覆盖成 Mock 文本。

## `new`

新建世界并返回单个 JSON 对象：

```json
{
  "ok": true,
  "world_id": 1,
  "name": "翠环界",
  "era": "星陨纪",
  "seed": 7,
  "summary": "……",
  "premise": "……",
  "magic": "……",
  "tech": "……",
  "genre": "frontier",
  "backend": "mock",
  "tick": 0,
  "player": {"name": "旅人", "x": 71, "y": 71, "hp": 30, "hp_max": 30,
             "atk": 5, "def": 2, "level": 1, "gold": 0},
  "llm": {"backend": "mock", "stats": {"calls": 7, "cache_hits": 0}}
}
```

可选 `--seed N`、`--hint TEXT`、`--genre KEY`（`frontier`/`folklore`/`age_of_sail`/
`industrial`/`eastern`/`post_ruin`/`auto`，缺省读配置 `world.genre`）、`--no-story`（新世界后不立即生成任务线）。
失败时返回 `{"ok": false, "error": "..."}` 且退出码为 1。

## `repl` / `script`：JSON Lines 协议

每条成功解析的指令输出一行 JSON（空行与 `#` 注释跳过）：

| 字段 | 说明 |
| --- | --- |
| `ok` | 指令执行过程是否无异常 |
| `cmd` | 原始指令文本 |
| `out` | 捕获到的终端输出（`look` 地图、`inspect` 描述等） |
| `llm_calls` | 本条指令触发的 LLM 调用次数（缓存命中不计） |
| `llm_ms` | 本条指令在 LLM 调用上花费的毫秒数 |
| `tick` | 指令执行后的游戏小时 |
| `player` | 玩家状态快照（名字、坐标、HP、攻击/防御、等级、金币） |
| `errors` | 异常字符串列表；正常为空 |

示例：

```json
{"ok": true, "cmd": "talk 灰烬 你好", "out": "灰烬：……\n", "llm_calls": 1,
 "llm_ms": 812.4, "tick": 1, "player": {"name": "旅人", "x": 70, "y": 71,
 "hp": 30, "hp_max": 30, "atk": 5, "def": 2, "level": 1, "gold": 0}, "errors": []}
```

`quit`/`exit`/`q` 也会输出一行然后结束。某条指令抛异常时 `ok=false`、`errors`
带异常类型与消息，会话仍继续下一条（除非异常本身终止）。`llm.stats` 是进程级
计数，跨进程观察时只反映当前进程；回归脚本按每条指令的 `llm_calls` 统计。

## `observe`

输出对齐的 JSON 快照（只读，不推进时间）：

* `world`：id、名称、纪元、概要、`premise/magic/tech/genre`、国家列表
* `backend`、`tick`、`day`、`hour`、`player`
* `quest`：当前任务线（标题、概要、状态、data）
* `nearby`：
  * `npcs[]`：基础字段 + `mood`（规范英文枚举）+ `mood_label`（中文显示）+
    `sim` 需求（hunger/fatigue/anger/morale/condition/derived_mood）
  * `objects[]`：id、名称、kind、描述、坐标、solid、alive、HP
  * `tiles[]`：坐标、地形、地名、描述、detail、已探索标记
* `events[]`：附近事件 + 最新世界事件（按 tick 倒序），含结构化 `data`
* `pending_events`：尚未叙述的引擎事实条数
* `rules`：被改写的规则与默认值对比、`describe()`、累计被拒记录
* `patches`：数据库里的运行时补丁（rule/hook/code）
* `actions`：已学会的可复用动作
* `llm`：当前进程后端与调用统计

`--radius N` 控制观察半径（默认 8）。

## `audit`：结构化一致性审计

`audit` 先跑**确定性不变量检查**，输出统一格式：

```json
{
  "world_id": 1,
  "world": "翠环界",
  "tick": 10,
  "backend": "mock",
  "counts": {"high": 0, "medium": 0, "low": 1, "total": 1},
  "contradictions": [
    {"category": "B", "severity": "low", "check": "ghost_memory_about",
     "where": "memory#1", "issue": "……", "evidence": "……",
     "source": "deterministic"}
  ],
  "llm": {"ran": false, "verdict": "", "contradictions": 0}
}
```

确定性检查类别（`check`）：

* **事件与时间**：`event_time_out_of_range`（tick 越界）、`duplicate_collapse`
  （同一人未恢复连续倒下）、`duplicate_died`、`activity_after_death`
  （死后仍有模拟行为）、`time_wording_out_of_range`（“第N天”超过当前天数）
* **NPC 不变量**：`npc_dead_with_hp`、`npc_hp_over_max`、`npc_corpse_with_hp`、
  `invalid_mood`、`invalid_condition`、`npc_on_solid_terrain`、
  `npc_on_solid_object`、`npc_on_player`、`npc_overlap`、`duplicate_npc_name`
* **物体不变量**：`object_without_tile`、`object_solid_mismatch`、
  `object_hp_over_max`
* **文本与改写**：`unsupported_rewrite`（出现“此前/又/再次”等措辞但没有旧貌基线）、
  `english_leak`（中文文本夹带英文单词/状态名）
* **幽灵引用/失忆**：`ghost_relation`（关系边指向不存在的人物/国家）、
  `ghost_memory`（记忆属于不存在的 NPC）、`ghost_memory_about`（低危）、
  `ghost_story_ref`（任务线 `data.refs` 指向不存在的实体）

`--llm` 会额外把整份档案（物体、人物与记忆、事件、关系、任务线、对话）交给模型，
按提示词输出 A/B/C/D 类矛盾，`source` 为 `llm`。Mock 后端下该步骤返回空结果。

参数：

* `--fail-on low|medium|high`：达到该严重度即返回非零退出码（默认 `medium`）
* `--seed N`：审计提示词 seed（默认 1234）
* `--report PATH`：`.json` 写完整 JSON；其他后缀写 Markdown 报告
* 退出码：`0` 无达到阈值的问题；`1` 有问题（或运行失败）；`2` 无法连接模型

## 固定回归

`scripts/regress_eval.py` 通过 harness 跑固定全流程：

```
new -> look -> inspect -> 走到最近 NPC 相邻格 -> talk -> attack
    -> do 自由动作 -> wait -> observe -> 新进程 reload -> audit
```

```bash
python3 scripts/regress_eval.py                 # Mock，秒级
python3 scripts/regress_eval.py --real          # 9931 真实模型
python3 scripts/regress_eval.py --real --llm-audit --seed 42
```

输出：`outputs/regress_eval_{mock|real}.json`（步骤结果、计数、矛盾列表）与
`outputs/regress_eval_{mock|real}.jsonl`（全部命令原始记录）。存档位于
`data/regress_eval_{mock|real}.db`。真实模式默认复用 `configs/local9931.json`
的缓存，重复运行会命中缓存。回归全部通过退出码为 0，否则为 1。
