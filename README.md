# LLM-PCG 开放世界 Roguelike

一个**没有图形界面**的文字 roguelike：世界的历史演化（国家、民族、魔法、科技、矿产、农业、天气）、
每一格的地貌与物体描述、NPC 对话与故事线，全部由本地大模型实时生成。
世界风格由**题材预设**锚定（中古边镇默认、乡土志怪、大航海港湾、煤铁工业、东方江湖、接地气废土），
追求"熟悉感 + 戏剧性"，用一句话前提、3 个文化锚点和 ≤5 个通俗专名约束用词，不堆砌生造术语；
移动、战斗、掉落等简单逻辑由 Python 完成。所有 LLM 产物写进 SQLite，随玩随存。

* 地图按 **树状 LOD 分层**（世界 → 区域 → 子区域 → 地块 → 格子 → 物体）自顶向下按需生成，
  子层只读父层摘要，因此上下文占用与**地图面积无关**。
* 演化按 LOD 各自的时钟推进，局部演化同时参考**数据库中的相邻对象**与**更高层级的演化结果**。
* 玩家只看得到周围 **16x16** 的格子；"点击"某格用 `inspect x y` 查看说明。

## 快速开始

```bash
# 1) 需要 OpenAI 兼容服务（默认 127.0.0.1:8080，llama.cpp 亦可）
python3 scripts/check_llm.py            # 连通性与生成速度自检

# 2) 新建世界（真实模型；默认题材 frontier 中古边镇）
python3 main.py --new
python3 main.py --new --genre folklore --hint "多写庙会与宗族"   # 指定题材与额外要求
python3 main.py --new --genre auto --seed 7                     # 按 seed 自动选题材

# 3) 继续最近的存档
python3 main.py --load

# 4) 离线试玩：不需要模型，使用确定性 Mock 后端
python3 main.py --new --mock --genre industrial

# 5) 非交互跑一段指令
python3 main.py --new --mock --script scripts/demo.txt
```

零第三方依赖（仅 Python 3.10+ 标准库）。数据默认在 `data/world.db`。

## 指令

| 指令 | 说明 |
| --- | --- |
| `look` / `l` | 刷新周围 16x16 视图与状态栏 |
| `move <w\|a\|s\|d\|n\|e\|nw\|...>` | 移动一格（推进 1 小时） |
| `goto <x> <y>` | 朝目标走一格 |
| `inspect [x y]` | 查看某格说明（缺省脚下）——即"点击格子" |
| `talk [名字] [内容]` | 与相邻人物实时对话 |
| `attack [名字]` | 攻击相邻目标（Python 战斗 + LLM 战报） |
| `wait [小时]` | 原地等待，推进世界演化 |
| `story` / `newstory` | 查看 / 立即生成任务线 |
| `journal [n]` | 最近事件（含世界级大事） |
| `talk` 时 NPC 会记住你 | 每个 NPC 有长期记忆账本（`npc_memory`），超限时由 LLM 压缩而非丢弃 |
| `world` | 世界圣经（题材 / 前提 / 专名表 / 国家 / 魔法 / 科技） |
| `stats` | 数据库规模与 LLM 调用/缓存统计 |
| `auto <n>` | 自动探索 n 步 |
| `do <自由描述>` | **让大模型把你想要的任何事变成行动**；无法识别的输入也默认走这里 |
| `actions` | 查看已学会的动作（之后可直接 `do <名字>` 复用，不再花 LLM 调用） |
| `rules` | 查看被改写过的世界法则与钩子（运行时 monkey patch） |
| `help` / `quit` | 帮助 / 退出（自动存档） |

### 自由动作

```
do 向下挖一条通往地底的竖井
do 砍倒东南方那棵树
do 把尸体拖到火堆边烧掉
```

模型会把文本翻译成一个**动作程序**：一串白名单效果（改地形 / 增删物体 / 移动 / 治疗 /
给予物品 / 记事件 / 改关系 / 写记忆…）+ 耗时；可复用的动作会被存成新指令。
它也可以选择**改写游戏本身**：

```
do 我要对这片土地施加诅咒：从此所有活着的东西说话不能超过十个字
```
模型会装上一条 `rule`（`npc_speech_max_chars=10`）或一段沙箱代码/hook，此后 NPC 真的只能
说十个字——而且写进存档，重开仍然生效。世界演化（`type=patch`）也能触发同类改动。

加 `-v/--verbose` 可打印每次 LLM 调用的任务名、估算输入与耗时。

## 子系统是连起来的

砍了一个 NPC，他不会下一行还跟你寒暄：挨打会让他愤怒、转为敌对、记下怨恨、
与你结成死敌关系边；对话被**硬门禁**拦下（且不消耗 LLM 调用），并提示你该先怎么让他冷静。
当着别人的面杀人，目击者会按关系做出确定性反应；尸体以 `†` 留在地图上。

```
python3 scripts/qa_logic.py     # 17 项跨子系统因果断言，mock 秒级
```

## 两层世界：程序仿真 + 大模型

世界的**算术**由代码负责，**意义**由模型负责：

* **确定性基座**（`src/pcg/sim.py`，零 LLM 调用）：NPC 的饥饿/疲惫/愤怒/士气按速率变化，
  情绪由需求派生，阈值触发离散后果（觅食、饿死、暴怒、昏睡、动摇），火会烧尽、
  食物会腐败、关系按周回落。`advance(240)` 是一次 O(NPC) 的闭式积分，不是 240 次循环。
* **大模型**只做四件事：给 NPC 气质、把数字读成叙事、用 `sim_npc` 钩子逐人干预、
  用 `rule/hook/code` 补丁改写基座常数。

```
do 我要让这片土地上的活物不必再进食，饥饿的增长从此为零
```
→ 模型装上 `hunger_rate=0`，此后所有 NPC 的饥饿不再增长（写进存档，重开仍生效）。

## 目录结构

```
main.py                 入口（--new/--load/--genre/--hint/--mock/--script）
configs/default.json    配置（模型、LOD 尺寸、演化周期、上下文预算）
src/pcg/
  config.py             配置合并与点号取值
  tokens.py             免依赖 token 估算与截断
  rng.py                确定性哈希与值噪声
  terrain.py            地形词表（单字符代码）
  prompts.py            提示词模板（稳定前缀、机器可读 task 标记）
  llm.py                OpenAI 兼容客户端 + 缓存 + JSON 修复 + Mock 后端
  db.py                 SQLite schema 与 DAO
  genres.py             题材预设 / 命名规则 / 世界风格校验与收敛
  world.py              LOD 树生成与落库
  evolution.py          多 LOD 演化引擎
  entities.py           玩家 / 移动 / 战斗（纯 Python）
  narrative.py          故事线导演 + NPC 对话
  render.py             16x16 文本渲染与格子说明
  game.py               编排与 REPL
scripts/                check_llm.py / smoke_test.py / world_diversity.py / demo*.txt
tests/                  unittest（python3 -m unittest discover -s tests）
docs/DESIGN.md          架构与上下文预算策略
```

## 测试

```bash
python3 -m unittest discover -s tests -v   # 全部走 Mock，零网络（当前 214 个用例）
python3 scripts/smoke_test.py              # 端到端冒烟
python3 scripts/world_diversity.py --mock  # 5 seed × 3 题材的世界风格多样性验收（秒级）

# 长跑一致性 QA：探索 A -> 远行 B -> 时间流逝 -> 返回 A，检查世界是否"活着"且自洽
python3 scripts/qa_consistency.py --mock                       # 秒级，查结构性缺陷
python3 scripts/qa_consistency.py --hours 200 --audit --report outputs/qa.md
python3 scripts/qa_consistency.py --audit-only --db data/qa.db  # 只对已有存档做 LLM 审计
```

QA 会检查：物体身份是否保持、被毁物是否留下残迹、死者是否复活、NPC 是否瞬移、
是否重名、已描述格子是否失忆、各 LOD 节点是否推进、关系边与 NPC 记忆是否存在；
`--audit` 还会让模型通读档案，报告逻辑矛盾 / 失忆 / 与历史冲突（带证据与严重度）。

## 配置要点

`configs/default.json`：

* `llm.context_limit` — 上下文上限（默认 65536，与本地服务 n_ctx 对齐）。
* `world.genre` — 世界题材：`frontier`（默认）/ `folklore` / `age_of_sail` / `industrial` /
  `eastern` / `post_ruin` / `auto`；也可用命令行 `--genre` 临时覆盖。
* `world.region_size / zone_size / chunk_size / view_size` — LOD 尺寸。
* `evolution.schedule` — 各 LOD 的演化周期（游戏小时）。
* `evolution.max_llm_calls_per_wait` — 单次等待的 LLM 调用上限（控制成本）。
* `context.max_prompt_tokens` — 单次提示词的软上限。

## 已知限制

* 本地模型（实测 9931 上 ~45 tok/s）每步生成约 10–25 秒，一次完整"新世界"约 75 秒。
* 世界规模受上下文约束刻意受限：国家 3–5 个，NPC 上限 200，事件表自动裁剪。
* 模型可以改游戏行为，但只能通过**白名单效果** + **AST 校验过的沙箱**：
  禁止 `import`/`while`/`with`/`class`/dunder 访问，整数常量有上限；
  坏补丁会被拒绝并在测存档时自动停用，不会把存档弄坏。
* 地块布局由模型给出**地形矩形**（而非 256 字符矩阵，后者对小模型太难），
  未被覆盖处按父级 LLM 决定的 `biome_mix` 用确定性噪声补全。
* 地形矩阵由模型给出，若质量太差会自动回退为程序化生成（见 `docs/DESIGN.md` 第 7 节）。
