# 修复与演进计划表（2026-12-31）

依据：本地 9931 `qwen4-35b-a3b` 实机评测（`logs/eval9931.log`、`logs/eval9931_llm.jsonl`、`outputs/eval9931_qa.md`）、Mock 隔离复现（`outputs/bug_probe.json`）与工具调用探针（`outputs/tool_probe_9931.json`）。

原则：**先止血（必现穿帮）→ 再补可测试接口 → 再迁原生工具调用 → 最后重塑世界生成风格**。每项以“带验证”为完成标准（新增单测 / 脚本断言 / 真实模型复跑），不靠肉眼。

## 阶段总览

| 阶段 | 目标 | 退出标准 |
| --- | --- | --- |
| P0 | 数据、模拟、沙箱、渲染的必现硬伤 | 单测 + `tmp/bug_probe.py` 全绿；复跑 `eval9931` 时“A 类”现象不再出现 |
| P1 | 叙事 / 交互一致性（故事、已学动作、演化基线、关系记忆） | 真实模型 `qa_consistency --audit` 无 medium/high 矛盾；故事引用的实体全部可查 |
| P2 | 可测试 / 可游玩接口（harness） | 只凭 JSONL 就能驱动完整会话并拿到结构化观测；mock 与真实模型共用 |
| P3 | 原生工具调用迁移 | `action`/`evolve`/`dialogue`/`narrate` 走 `tools`，保留 JSON fallback，回归不降质 |
| P4 | 世界生成：熟悉感、戏剧性、多样性 | 多 seed × 多题材抽检：术语 ≤5、风格分明、普通玩家读得懂 |

---

## P0 — 必现硬伤（数据 / 模拟 / 沙箱 / 渲染）

| ID | 问题（根因） | 修复方案 | 验证 |
| --- | --- | --- | --- |
| F-01 | 世界圣经 `魔法体系：` / `科技基线：` 恒为空（`prompts.py:42-43` 读顶层，`get_world()` 只放在 `data` 里） | 统一取字段的 helper（`world['data']` 优先、顶层兼容），所有提示词共用；`world` 命令与提示词同源 | 单测：bible 含非空 magic/tech；真实模型 jsonl 首条 prompt 不再为空 |
| F-02 | 模拟永不恢复：`fatigue` 只增、`morale` 只减（`sim.py:129-132`），240h 后全员崩溃 | 新增 `sleep_recovery_rate` / `morale_recover_rate` 规则；`sleeping` 时疲劳按睡眠速率下降，低于 wake 阈值醒来；吃饱睡足时士气缓慢回升；只有饥饿/疲惫时才下降 | 单测：模拟 240h 后 NPC 有醒有睡、不出现全员 fatigue=100 |
| F-03 | 已睡着者每个时间步重复发 `collapsed`（守卫写 `!= "昏睡"` 却赋 `"sleeping"`）；`demoralized` 的 `warned` 不重置 | 统一 condition 常量（`sim.COND_SLEEPING` 等）；同一次崩溃只发一条 `collapsed`，醒来发 `recovered`；恢复后重置 demoralized 标记 | 单测 + DB 审计：同 actor 同 action 不跨 tick 重复 |
| F-04 | 昏睡者仍可交谈（`entities.py:174` 中文集合 vs `sleeping`） | 阻断集合加入 canonical 英文 condition，保留中文兼容；补 `can_talk` 单测 | 单测 + 真实游玩 `talk` 被拒 |
| F-05 | 所有 `plant` 72h 后变 `rot`、图例出现 `o=rot`；4 个地块 0 个食物、NPC 只能饿死 | 拆分 `SPOIL_KINDS`（只腐坏真食物）；`OBJ_LABEL` 补 `rot` 等缺失 kind；加确定性“采集”兜底（`forage_rate` / `forage_radius` 规则：饥饿时从 plant/crop 获得少量饱食并写 fact），或保证地块生成含食物对象 | 单测：240h 无食物对象不再全员饿死；`plant` 不变 `rot`；图例全中文 |
| F-06 | `此处发生过：；`（`render.py:201` 拼接空 summary） | 过滤空串；无有效事件不显示该行 | 单测 |
| F-07 | `set_tile` 后 `detail` 仍是旧草丛文字（`effects.py:86-95` 不清 `detail`） | 更新 `desc` 时同步清空/覆盖 `detail`（工具化后 schema 直接提供 `detail`） | probe + 单测：inspect 不再出现旧细节 |
| F-08 | `journal` 按 event id 逆序而非 tick（`game.py:674-681`） | 改为按 `(tick, id)` 排序；`recent_events` 提供按 tick 版本 | 单测：乱序 tick 输入输出有序 |
| F-09 | 全服只有一个 code patch 槽，第二个静默覆盖第一个（`rules.py:261` target 恒为 `code`） | target 用稳定 id/名字（`code:<name|hash>`），加载时按序重放全部 enabled，旧 `code` 键兼容 | probe：两条 code patch 共存且都生效 |
| F-10 | `destroy_object` 无距离、无 world 校验（`effects.py:113-124`） | 校验 `obj.world_id == wid` 且 Chebyshev ≤ `MAX_REACH`（系统内部动作除外），拒绝时写明原因 | probe：60 格外销毁被拒 |
| F-11 | 演化新物体 `solid` 恒 0（`evolution.py:399`）；高 LOD 演化在未生成的虚空造 NPC/物体 | `new_object` 用 kind 推导 `solid`；LOD<3 的 `new_object`/`new_npc` 仅接受落在**已物化 LOD3 地块**内的坐标，否则拒绝并记入 evolve failures（`rules`/日志可见）；提示词给出已生成地块的合法 bbox | probe：演化物体 solid 与地块特征一致；越界落点被拒且可审计 |
| F-12 | 表达式沙箱放行 `**`（probe：`2 ** 1000000` 通过） | 表达式层同禁 `ast.Pow` / `ast.LShift` 与大整数字面量；补拒绝用例 | probe + 单测 |
| F-13 | NPC 找食物穿墙、站到食物格上吃、fact 坐标是移动前的（`sim.py::_try_eat`） | 走一步前校验 `can_enter`/solid；到相邻格停下进食，不站食物格；fact 用移动后坐标 | probe：不踏入 solid，仍能吃到 |
| F-14 | 未叙述的 engine 事件对记忆/对话检索不可见（`events_mentioning` 只查 `summary`） | 改为 `summary LIKE ? OR data_json LIKE ?` | probe：叙述前后命中一致 |
| F-15 | mood/语言混杂：sim 出英文枚举、evolve 接受任意 mood（`wary_exhausted` 等）、旁白夹英文（`collapse/fatigue/nearby`） | 统一 mood 枚举（存储只存枚举，渲染层中文映射）；evolve 的 mood 走别名白名单，否则拒绝并记录；narrator 入参改中文事实串，响应检查连续英文单词并重试 1 次；图例补全所有 kind | 单测 + 真实复跑：无英文 mood、无英文散词 |
| F-16 | 地块名硬编码 `地块 64,64`（`world.py`） | chunk 生成返回 `name`（2-6 字地名）写入节点 `name`，缺省才回退；tile/日志/任务都用地名 | 新世界 4 个地块都有模型地名 |
| F-17 | 缓存键漏 `json_mode`；`schedule` 在 DESIGN 与默认配置不一致；`main.py` 硬编码 8080；README 数字过期 | 缓存键加 `json_mode`（后续再加 tools 哈希）；统一 schedule 并改齐 DESIGN / 配置；`main.py` 显示配置地址；更新 README | 单测 + grep 校验 |

---

## P1 — 叙事与交互一致性

| ID | 问题（根因） | 修复方案 | 验证 |
| --- | --- | --- | --- |
| F-20 | 故事线脱离地理且虚构不落地（`narrative.py:77-80` 不传 region/zone/chunk 摘要；故事写“东部边陲”但区域是“西疆”，虚构“老传令兵/传令铜牌/赵沉壶”） | story 提示词注入当前 region/zone/chunk 的 name+summary 与本地 NPC/物体名录；要求输出 `refs`；引擎校验 refs，未命中则带未知名单重试 1 次，仍失败则不落地新名字；必须出现的新人物只能通过 `ensure_entity` 在玩家附近物化 | 真实模型 QA：故事与 region 摘要无方位矛盾；引用实体全部可查 |
| F-21 | 已学动作回放不中（整句子串匹配）、存绝对坐标、重复动作叠物体、`cost_hours` 由模型乱报 | 仅当 `do <name|title>`（可带空白/标点）才回放；学习时把 effects 归一化为相对玩家坐标；回放按当前位置解析并做 reach/碰撞校验；`uses` 递增；`create_object` 同格同名活物体拒绝或复用；`do` 耗时由代码按 op 表 × 规则计算（模型值只可向下夹紧） | probe + 真实复跑：`do 向下挖…` 首次学习、第二次 0 次 LLM 回放、不再叠竖井口 |
| F-22 | 演化改写缺旧基线（“水面较此前降低”，此前根本没提过水面） | 演化提示/工具必带旧 `desc` / `status` 基线；禁止引用【本层近期历史】之外不存在的“此前/又/再次”；审计增加该检查 | QA 审计不再出现基线矛盾 |
| F-23 | 关系/记忆指向幽灵实体（历史报告出现“断指凯尔/灰雾”） | `set_relation` / `memory` 两端必须存在于 npcs/nations，否则拒绝并记 failure；story/quest 引用同 F-20 | 单测：幽灵关系被拒 |
| F-24 | 时间口径漂移（柯什“辗转四十日抵达”但事件在第 6 天） | leap 文案统一为“已过去 X 天（Y 小时），从第 A 天到第 B 天”；evolve 的事件时间戳给 day 边界；narrator 事实带 day/hour | 真实模型 QA 不再出现时间跨度矛盾 |
| F-25 | 审计靠人工看日志 | `harness.py audit`（或 `qa_consistency --audit --json`）输出结构化矛盾列表与计数，纳入固定回归 | 可重复执行、退出码可判定 |

---

## P2 — 可测试 / 可游玩接口（harness）

| ID | 内容 | 说明 |
| --- | --- | --- |
| F-30 | `scripts/harness.py` | `new --seed --hint [--genre] --config [--mock]` 建世界；`repl --db ...` 逐行读游戏指令（`look` / `do …` / `wait 24` / `inspect x y`），逐行输出 JSON：`{ok, out, llm_calls, llm_ms, tick, player, errors}`；`observe --db ...` 输出结构化快照（玩家、任务、附近 NPC 含 sim 字段、附近物体、最近事件、规则差异、补丁）；`script file.txt` 批处理；`audit --db ...` 一致性审计 |
| F-31 | `docs/HARNESS.md` | 写清用法与示例（给未来的会话/agent 看）；不改 `AGENTS.md` |
| F-32 | 回归脚本 | 把 `eval9931` 场景固化为 `scripts/regress_eval.py`：mock 版毫秒级、`--real` 版走 9931，覆盖开局→查看→对话→攻击→自由动作→等待→重载→审计 |

验收：外部进程只凭 `harness.py` 就能在真实模型下完成一次可断言的全流程游玩，不必再写一次性 `tmp/eval9931.py`。

---

## P3 — 原生工具调用（可拓展性评估与迁移）

**结论：值得做**，主要收益不是省 token，而是契约化与可拓展：

1. schema 从权威表生成（`TERRAIN` / `normalize_kind` / `effects.OPS` / `rules.DEFAULTS` / hook 点），新增 effect、规则、hook 自动出现在模型可用工具里，不再出现“提示词写了但引擎没实现 / 引擎支持但提示词没教”的漂移（本次 `evolve_task` 里 11 条手写“★”约束就是代价，且仍挡不住虚空坐标、错 kind、坏规则名）。
2. 枚举与类型由 schema + llama.cpp grammar 兜底，可退役 `_field` 别名、`normalize_kind`、`resolve_rule_key` 模糊匹配、宽松 JSON 修复与截断重试。
3. 一次响应可并行多个 tool_call（9931 实测 4 个，参数全部命中 enum，8.17s），叙事放 `content`；被拒时用 `role:"tool"` 回传错误让模型自纠一次，而不是静默丢弃。
4. 工具调用可记录、可回放、可 mock 单测；换后端只换传输层。提示词大幅变薄。
5. 代价：工具数要控制（每任务 ≤8-10 个、描述短）；schema 固定顺序放在 system 后保 KV 前缀缓存；保留 JSON fallback（后端不支持 tools 或连续失败时）。

| ID | 内容 | 说明 |
| --- | --- | --- |
| F-40 | `llm.py` 传输层 | `_HTTPBackend.chat` 支持 `tools` / `tool_choice`，解析 `message.tool_calls` + `content`；`LLMClient.chat_tools()`；Mock 后端同样接口；缓存键加入 tools schema 哈希 + `json_mode` |
| F-41 | `src/pcg/toolbox.py` | schema 注册表 + dispatcher；handler 复用 `effects.apply_program`、`EvolutionEngine._apply_change`、`Rules.add_*`，一份校验两套入口；每次调用（成功/拒绝原因）落审计 |
| F-42 | 迁移顺序 | ① `action`（content=叙事 + 并行 `set_tile`/`create_object`/`apply_rule`/`register_action`）→ ② `evolve`（`report_evolution` + `apply_changes` 判别联合）→ ③ `dialogue`（content=台词 + `remember`/`update_relation`/`update_quest`）→ ④ `narrate`（`narrate_fact` 校验 fact_id 集合）→ ⑤ `story`（`propose_quest` + refs 校验）。world/region/zone/chunk 单发 JSON 可最后迁 |
| F-43 | 提示词瘦身 | 删除各任务手写 JSON 协议与 ★ 清单，改由 schema 自动说明；旧 JSON 解析保留一个版本周期作 fallback |
| F-44 | 测试 | tool-call 版 MockBackend；9931 真实 smoke；新旧路径输出同构对比 |

---

## P4 — 世界生成：熟悉感、戏剧性、多样性

问题诊断：`world_task` 只说“请从零创造一个原创奇幻世界”，没有题材、没有术语预算、没有基调约束，模型自然滑向自造词根（冰/晶/烬/裂/痕/潮/灰/颅/苍…）；5 国同构（“晶/颅/苍/潮 + 资源 + 衰败”），基调单一（全是末世衰期），玩家熟悉感为零。

| ID | 内容 | 说明 |
| --- | --- | --- |
| F-50 | 题材 / 基调预设 | `config.world.genre`（字符串或 `auto`），预设含“技术/魔法上限 + 熟悉锚点 + 禁用词根 + 叙事基调”：`frontier`（默认：低魔中古边镇/商路/领主/教会/收成）、`folklore`（乡土志怪：村庄/宗族/庙会）、`age_of_sail`（大航海港口与海盗）、`industrial`（煤铁/铁路/工会）、`eastern`（东方江湖低玄）、`post_ruin`（接地气废土，保留但不做默认）。`--genre` 与 `--hint` 进 `world_task`；`worlds.data.genre` 落库并注入后续 LOD 提示词 |
| F-51 | 世界输出结构化扩展 | 新增 `premise`（一句话通俗前提，≤40 字，不许生造词）、`glossary`（≤5 个非日常专名 + ≤12 字解释，第一个必须是最核心超自然概念）、`touchstones`（3 个熟悉文化锚点：秋收/驿道/盐税/商帮…）、`tension`（当前核心矛盾 1 句）、`player_hook`（玩家为何在此）。world_bible 只放精简版并全局共享，约束各层不越界造词 |
| F-52 | 命名与文风规则 | 国名/地名/族名用常见汉字组合；同一字根不得复用在两个以上国名；禁用生造词堆砌；所有生造词必须进 glossary；描述写“玩家能懂的动作/物件/利害”（“北境三郡连年歉收，盐价翻了三倍”优于“裂辉指数式衰减”） |
| F-53 | 代码侧校验 | worldgen 后校验 glossary 数量/长度与禁用词根；违规附原因重试一次；evolve/story 硬带 glossary 并禁止新造未入表术语（工具化后可只允许 `glossary_add` 且每世界 ≤ +1） |
| F-54 | 多样性验收 | 5 个 seed × 3 个 genre 生成世界摘要抽检：无两个世界重复同一“衰败+晶化”母题、术语达标、tone 覆盖多题材；真实模型 `frontier` 世界国名/族名中自造词根 ≤2 |
| F-55 | 文档同步 | 改写 DESIGN §1 与 world prompt 的“原创奇幻=自定义宇宙论优先”隐性导向；README 示例同步 |

---

## 建议执行批次

| 批次 | 内容 | 粗估 |
| --- | --- | --- |
| 1 | P0 F-01 ~ F-17 + 单测（多数为 10-40 行改动） | 1 个长会话 |
| 2 | P2 F-30 ~ F-32 harness（提前到位，后面每批都能自动回归） | 半个会话 |
| 3 | P1 F-20 ~ F-25 | 1 个会话 |
| 4 | P3 F-40 ~ F-44 工具调用 | 1-2 个会话 |
| 5 | P4 F-50 ~ F-55 世界风格 + 真实模型验收 | 1 个会话 |

---

## 完成记录（2026-12-31）

5 个批次均已实现，工作区改动尚未提交 git。

| 验收项 | 结果 | 证据 |
| --- | --- | --- |
| 全量单测 | `Ran 214 tests ... OK (skipped=1)` | `tmp/tests_full_batch5.log` |
| P0 探针 | 8 项探针全部符合预期，exit 0 | `tmp/bug_probe.py`、`outputs/bug_probe.json` |
| 逻辑 QA | 17/17 通过 | `tmp/qa_logic_batch5.log` |
| mock 回归 | PASS（`audit low=1` 为已知非阻塞项） | `scripts/regress_eval.py`、`outputs/regress_eval_mock.json` |
| mock 世界多样性 | exit 0，全部 checks 为 true，15 个世界 | `scripts/world_diversity.py --mock`、`outputs/world_diversity_mock.json` |
| 真实 9931 世界多样性 | `ok: true`，7 项 checks 全 true；3 题材 × 5 seed = 15 世界；`decay_crystal_worlds: []`、`frontier_coined_root_hits: 0`；26 次世界调用（含超限重试）无 hard 违规；glossary 释义超 12 字由重试 + sanitize 截断收敛 | `logs/world_diversity.log`、`outputs/world_diversity.json`（db：`data/world_diversity.db`） |
| 真实 9931 原生工具调用 smoke | exit 0，`ok: true`；action/evolve/dialogue/narrate/story 均走原生 tools，共 8 次 tool_calls，无拒绝记录，evolve summary 实际更新 | `logs/smoke_tools_batch5.log`、`outputs/smoke_tools.json` |
| 文档同步 | DESIGN §1、README、HARNESS 已同步题材/专名表/测试数 214/DESIGN 去“原创奇幻=自定义宇宙论优先”导向；未修改 `AGENTS.md` | `docs/DESIGN.md`、`README.md`、`docs/HARNESS.md` |
