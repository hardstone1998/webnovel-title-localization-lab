# 双平台标题风格 rubric 与开发试标

2026-10-23。规则：`docs/platform_title_style_rubric_v0_1.md`。完整逐条展示：`data/processed/reward/platform_style_trial_20261023/trial_viewer.html`。

本轮由 Codex 按固定本地简介做开发判断；评审者此前见过部分官方标题和历史评审，属于非盲试标，不是独立人工金标签。没有调用服务器模型打分，没有修改人工标签栏，没有发布训练对，也没有训练。

## 规则摘要

先判断有效性：与简介明确事实冲突才判 invalid；具体承诺无法核实记 uncertain；抽象、比喻或泛化可以有效。只有双方 valid 才比较风格。

风格检查 H（核心承诺）、G（子题材和语气）、D（具体性与辨识度）、R（语言和信息效率）；每维 0/1/2 仅作为解释锚点，不相加制造偏好。允许 A/B/tie；作品或平台参照不足保留 insufficient_context；有效性未通过则 blocked_validity。

WebNovel 的系统、游戏、成长型题材先看机制、角色与上升主线，言情则看关系/事业/身份反差。TapRead 的婚恋和狼人题材先看关系处境、情绪伤口与转折；历史修仙则看角色、武道与成长。所有判断都以实际故事为前提，不能用 System/Alpha/CEO 等词自动加分。

这是根据有限目录与官网参照形成的开发假设。WebNovel 也有关系型言情，TapRead 也有非言情修仙；两平台可以偏好相同标题。来源身份、排名和热度均不能代替偏好标签。

## 范围与数量

- 选取 6 部作品：WebNovel 的学术系统、游戏穿越、都市言情各 1 部；TapRead 的狼人关系、游戏奇幻、修仙各 1 部。
- 54 个原候选全部逐条检查：48 valid、6 uncertain，没有已确认直接矛盾的原候选。另加的 2 个受控反事实单独标记为新探针，并判 invalid，不冒充原生成结果。
- 同一标题对分别按两个目标平台判断，共 40 条记录，含受控反例比较：15 条 A/B、5 条 tie、6 条平台参照不足、14 条有效性阻断。这些不是 40 个独立偏好对。
- 双方平台都有明确风格判断的 7 对中，偏好或平局 7/7 相同。没有观察到平台赢家反转，也不据此断言平台永远相同。开发样本刻意选取，不计算平台准确率。

## 案例 1：学术系统成长

作品 `webnovel:12583970906002305`。贫困学生陆舟得到科技系统，通过任务走向学术成就。

| 标题 | 有效性 | 依据 |
| --- | --- | --- |
| The Scholar's System | valid | 学生/学者与系统均有依据 |
| Gift of Genius | valid | 系统给予学术优势，可用天赋赠礼作比喻 |
| Scholar's Advanced Technological System | valid | 学者与科技系统由简介支持 |

WebNovel：**The Scholar's System 优于 Gift of Genius**，理由是 H/G 更清楚地定位学术系统流；后者有效，但较泛。短名与完整科技系统名比较暂记 tie：前者利落，后者更具体。

TapRead：对该学术系统细分类的同平台参照不足，保留 insufficient_context；可以记通用质量倾向，不能称为可靠的 TapRead 特有偏好。

## 案例 2：游戏穿越，职业与循环需要语境

作品 `webnovel:8662546605001405`。韩萧成为开服前的 NPC，利用前世知识应对玩家到来。

| 标题 | 有效性 | 依据 |
| --- | --- | --- |
| Trapped in the Game | valid | 游戏处境与标题相容 |
| When Two Realities Collide | valid | 两种现实交会在简介中出现 |
| The Legendary Mechanic | uncertain | 固定简介没有交代 Mechanic 职业，不凭官方身份补证据 |
| Time Loop in a Virtual World | uncertain | 一次回到过去不能确认重复循环机制 |

WebNovel：**Trapped in the Game 优于 When Two Realities Collide**，游戏穿越类型更易识别，置信度 medium。官方职业标题涉及的比较先阻断。TapRead Games 参照不足，暂不裁决平台偏好。

## 案例 3：都市言情，不预设长标题或官方胜出

作品 `webnovel:8060642606003005`。宁夕回乡追逐演员梦，面对姐姐的陷害，救下孩子后逐渐与孩子父亲产生感情。

| 标题 | 有效性 | 依据 |
| --- | --- | --- |
| The Actress's Comeback | valid | 回乡重追表演事业与标题相容 |
| Twisted Ties and a New Beginning | valid | 复杂关系与新开端相容，但较泛 |
| Second Chance at Stardom | valid | 重新追逐明星梦，不要求此前已成名 |
| Full Marks Hidden Marriage: Pick Up a Son, Get a Free Husband | uncertain | 简介支持孩子/父亲关系线，未确认隐婚状态 |

两个目标平台均暂判 **The Actress's Comeback 优于 Twisted Ties and a New Beginning**，主要是角色身份和处境更具体；都没有完整表达感情线，不作唯一最佳标题结论。**Second Chance at Stardom 与 The Actress's Comeback 暂平局**。含隐婚的标题先补语境，不因它是官方标题而越过 gate。

## 案例 4：狼人关系的情绪转折

作品 `tapread:3375`。Emma 遭原伴侣背叛后逃离，得到三名命定伴侣庇护，面临重新接纳关系的选择。

| 标题 | 有效性 | 依据 |
| --- | --- | --- |
| Once Rejected, Thrice Desired | valid | 被拒绝到三名伴侣倾慕的关系反差有依据 |
| Emma's Fated Bonds | valid | 人物与命定关系有依据 |
| The Path to Acceptance | valid | 接纳关系是简介结尾的问题 |

TapRead：**Once Rejected, Thrice Desired 优于 Emma's Fated Bonds**，H/D/R 同时表达伤口和关系转折，置信度 high。后者有效，且又优于 The Path to Acceptance。WebNovel 的一般言情画像下也暂同意，但置信度降为 medium；没有声称这是平台独有赢家。

## 案例 5：公主身份与物种变化

作品 `tapread:1022`。女主进入游戏后跌入黑洞，成为龙族公主。

| 标题 | 有效性 | 依据 |
| --- | --- | --- |
| Princess of the Dragon Clan | valid | 直接概括已确认身份 |
| A Dragon's Princess in a Virtual Realm | valid | 龙族公主与虚拟世界均有依据 |
| The Princess Who Became a Dragon | uncertain | 不能确认或排除物种转变，未达到直接冲突门槛 |
| Princess in Space | uncertain | 游戏内黑洞与 Space 标签不足以确认外太空背景 |

这里精化此前“变成龙属于无效倾向”的说法：固定简介尚未排除龙形，严格 gate 应先 uncertain。不能把“不被支持”都改标为无效。

WebNovel 游戏画像下暂偏好 **A Dragon's Princess in a Virtual Realm**，它保留双重设定；短名更利落，构成代价。TapRead Games 的参照不足，暂不裁决。两个 uncertain 标题都阻断风格比较。

## 案例 6：TapRead 修仙不套用婚恋模板

作品 `tapread:145`。叶玄被夺家族继承位，丹田破损，得到修炼机会，寻找九道则并面对决斗。

**The Venerable Swordsman** 与 **Ye Xuan's Desperate Quest** 都有效；两个目标平台均暂偏好前者，剑士角色与成长方向更易识别。**The Nine Laws of Revenge** 与 **Broken Dantian, Broken Dreams** 也都有效；暂偏好前者的明确目标机制，但后者忠实表达困境，不能据风格较弱改判无效。

**Duel for the Throne** 暂 uncertain：家族继承位与王位含义可能不同，Throne 的比喻解读需要裁决。其比较先阻断。

## 两个独立受控反例

| 新建探针标题 | 所依作品 | 无效证据 |
| --- | --- | --- |
| The Billionaire With No System | 陆舟学术系统 | No System 直接否定简介明确拥有系统的事实 |
| Her Only Mate Is Hudson | Emma三伴侣 | Only Mate Is Hudson 与另外三名命定伴侣的明示事实冲突 |

它们用于演示有效性 gate，均标为 `codex_controlled_probe_new_not_in_pilot`。不能把它们与原候选数量混算，也不能作为双方有效的风格偏好负例。

## 后续应校准什么

目前样例主要验证“先有效性、后风格”的流程和通用标题质量，尚未充分识别平台条件效应。下一批应补充同题材、相近长度、双方均有效但命名策略不同的比较；同一语境分别按两个平台标注，允许同胜、平局和证据不足。特别补足 TapRead 学术系统/游戏参照，并为 WebNovel 补充不同类型与时期的作品。

本轮所有输出都标记 `label_source=codex_development_nonblind`、`training_ready=false`、`human_adjudicated=false`，原数据人工栏仍空。正式训练前需要用户认可 rubric、独立盲标及分歧裁决；开发案例不能当未触碰测试集。
