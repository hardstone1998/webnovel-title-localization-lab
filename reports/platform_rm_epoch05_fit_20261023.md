# 第五轮 RM 拟合数据检查

本报告只分析已保存的数据，没有重新训练或重新评分。第五轮结束于第 110 次优化器更新。

## 指标

| 指标 | 第五轮 |
| --- | ---: |
| 在线训练 BT 均值 | 0.187618 |
| 轮末开发 BT 均值 | 0.435436 |
| 开发弱标签一致率 | 36/43，83.72% |
| WebNovel | 19/20，95.00% |
| TapRead | 17/23，73.91% |
| 对 Qwen 候选 | 18/21，85.71% |
| 对 Llama 候选 | 18/22，81.82% |

在线训练 BT 是更新过程中计算的逐对损失均值，未包含居中项及平台/作品权重。未保存第五轮固定模型对整个训练集的轮末评分，因此不能把它称为轮末训练集 loss，也不能报告训练集准确率。

## 逐作品开发表现

| 平台 | 官方标题 | 与弱标签一致 / 对数 | BT 均值 |
| --- | --- | ---: | ---: |
| tapread | The Divine Martial Stars | 5/5 | 0.1001 |
| tapread | Twisting Destiny | 5/7 | 0.7931 |
| tapread | Once Rejected, Thrice Desired | 5/5 | 0.0178 |
| tapread | The Lycan's Rejected Mate | 2/6 | 1.1687 |
| webnovel | I Am Really Not The Son of Providence | 5/5 | 0.2614 |
| webnovel | God Rank Upgrade System | 5/5 | 0.2102 |
| webnovel | My Genes Can Evolve Limitlessly | 4/5 | 0.5910 |
| webnovel | My Loyal Husband After Our Divorce | 5/5 | 0.0514 |

## 全部 43 对开发评分

差值 = 官方奖励 − 生成奖励。正值表示官方标题得分更高，负值表示模型更偏好生成标题。奖励是模型原始分数，不是概率，也不宜跨作品直接比较。以下仅是对弱标签规则的一致性分析，不是人工判定的风格正误。

| 平台 | 官方标题 | 生成标题 | 来源 | 官方分数 | 生成分数 | 差值 | 与弱标签一致 |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| tapread | The Divine Martial Stars | The Young Magistrate's Destiny | Qwen | 1.094 | -0.263 | +1.357 | 是 |
| tapread | The Divine Martial Stars | Li Mu: The Guardian of Earth | Qwen | 1.094 | -0.952 | +2.046 | 是 |
| tapread | The Divine Martial Stars | A Boy Against the Stars | Qwen | 1.094 | -1.279 | +2.373 | 是 |
| tapread | The Divine Martial Stars | Martial Arts Beyond the Stars | Llama | 1.094 | -2.064 | +3.158 | 是 |
| tapread | The Divine Martial Stars | Earth's Last Stand | Llama | 1.094 | -2.844 | +3.938 | 是 |
| tapread | Twisting Destiny | Reincarnated in a Tragic Fate | Qwen | -2.273 | -2.807 | +0.534 | 是 |
| tapread | Twisting Destiny | A Second Chance at a Tragic Destiny | Qwen | -2.273 | -3.883 | +1.610 | 是 |
| tapread | Twisting Destiny | The Unavoidable Tragedy of Love | Qwen | -2.273 | -3.162 | +0.889 | 是 |
| tapread | Twisting Destiny | Transmigrating into Tragedy | Llama | -2.273 | -0.216 | -2.058 | 否 |
| tapread | Twisting Destiny | A Life Unbound by Fate | Llama | -2.273 | -2.652 | +0.379 | 是 |
| tapread | Twisting Destiny | Love That Destroys | Llama | -2.273 | -0.726 | -1.547 | 否 |
| tapread | Twisting Destiny | The Weight of a Tragic Past | Llama | -2.273 | -4.303 | +2.030 | 是 |
| tapread | Once Rejected, Thrice Desired | The Mate's True Purpose | Qwen | 2.950 | -1.356 | +4.306 | 是 |
| tapread | Once Rejected, Thrice Desired | Betrayal and the Bonds of Fate | Qwen | 2.950 | -0.902 | +3.853 | 是 |
| tapread | Once Rejected, Thrice Desired | Shattered Trust, Rekindled Hope | Qwen | 2.950 | -1.108 | +4.058 | 是 |
| tapread | Once Rejected, Thrice Desired | A Brighter Future Shattered | Llama | 2.950 | -1.795 | +4.746 | 是 |
| tapread | Once Rejected, Thrice Desired | Deception in the Pack | Llama | 2.950 | -0.578 | +3.528 | 是 |
| tapread | The Lycan's Rejected Mate | Second Chance and the Wolf's Heart | Qwen | -1.424 | -0.956 | -0.468 | 否 |
| tapread | The Lycan's Rejected Mate | A Second Chance with a Lycan King | Qwen | -1.424 | -1.955 | +0.531 | 是 |
| tapread | The Lycan's Rejected Mate | Between Two Wolves: Love and Betrayal | Qwen | -1.424 | 0.203 | -1.628 | 否 |
| tapread | The Lycan's Rejected Mate | The Battle for Anaiah's Heart | Qwen | -1.424 | -1.879 | +0.455 | 是 |
| tapread | The Lycan's Rejected Mate | Bitten by Fate | Llama | -1.424 | -0.748 | -0.676 | 否 |
| tapread | The Lycan's Rejected Mate | The Alpha's Reckoning | Llama | -1.424 | 0.669 | -2.094 | 否 |
| webnovel | I Am Really Not The Son of Providence | The Luck Conundrum | Qwen | 0.818 | -2.787 | +3.604 | 是 |
| webnovel | I Am Really Not The Son of Providence | The Lucky Magnet | Llama | 0.818 | 0.454 | +0.364 | 是 |
| webnovel | I Am Really Not The Son of Providence | Opportunity at His Fingertips | Llama | 0.818 | -1.165 | +1.983 | 是 |
| webnovel | I Am Really Not The Son of Providence | The Cultivation World's Luck Paradox | Llama | 0.818 | -0.528 | +1.346 | 是 |
| webnovel | I Am Really Not The Son of Providence | A Fortune Tainted by Association | Llama | 0.818 | 0.085 | +0.733 | 是 |
| webnovel | God Rank Upgrade System | The Gene Lock Revelation | Qwen | 0.952 | -1.703 | +2.655 | 是 |
| webnovel | God Rank Upgrade System | Level Up to Devour the Heavens | Qwen | 0.974 | 0.685 | +0.290 | 是 |
| webnovel | God Rank Upgrade System | Transmigration and the Upgrade System | Qwen | 1.004 | -2.384 | +3.387 | 是 |
| webnovel | God Rank Upgrade System | Transcending Trash | Llama | 0.952 | -2.060 | +3.011 | 是 |
| webnovel | God Rank Upgrade System | Gene Lock Awaits | Llama | 1.004 | 0.110 | +0.893 | 是 |
| webnovel | My Genes Can Evolve Limitlessly | The Gene Warrior's Genesis | Qwen | -0.837 | -1.693 | +0.856 | 是 |
| webnovel | My Genes Can Evolve Limitlessly | Lu Yuan's Unbound Evolution | Qwen | -0.837 | 1.206 | -2.043 | 否 |
| webnovel | My Genes Can Evolve Limitlessly | Gene Warrior Awakening | Llama | -0.837 | -2.194 | +1.357 | 是 |
| webnovel | My Genes Can Evolve Limitlessly | Demonic Beasts vs Gene Warriors | Llama | -0.837 | -2.413 | +1.575 | 是 |
| webnovel | My Genes Can Evolve Limitlessly | Evolution of Power and Danger | Llama | -0.837 | -4.839 | +4.002 | 是 |
| webnovel | My Loyal Husband After Our Divorce | Face-Slapping Justice | Qwen | 1.256 | -0.805 | +2.061 | 是 |
| webnovel | My Loyal Husband After Our Divorce | Conspiracy of Origins | Qwen | 1.256 | -1.681 | +2.937 | 是 |
| webnovel | My Loyal Husband After Our Divorce | Face-Slapping Frenzy | Llama | 1.256 | -2.205 | +3.461 | 是 |
| webnovel | My Loyal Husband After Our Divorce | Girl Power Unleashed | Llama | 1.256 | -2.578 | +3.834 | 是 |
| webnovel | My Loyal Husband After Our Divorce | Conspiracy Across Dimensions | Llama | 1.256 | -2.134 | +3.390 | 是 |

## 第五轮与第十轮的差异

第十轮开发一致率降至 35/43；第 5 到第 10 轮只有一对的胜负发生变化：The Lycan's Rejected Mate 对 A Second Chance with a Lycan King，差值从 +0.531 变成 −0.282。原本与弱标签不一致的 7 对仍不一致，其中 6 对的负差值绝对值增大。第 10 轮更确信部分与弱标签相反的排序，推高了开发损失。

第五轮是本次观测到开发损失最低的轮次，但开发集仅 8 部作品且没有人工风格真值，不能据此证明已学到正确平台偏好。
