# 癌症康复日程

这是面向成人癌症康复期的本地研究原型。它把已确定的餐食限制、获准活动和复诊时间整理成一日计划。临床使用前需要肿瘤康复团队审查和有代表性的患者场景验证。

![假想案例在本地桌面应用中的实际结果](recovery-window.png)

## 运行

```bash
python -m pip install -r requirements.txt
python -m recovery.app
```

桌面界面使用 Python 的 Tkinter。也可以直接运行命令行，或使用 [Codex 技能](../skills/cancer-recovery-planner/SKILL.md)。

```bash
python -X utf8 -m recovery.app --example
python -X utf8 -m recovery.app --cli --prompt "我想了解吃饭和营养"
python -X utf8 -m recovery.app --cli --topic nutrition --health stable --prompt "我想了解吃饭和营养"
```

第二条命令只给出建议主题。确认主题后，第三条命令输出规划。只有在本人确认目前无新发或加重症状时使用 `--health stable`。有食物质地、饮食或饮水限制时添加 `--diet-limits`。活动类型和时长上限由治疗团队给出，复诊时间以预约单为准。使用 `--event "10:15=通话"` 可以添加一项已确定的日常事项，与复诊按时间排序。

桌面应用在内存中处理输入，无需账户或网络服务。打开来源链接是主动操作。请用虚构输入演示，使用命令行时也可只传入整理计划所需的字段。更多来自实际运行的示例见 [技能效果](skill-demos.md)。

## 规划与转介

自由输入先经过症状和个体化医疗问题的提示规则。常见的紧急描述进入求助提示，发热和明显进食困难等描述进入联系治疗团队的流程。覆盖范围由少量规则决定，关键词检测会漏判，也可能把历史或否定描述识别为当前症状提示。输入框旁有当前状况选项，供使用者主动标记。

在日常规划路径中，模型与唯一的主题线索一致时才提出建议，用户确认后查看计划。饮食模块按医嘱和耐受提供一般餐食搭配。活动模块使用已获准的活动和时长上限。日程模块保留真实预约时间，并整理休息、交通和复诊准备。用药、补充剂、个体化营养目标、检查解读和症状评估交由治疗团队。

- 成人幸存者的饮食与运动建议，以及活动安排需要结合治疗情况和医嘱。 [ACS 指南](https://acsjournals.onlinelibrary.wiley.com/doi/10.3322/caac.21719) · [ACS 活动说明](https://www.cancer.org/cancer/supportive-care/nutrition-activity-with-cancer/physical-activity-when-you-have-cancer.html)
- 临床营养问题由治疗团队与营养师按摄入困难和治疗情况评估。 [NCI 癌症营养](https://www.cancer.gov/about-cancer/treatment/side-effects/nutrition)
- 复诊整理围绕现有随访安排和带给治疗团队的问题。 [NCI 随访照护](https://www.cancer.gov/about-cancer/coping/survivorship/follow-up-care)
- 化疗期间发热及常见紧急表现的求助提示。 [CDC 化疗期间发热](https://www.cdc.gov/cancer-preventing-infections/patients/fever.html) · [MedlinePlus 紧急表现](https://medlineplus.gov/ency/article/001927.htm)

## 训练与评估

将原 Tiny GPT 的三层 Transformer、位置嵌入和共用字符的嵌入用于初始化。任务添加四类分类头，合并末位置与字符平均表示，继续用原项目的 NumPy 反向传播和 Adam 更新参数。训练和开发语料均为中英文合成请求，只有需求标签。240 条训练样本经与主题无关的前缀扩增为 960 条。每组训练 600 步，通过 32 条验证样本选择模型，按验证集确定 0.65 的建议分数门槛，并要求主题线索一致。

![三组训练试验的训练和验证损失](training/recovery-loss.png)

| 试验 | 峰值学习率 | 选中步数 | 最低验证 NLL |
| --- | ---: | ---: | ---: |
| 随机初始化 | 0.002 | 400 | 0.5414 |
| Shakespeare 权重迁移 | 0.0005 | 375 | 0.4521 |
| Shakespeare 权重迁移 | 0.0015 | 125 | 0.5333 |

| 数据集 | 四分类准确率 | 提出主题建议 | 建议正确 |
| --- | ---: | ---: | ---: |
| 开发评估集 | 80.0%（32/40） | 25/40 | 25/25 |
| 独立编写的挑战集 | 51.6%（33/64） | 21/64 | 17/21 |

挑战集包括 16 条范围外请求，其中 4 条收到错误的主题建议。最终应用要求用户确认建议，手动选择始终可用。以上指标仅衡量合成请求的主题识别。已经对急症、发热、用药、饮食限制、时长及预约校验做了功能回归检查。模型生成临床判断的能力和患者结局均未进行临床验证。

```bash
python -m recovery.train_router
python -m recovery.train_router --checkpoint recovery/intent-router.npz --evaluate-challenge recovery/data/challenge.txt
python -m unittest -v
```

[训练曲线原始值](training/recovery-history.csv) · [验证和开发指标](training/recovery-history.json) · [独立挑战记录](training/recovery-challenge.json) · [独立题集](../recovery/data/challenge.txt)
