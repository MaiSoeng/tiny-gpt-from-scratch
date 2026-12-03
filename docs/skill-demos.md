# Skills in action

## Tiny GPT Shakespeare

This is actual output from the shipped checkpoint with prompt `ROMEO:`, 140 new characters, seed 42, temperature 0.8, and top-k 20. The generated dialogue shows line and speaker structure, along with the model's limited grammar and vocabulary.

```text
ROMEO:
Lords, I hope him, though I sit is be rest,
That day. The consul, because her so; and not
poor heers, which we do the post and bless.

TYRE
```

Run it with [tiny-gpt-shakespeare](../skills/tiny-gpt-shakespeare/SKILL.md).

## 癌症康复日程

以下为本地原型的实际输出。所有输入均为虚构演示。

### 识别主题

输入 `我想了解吃饭和营养`。

```text
建议主题 · 饮食与营养

确认主题
请确认这个主题，或选择更符合你需要的主题。
```

### 生成一日计划

调用 `python -m recovery.app --example`。示例表单已确认步行获准、团队给出 10 分钟活动上限、预约时间为 14:30。

```text
一日康复计划

饮食与营养
从符合医嘱且平时能耐受的食物里选，给正餐留出蛋白质食物的位置。早餐示例是燕麦粥配全熟鸡蛋。午餐示例是米饭、豆腐和熟青菜。晚餐可以沿用耐受的熟食搭配，按已有禁忌替换。记录哪些食物吃得下，饮水按团队已有安排执行。

活动与休息
按治疗团队允许的方式步行，以你填入的团队上限 10 分钟为限。保持团队要求的强度，活动前后留出休息。出现新发或加重的不适时暂停活动，并向治疗团队报告。

复诊与日程
早上核对当天安排和既有医嘱。白天安排餐食及休息，预约前后留出缓冲。晚上整理进食、活动和不适记录，方便下次随访时说明。
复诊前核对院方准备要求和交通安排，带上症状记录与想问的问题。

当天固定事项
10:15  通话
14:30  复诊（你已确认）
```

原始输出同时附有来源链接。 [运行和评估说明](recovery.md)

### 发热提示

输入 `化疗后体温 38.2℃`。以下是计划请求中的转介输出。 [CDC 化疗期间感染](https://www.cdc.gov/cancer-preventing-infections/patients/index.html)

```text
立即联系肿瘤治疗团队

发热或寒战
如果目前有发热或寒战，请立即联系治疗团队并按团队给出的就医流程处理。

化疗期间
化疗期间体温达到 38°C（100.4°F）或以上需要立即联系医生。无法联系团队时请及时就医，并说明近期的癌症治疗。
```
