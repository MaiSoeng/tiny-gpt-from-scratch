---
name: cancer-recovery-planner
description: Use the local Tiny GPT recovery planner to organize meals, approved physical activity, rest, and follow-up logistics for adults recovering from cancer treatment.
---

# Cancer recovery planner

Use the planner for daily logistics and general information. Keep the treating team's instructions as the basis for food texture, fluid limits, activity type and duration, and appointment preparation. Treat the output as a planning draft. Refer individual clinical questions to the oncology team or oncology dietitian.

Run from the repository root, or from `scripts/` inside the standalone skill bundle. Use Python with NumPy installed and pass the prompt as a single argument.

```bash
python -X utf8 -m recovery.app --cli --prompt "想了解日常餐食怎么搭配"
python -X utf8 -m recovery.app --example
```

- If the user explicitly requests a topic, choose `--topic nutrition`, `activity`, `schedule`, or `all`. Otherwise pass the prompt to the local classifier and ask the user to confirm its suggested topic. For an ambiguous or unsupported prompt, offer the returned topic choices.
- Preserve the prompt for medical concern checks. Use `--health stable` only when the user confirms no new or worsening symptoms. Use `--diet-limits` when they report restrictions. Supply `--activity` and `--minutes` only for clinician-approved activity and an already specified cap. Pass `--appointment HH:MM` for a confirmed visit and `--event "HH:MM=description"` for one other confirmed, non-clinical commitment.
- If the user says they feel different or unwell and the timing is unclear, clarify whether the symptom is new or worsening before arranging any activity.
- If the tool returns a help-seeking message, present it first and stop the planning flow. When the input itself suggests a possible emergency, put urgent help-seeking advice first even if the tool is unavailable.
- Present the applicable source links with the plan. You may translate the result while preserving the clinical constraints. Keep personal details out of files and command output that do not need them.

See the [project evaluation](https://github.com/MaiSoeng/tiny-gpt-from-scratch/blob/main/docs/recovery.md) for example runs and the synthetic topic-routing benchmark.
