"""Local desktop and command-line interface for the recovery planner."""

import argparse
from dataclasses import replace
from pathlib import Path

from recovery.planner import ACTIVITIES, HEALTH, SOURCES, TOPICS, Request, plan, render, safety_reply
from recovery.router import CHECKPOINT, IntentRouter


EXAMPLE = Request(
    question="想把餐食、散步和下午的复诊安排好。",
    topic="all", health="stable", approved_activity="walk", approved_minutes=10, appointment="14:30",
    fixed_event="10:15=通话",
)


def load_router(path):
    try:
        return IntentRouter.load(path)
    except (OSError, KeyError, ValueError):
        # Manual topics are independent of the optional model.
        return None


def desktop(router):
    import tkinter as tk
    from tkinter import ttk
    import webbrowser

    canvas, paper, ink, muted = "#edf3f1", "#ffffff", "#172c28", "#48625b"
    teal, urgent = "#106756", "#a02d34"
    font = ("Microsoft YaHei UI", 11)
    root = tk.Tk()
    root.title("癌症康复日程")
    root.geometry("1070x810")
    root.minsize(910, 750)
    root.configure(bg=canvas)
    root.option_add("*Font", font)

    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure("Form.TCheckbutton", font=font, background=paper, foreground=ink, padding=(0, 6))
    style.configure("Form.TCombobox", padding=(4, 6), fieldbackground=paper)
    style.map("Form.TCombobox", fieldbackground=[("readonly", paper)], foreground=[("readonly", ink)])
    style.configure("Accent.TButton", background=teal, foreground=paper, padding=(12, 9))
    style.map("Accent.TButton", background=[("active", "#0b5447")])
    style.configure("Flat.TButton", background=canvas, foreground=ink, padding=(10, 8))

    header = tk.Frame(root, bg=canvas)
    header.pack(fill="x", padx=27, pady=(20, 15))
    tk.Label(header, text="癌症康复日程", bg=canvas, fg=ink,
             font=("Microsoft YaHei UI", 24, "bold")).pack(anchor="w")
    tk.Label(header, text="整理成人康复期的餐食、已获准的活动和复诊安排。内容在本机处理。",
             bg=canvas, fg=muted).pack(anchor="w", pady=(4, 0))

    layout = tk.Frame(root, bg=canvas)
    layout.pack(expand=True, fill="both", padx=27, pady=(0, 22))
    layout.grid_columnconfigure(1, weight=1)
    layout.grid_rowconfigure(0, weight=1)
    form = tk.Frame(layout, bg=paper, padx=17, pady=12)
    form.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
    output = tk.Frame(layout, bg=paper, padx=18, pady=14)
    output.grid(row=0, column=1, sticky="nsew")
    form.grid_columnconfigure(0, weight=1)

    topic = tk.StringVar(value=TOPICS["auto"] if router else TOPICS["all"])
    health = tk.StringVar(value=HEALTH["unknown"])
    activity = tk.StringVar(value=ACTIVITIES[""])
    diet = tk.BooleanVar(value=False)
    minutes = tk.StringVar()
    appointment = tk.StringVar()
    event = tk.StringVar()

    def label(parent, text, row):
        return tk.Label(parent, text=text, bg=paper, fg=ink, anchor="w").grid(
            row=row, column=0, columnspan=2, sticky="ew", pady=(6, 3),
        )

    def dropdown(text, row, mapping, variable):
        label(form, text, row)
        ttk.Combobox(form, textvariable=variable, values=list(mapping.values()), width=37,
                     state="readonly", style="Form.TCombobox").grid(
            row=row + 1, column=0, columnspan=2, sticky="ew",
        )

    label(form, "你想安排什么？", 0)
    question = tk.Text(form, width=38, height=3, wrap="word", bg="#f6f8f7", fg=ink,
                       padx=8, pady=6, relief="flat", highlightthickness=0)
    question.grid(row=1, column=0, columnspan=2, sticky="ew")
    dropdown("规划主题", 2, TOPICS, topic)
    dropdown("当前状况", 4, HEALTH, health)
    ttk.Checkbutton(form, text="有饮食、饮水或食物质地限制", variable=diet,
                    style="Form.TCheckbutton").grid(row=6, column=0, columnspan=2, sticky="w")
    dropdown("团队已批准的活动", 7, ACTIVITIES, activity)
    label(form, "团队给出的活动上限（分钟，可留空）", 9)
    ttk.Entry(form, textvariable=minutes).grid(row=10, column=0, columnspan=2, sticky="ew", ipady=4)
    label(form, "已确认的复诊时间（HH:MM，可留空）", 11)
    ttk.Entry(form, textvariable=appointment).grid(row=12, column=0, columnspan=2, sticky="ew", ipady=4)
    label(form, "其他固定事项（可留空，如 10:15=通话）", 13)
    ttk.Entry(form, textvariable=event).grid(row=14, column=0, columnspan=2, sticky="ew", ipady=4)

    output.grid_columnconfigure(0, weight=1)
    output.grid_rowconfigure(1, weight=1)
    tk.Label(output, text="规划结果", bg=paper, fg=ink,
             font=("Microsoft YaHei UI", 16, "bold")).grid(row=0, column=0, sticky="w", pady=(0, 6))
    panel = tk.Frame(output, bg=paper)
    panel.grid(row=1, column=0, sticky="nsew")
    box = tk.Text(panel, wrap="word", bg=paper, fg=ink, relief="flat", padx=0, pady=10,
                  state="disabled", highlightthickness=0, font=font, spacing3=5)
    bar = ttk.Scrollbar(panel, orient="vertical", command=box.yview)
    box.configure(yscrollcommand=bar.set)
    bar.pack(side="right", fill="y")
    box.pack(side="left", expand=True, fill="both")
    box.tag_configure("title", foreground=ink, font=("Microsoft YaHei UI", 14, "bold"), spacing3=10)
    box.tag_configure("alert", foreground=urgent, font=("Microsoft YaHei UI", 14, "bold"), spacing3=10)
    box.tag_configure("heading", foreground=teal, font=("Microsoft YaHei UI", 11, "bold"))
    box.tag_configure("link", foreground=teal, underline=True)
    status = tk.StringVar(value="选择主题或输入问题后生成计划。" if router else "当前可以手动选择主题。")
    tk.Label(output, textvariable=status, bg=paper, fg=muted, anchor="w",
             wraplength=455, justify="left").grid(row=2, column=0, sticky="ew", pady=(9, 0))
    latest_reply = None

    def value(mapping, variable):
        return next(key for key, title in mapping.items() if title == variable.get())

    def compose():
        nonlocal latest_reply
        inquiry = question.get("1.0", "end-1c")
        request = Request(
            question=inquiry, topic=value(TOPICS, topic), health=value(HEALTH, health),
            diet_limits=diet.get(), approved_activity=value(ACTIVITIES, activity),
            appointment=appointment.get().strip(),
            fixed_event=event.get().strip(),
        )
        try:
            reply = safety_reply(request)
            if reply is None:
                raw = minutes.get().strip()
                if raw and not raw.isdecimal():
                    raise ValueError("活动上限请填写分钟整数。")
                reply = plan(replace(request, approved_minutes=int(raw) if raw else None), router)
        except ValueError as error:
            status.set(str(error))
            latest_reply = None
            box.configure(state="normal")
            box.delete("1.0", "end")
            box.configure(state="disabled")
            confirm.grid_remove()
            return
        latest_reply = reply
        if reply.suggested_topic:
            confirm.grid()
            status.set("确认建议主题，或手动选择其他主题。")
        else:
            confirm.grid_remove()
            status.set("可复制结果，或打开来源查看原文。")
        box.configure(state="normal")
        box.delete("1.0", "end")
        tag = "alert" if reply.status in ("emergency", "contact-now") else "title"
        box.insert("end", reply.title + "\n", tag)
        for heading, text in reply.sections:
            box.insert("end", heading + "\n", "heading")
            box.insert("end", text + "\n\n")
        for key in reply.sources:
            name, url = SOURCES[key]
            tag = "source_" + key
            box.insert("end", name + "\n", ("link", tag))
            box.tag_bind(tag, "<Button-1>", lambda event, address=url: webbrowser.open(address))
        box.configure(state="disabled")
        box.yview_moveto(0)

    def example():
        question.delete("1.0", "end")
        question.insert("1.0", EXAMPLE.question)
        topic.set(TOPICS[EXAMPLE.topic])
        health.set(HEALTH[EXAMPLE.health])
        activity.set(ACTIVITIES[EXAMPLE.approved_activity])
        diet.set(False)
        minutes.set(str(EXAMPLE.approved_minutes))
        appointment.set(EXAMPLE.appointment)
        event.set(EXAMPLE.fixed_event)
        compose()
        status.set("这是虚构演示，活动上限来自示例表单。")

    def copy():
        if latest_reply is not None:
            root.clipboard_clear()
            root.clipboard_append(render(latest_reply))
            status.set("已复制。")

    def accept_topic():
        if latest_reply is not None and latest_reply.suggested_topic:
            topic.set(TOPICS[latest_reply.suggested_topic])
            compose()

    buttons = tk.Frame(form, bg=paper)
    buttons.grid(row=15, column=0, columnspan=2, sticky="w", pady=(13, 3))
    ttk.Button(buttons, text="生成计划", command=compose, style="Accent.TButton").pack(side="left")
    ttk.Button(buttons, text="加载示例", command=example, style="Flat.TButton").pack(side="left", padx=8)
    ttk.Button(output, text="复制结果", command=copy, style="Flat.TButton").grid(
        row=3, column=0, sticky="e", pady=(10, 0),
    )
    confirm = ttk.Button(output, text="使用这个主题", command=accept_topic, style="Accent.TButton")
    confirm.grid(row=3, column=0, sticky="w", pady=(10, 0))
    confirm.grid_remove()
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--cli", action="store_true", help="print the plan without opening the desktop")
    parser.add_argument("--example", action="store_true", help="print a fictional one-day plan")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--topic", choices=TOPICS, default="auto")
    parser.add_argument("--health", choices=HEALTH, default="unknown")
    parser.add_argument("--diet-limits", action="store_true")
    parser.add_argument("--activity", choices=("walk", "seated", "rehab"), default="")
    parser.add_argument("--minutes", type=int)
    parser.add_argument("--appointment", default="")
    parser.add_argument("--event", default="", help="existing non-clinical event as HH:MM=description")
    args = parser.parse_args()
    if args.example:
        if args.prompt:
            parser.error("use --example on its own, or pass a real request with --cli")
        print(render(plan(EXAMPLE)))
        return
    if args.cli or args.prompt or args.topic != "auto":
        request = Request(
            question=args.prompt, topic=args.topic, health=args.health, diet_limits=args.diet_limits,
            approved_activity=args.activity, approved_minutes=args.minutes, appointment=args.appointment,
            fixed_event=args.event,
        )
        try:
            reply = plan(request, load_router(args.checkpoint) if args.topic == "auto" else None)
        except ValueError as error:
            parser.exit(2, str(error) + "\n")
        print(render(reply))
    else:
        desktop(load_router(args.checkpoint)).mainloop()


if __name__ == "__main__":
    main()
