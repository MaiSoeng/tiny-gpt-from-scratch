"""Rule-based wellness planning for adult cancer survivors."""

from dataclasses import dataclass
import re
from typing import Optional

from recovery.router import normalize


SOURCES = {
    "nutrition": (
        "NCI · Nutrition During Cancer",
        "https://www.cancer.gov/about-cancer/treatment/side-effects/nutrition",
    ),
    "survivors": (
        "ACS · 营养和运动指南（癌症幸存者）",
        "https://www.cancer.org/cancer/supportive-care/nutrition-activity-with-cancer/acs-nutrition-and-physical-activity-guideline-for-survivors.html",
    ),
    "activity": (
        "ACS · Physical Activity When You Have Cancer",
        "https://www.cancer.org/cancer/supportive-care/nutrition-activity-with-cancer/physical-activity-when-you-have-cancer.html",
    ),
    "followup": (
        "NCI · Follow-Up Medical Care",
        "https://www.cancer.gov/about-cancer/coping/survivorship/follow-up-care",
    ),
    "fever": (
        "CDC · 化疗期间感染与发热",
        "https://www.cdc.gov/cancer-preventing-infections/patients/fever.html",
    ),
    "emergency": (
        "MedlinePlus · Recognizing medical emergencies",
        "https://medlineplus.gov/ency/article/001927.htm",
    ),
}
TOPICS = {
    "auto": "从提问识别", "nutrition": "饮食与营养", "activity": "日常活动",
    "schedule": "复诊与日程", "all": "一日康复计划",
}
HEALTH = {
    "unknown": "尚未确认",
    "stable": "当前无新发或加重症状",
    "new": "有新发或加重症状",
    "urgent": "有胸痛、明显呼吸困难、昏厥或严重出血等表现",
}
ACTIVITIES = {
    "": "尚未获得活动安排",
    "walk": "按治疗团队允许的方式步行",
    "seated": "按治疗团队允许的方式做坐位活动",
    "rehab": "完成康复师已布置的活动",
}

EMERGENCY = re.compile(
    r"胸(?:痛|口痛|口(?:发紧|紧|压迫感))|呼吸困难|喘不上气|喘不过气|吸不上气|不能呼吸|"
    r"晕(?:厥|倒)|昏厥|昏迷|出血不止|大出血|"
    r"chest (?:pain|pressure|tightness)|chest.{0,32}(?:squeez|tight)|shortness of breath|"
    r"(?:trouble|difficulty) breathing|gasping for air|can['’]t catch my breath|"
    r"can['’]t breathe|cannot breathe|passed out|faint(?:ed|ing)|uncontrolled bleeding|heavy bleeding"
)
FEVER = re.compile(r"发烧|高烧|低烧|发热|寒战|\bfever(?:ish)?\b|shaking chills")
TEMPERATURE = re.compile(r"(?<![\d:])([\d]{2,3}(?:\.\d+)?)\s*(?:([°º])\s*)?([cf]|摄氏(?:度)?|华氏(?:度)?|度)(?![a-z\d])")
REPORTED_TEMPERATURE = re.compile(r"(?:体温|\btemperature\b|\btemp\b)\s*(?:为|是|is|was|[:=])?\s*(\d{2,3}(?:\.\d+)?)(?![\d.:])")
NEGATION = re.compile(
    r"(?:没有(?:任何|出现|发生)?|并未|未(?:出现|发生)|无(?:明显|新发)?)\s*$|"
    r"\b(?:no|without|deny|denies|do not have|don['’]t have|not experiencing)\s+(?:(?:any|current)\s+)?$"
)
CARE_TEAM = re.compile(
    r"吞(?:咽)?不下|吞咽困难|吃不下|喝不下|持续呕吐|一直(?:吐|拉肚子)|呕吐不止|严重腹泻|体重(?:下降|掉)|"
    r"明显消瘦|伤口(?:渗液|流脓|裂开)|新的症状|症状(?:加重|恶化)|"
    r"(?:can['’]t|cannot) (?:eat|drink|swallow)|trouble swallowing|persistent vomiting|"
    r"(?:can['’]t|cannot) keep (?:food|liquids|water) down|unintentional weight loss|new symptoms|worsening symptoms"
)
CLINICAL = re.compile(
    r"诊断|是不是复发|治疗方案|化疗方案|药(?:量|物剂量)|(?:停|换|加|减)药|补充剂|保健品|中草药|"
    r"漏(?:服|吃)|补(?:服|吃|药)|忘(?:了)?(?:吃|服|用)药|药.{0,8}忘(?:吃|服|用)|"
    r"卡路里|热量目标|蛋白质(?:摄入量|目标)|喝多少水|调整限水|断食|生酮|减肥|"
    r"diagnos|recurrence|change (?:my )?(?:dose|medication)|medicine dose|supplement|"
    r"(?:forgot|missed).{0,40}(?:dose|medication|pills?|tablets?)|take (?:two|double).{0,12}(?:pills?|tablets?|dose)|"
    r"calorie (?:target|goal)|protein (?:target|goal)|how much (?:water|fluid)|"
    r"change.{0,12}fluid (?:limit|restriction)|fasting|weight loss diet"
)


@dataclass(frozen=True)
class Request:
    question: str = ""
    topic: str = "auto"
    health: str = "unknown"
    diet_limits: bool = False
    approved_activity: str = ""
    approved_minutes: Optional[int] = None
    appointment: str = ""
    fixed_event: str = ""


@dataclass(frozen=True)
class Reply:
    status: str
    title: str
    sections: tuple
    sources: tuple = ()
    suggested_topic: Optional[str] = None


def has_high_temperature(question):
    for match in TEMPERATURE.finditer(question):
        value, _, unit = match.groups()
        if float(value) >= (100.4 if unit in ("f", "华氏", "华氏度") else 38):
            return True
    for match in REPORTED_TEMPERATURE.finditer(question):
        tail = question[match.end():]
        if re.match(r"\s*(?:[°º]\s*)?(?:[cf]\b|摄氏|华氏|度)", tail):
            continue  # The explicit unit was checked above.
        value = float(match.group(1))
        if 38 <= value < 50 or value >= 100.4:
            return True
    return False


def reports_symptom(pattern, question):
    return any(
        not NEGATION.search(question[max(0, match.start() - 32):match.start()])
        for match in pattern.finditer(question)
    )


def safety_reply(request):
    """Interpose conservative help-seeking prompts before topic inference."""
    question = normalize(request.question)
    if request.health == "urgent" or reports_symptom(EMERGENCY, question):
        return Reply("emergency", "先处理可能的紧急症状", (
            ("立即求助", "如果目前出现胸痛、明显呼吸困难、昏厥或严重出血等表现，请立即联系当地急救服务或前往急诊。"),
        ), ("emergency",))
    if reports_symptom(FEVER, question) or has_high_temperature(question):
        return Reply("contact-now", "立即联系肿瘤治疗团队", (
            ("发热或寒战", "如果目前有发热或寒战，请立即联系治疗团队并按团队给出的就医流程处理。"),
            ("化疗期间", "化疗期间体温达到 38°C（100.4°F）或以上需要立即联系医生。"
                        "无法联系团队时请及时就医，并说明近期的癌症治疗。"),
        ), ("fever",))
    if request.health == "new" or reports_symptom(CARE_TEAM, question):
        return Reply("care-team", "先和治疗团队确认症状", (
            ("暂停安排", "请尽快联系治疗团队，说明症状何时开始、是否加重，以及进食和饮水有没有受影响。"
                         "如果难以吞咽、无法维持摄入或症状迅速恶化，请及时就医。"),
        ), ("nutrition", "emergency"))
    if CLINICAL.search(question):
        return Reply("care-team", "请治疗团队评估具体问题", (
            ("带去咨询", "请把用药、补充剂、营养目标或检查结果相关的问题带给肿瘤治疗团队。"
                         "涉及个体化营养方案时，可以请肿瘤营养师一起确认。"),
        ), ("nutrition", "followup"))
    return None


def nutrition_section(request):
    if request.diet_limits or request.health != "stable":
        return (
            "饮食与营养",
            "沿用治疗团队已给出的食物质地、过敏原以及饮食和饮水限制。"
            "把已知能耐受的餐食和饮品记下来。如果还没有明确的饮食安排，请向团队或肿瘤营养师确认。",
        )
    return (
        "饮食与营养",
        "从符合医嘱且平时能耐受的食物里选，给正餐留出蛋白质食物的位置。"
        "早餐示例是燕麦粥配全熟鸡蛋。午餐示例是米饭、豆腐和熟青菜。"
        "晚餐可以沿用耐受的熟食搭配，按已有禁忌替换。"
        "记录哪些食物吃得下，饮水按团队已有安排执行。",
    )


def activity_section(request):
    if request.health != "stable" or not request.approved_activity:
        return "活动与休息", "先向治疗团队确认可做的活动、强度和时长。今天的日程可以先留出休息时间。"
    text = ACTIVITIES[request.approved_activity]
    if request.approved_minutes is not None:
        text += f"，以你填入的团队上限 {request.approved_minutes} 分钟为限"
    return (
        "活动与休息",
        text + "。保持团队要求的强度，活动前后留出休息。"
        "出现新发或加重的不适时暂停活动，并向治疗团队报告。",
    )


def schedule_section(request):
    time_pattern = r"(?:[01][0-9]|2[0-3]):[0-5][0-9]"
    entries = []
    if request.appointment:
        if not re.fullmatch(time_pattern, request.appointment):
            raise ValueError("预约时间请使用 24 小时制 HH:MM，例如 14:30。")
        entries.append((request.appointment, "复诊（你已确认）"))
    if request.fixed_event:
        event = re.fullmatch(rf"({time_pattern})\s*=\s*([^\r\n]{{1,50}})", request.fixed_event)
        if not event or not event[2].strip():
            raise ValueError("其他固定事项请用 HH:MM=事项 格式，例如 10:15=通话。")
        entries.append((event[1], event[2]))
    fixed = "\n".join(f"{time}  {label}" for time, label in sorted(entries))
    if fixed:
        fixed = "\n\n当天固定事项\n" + fixed
    return (
        "复诊与日程",
        "早上核对当天安排和既有医嘱。白天安排餐食及休息，预约前后留出缓冲。"
        "晚上整理进食、活动和不适记录，方便下次随访时说明。"
        "\n复诊前核对院方准备要求和交通安排，带上症状记录与想问的问题。" + fixed,
    )


def plan(request, router=None):
    if request.health not in HEALTH or request.topic not in TOPICS:
        raise ValueError("请选择有效的康复主题和当前状况。")
    warning = safety_reply(request)
    if warning:
        return warning
    topic = request.topic
    if topic == "auto":
        topic = router.predict(request.question) if router is not None else None
        if topic in ("nutrition", "activity", "schedule"):
            return Reply("suggest-topic", f"建议主题 · {TOPICS[topic]}", (
                ("确认主题", "请确认这个主题，或选择更符合你需要的主题。"),
            ), suggested_topic=topic)
    if topic not in ("nutrition", "activity", "schedule", "all"):
        return Reply("choose-topic", "请选择一个康复主题", (
            ("可用主题", "你可以选择饮食与营养、日常活动、复诊与日程，或生成一日康复计划。"),
        ))
    sections = []
    sources = []
    if topic in ("nutrition", "all"):
        sections.append(nutrition_section(request))
        sources.extend(("nutrition", "survivors"))
    if topic in ("activity", "all"):
        if request.approved_activity not in ACTIVITIES:
            raise ValueError("请选择团队已批准的活动。")
        minutes = request.approved_minutes
        if minutes is not None and (type(minutes) is not int or not 1 <= minutes <= 1440):
            raise ValueError("时长请使用 1 到 1440 的整数，填写团队给出的分钟上限。")
        if minutes is not None and not request.approved_activity:
            raise ValueError("请先选择团队已批准的活动，再填写团队给出的时长上限。")
        sections.append(activity_section(request))
        sources.append("activity")
    if topic in ("schedule", "all"):
        sections.append(schedule_section(request))
        sources.append("followup")
    return Reply("plan", TOPICS[topic], tuple(sections), tuple(sources))


def render(reply):
    lines = [reply.title]
    for heading, body in reply.sections:
        lines.extend(("", heading, body))
    if reply.sources:
        lines.extend(("", "参考来源"))
        for key in reply.sources:
            name, url = SOURCES[key]
            lines.append(f"- {name} {url}")
    return "\n".join(lines)
