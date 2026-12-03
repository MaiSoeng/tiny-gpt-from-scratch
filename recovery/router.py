"""The local intent classifier used by the recovery planner."""

import re
import unicodedata
from pathlib import Path

import numpy as np

import model as gpt
from scaffold import load_checkpoint


LABELS = ("nutrition", "activity", "schedule", "other")
SPECIAL = ("\x00", "\x01", "\x02")  # padding, unknown character, end of input
CHECKPOINT = Path(__file__).with_name("intent-router.npz")
TOPIC_CUES = {
    "nutrition": re.compile(
        r"吃|菜|餐|食物|饮食|营养|米饭|菜单|食材|蛋白质|"
        r"\b(?:meals?|snacks?|breakfast|lunch|dinner|supper|foods?|eat|eating|"
        r"protein|nutrition|menu|grocery|groceries|vegetables)\b"
    ),
    "activity": re.compile(
        r"锻炼|运动|散步|步行|活动|走路|走动|拉伸|康复师|"
        r"\b(?:exercis\w*|walk\w*|activit\w*|movement|moves?|moving|workouts?|stretch\w*)\b"
    ),
    "schedule": re.compile(
        r"复诊|随访|复查|日程|时间表|日历|就诊|门诊|预约|待办|作息|"
        r"\b(?:calendar|schedule|timetable|appointments?|clinic visit|follow[- ]?up|check[- ]?ups?)\b"
    ),
}


def normalize(text):
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(normalized.split())


def encode_inputs(texts, stoi, context):
    """Right pad each batch, keeping the actual end position for classification."""
    sequences = [
        [stoi.get(ch, 1) for ch in normalize(text)[:context - 1]] + [2]
        for text in texts
    ]
    last = np.array([len(sequence) - 1 for sequence in sequences])
    ids = np.zeros((len(sequences), int(last.max()) + 1), dtype=np.int64)
    for row, sequence in enumerate(sequences):
        ids[row, :len(sequence)] = sequence
    return ids, last


def rating_weights(last, width):
    """Combine the causal end-token summary with the mean of observed characters."""
    positions = np.arange(width)[None, :]
    weights = (positions < last[:, None]).astype(np.float32)
    weights *= (0.5 / np.maximum(last, 1)).astype(np.float32)[:, None]
    weights[np.arange(len(last)), last] = np.where(last > 0, 0.5, 1.0)
    return weights


def pool_logits(logits, weights):
    return (logits * weights[..., None]).sum(axis=1)


def intent_logits(params, ids, last):
    logits, _ = gpt.full_model_forward(ids, params)
    return pool_logits(logits, rating_weights(last, ids.shape[1]))


def topic_cue(text, context):
    normalized = normalize(text)
    if not normalized or len(normalized) >= context:
        return None
    matches = [topic for topic, pattern in TOPIC_CUES.items() if pattern.search(normalized)]
    return matches[0] if len(matches) == 1 else None


class IntentRouter:
    def __init__(self, params, metadata):
        self.params = params
        self.stoi = gpt.build_stoi(metadata["vocab"])
        self.threshold = float(metadata["decision_threshold"])

    @classmethod
    def load(cls, path=CHECKPOINT):
        params, metadata = load_checkpoint(path)
        if metadata.get("task") != "recovery_intent" or metadata.get("labels") != list(LABELS):
            raise ValueError("checkpoint is not a supported recovery intent router")
        if metadata.get("pooling") != "end-and-mean":
            raise ValueError("unsupported intent pooling")
        return cls(params, metadata)

    def predict(self, text):
        cue = topic_cue(text, self.params["block_size"])
        if cue is None:
            return None
        ids, last = encode_inputs([text], self.stoi, self.params["block_size"])
        probs = gpt.stable_softmax_2d_rowwise(intent_logits(self.params, ids, last))[0]
        index = int(probs.argmax())
        return cue if LABELS[index] == cue and probs[index] >= self.threshold else None
