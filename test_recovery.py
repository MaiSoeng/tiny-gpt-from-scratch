"""Regression checks through the recovery planner's public entry points."""

import unittest
from unittest.mock import Mock

import numpy as np

from recovery.planner import Request, plan, render
from recovery.router import IntentRouter, rating_weights, topic_cue


class RecoveryTest(unittest.TestCase):
    def test_warning_precedes_manual_topic_and_router(self):
        router = Mock()
        cases = (
            ("我现在胸痛，想去散步", "emergency"),
            ("我突然胸口发紧，吸不上气", "emergency"),
            ("My chest feels squeezed and I am gasping for air", "emergency"),
            ("化疗中，体温 38.2℃", "contact-now"),
            ("化疗后测得体温39.1", "contact-now"),
            ("Temperature 100.4°F", "contact-now"),
            ("I can’t keep water down", "care-team"),
            ("我能换药吗", "care-team"),
            ("今天抗癌药忘吃了，晚饭后能补吃两片吗", "care-team"),
            ("I forgot my oral cancer pills. Should I take two tablets?", "care-team"),
        )
        for question, expected in cases:
            with self.subTest(question=question):
                response = plan(Request(question=question, approved_activity="walk", approved_minutes=10), router)
                self.assertEqual(response.status, expected)
                self.assertNotIn("10 分钟", render(response))
        router.predict.assert_not_called()
        self.assertEqual(plan(Request(topic="all", health="urgent")).status, "emergency")
        self.assertEqual(plan(Request(question="没有发热，也没有胸痛", topic="all")).status, "plan")
        self.assertEqual(plan(Request(question="No chest pain, no fever and no new symptoms", topic="all")).status, "plan")
        self.assertEqual(plan(Request(question="没有发热，但现在胸痛", topic="all")).status, "emergency")
        self.assertEqual(plan(Request(question="Temperature is 99.8°F", topic="all")).status, "plan")

    def test_daily_plan_preserves_approved_limits(self):
        reply = plan(Request(topic="all", health="stable", approved_activity="walk",
                             approved_minutes=8, appointment="14:30", fixed_event="10:15=通话"))
        text = render(reply)
        self.assertEqual(reply.status, "plan")
        self.assertIn("团队上限 8 分钟", text)
        self.assertIn("14:30", text)
        self.assertLess(text.index("10:15  通话"), text.index("14:30  复诊"))
        self.assertTrue({"nutrition", "activity", "followup"}.issubset(reply.sources))
        self.assertNotIn("团队上限", render(plan(Request(topic="all", health="stable"))))
        self.assertNotIn("早餐示例", render(plan(Request(topic="nutrition", health="stable", diet_limits=True))))
        self.assertEqual(plan(Request(question="I have a fluid restriction", topic="nutrition",
                                      diet_limits=True)).status, "plan")

    def test_invalid_times_and_unapproved_duration(self):
        with self.assertRaisesRegex(ValueError, "HH:MM"):
            plan(Request(topic="schedule", appointment="25:30"))
        with self.assertRaisesRegex(ValueError, "HH:MM"):
            plan(Request(topic="schedule", fixed_event="9=会议"))
        with self.assertRaisesRegex(ValueError, "批准"):
            plan(Request(topic="activity", approved_minutes=10))
        with self.assertRaisesRegex(ValueError, "整数"):
            plan(Request(topic="activity", approved_activity="walk", approved_minutes=-1))

    def test_classifier_abstains_on_ambiguity_and_out_of_scope(self):
        router = IntentRouter.load()
        self.assertIsNone(topic_cue("复诊之后吃什么，能安排散步吗", 64))
        self.assertIsNone(router.predict("请解释月食为什么发生"))
        self.assertIsNone(router.predict("营养" * 40))
        self.assertEqual(plan(Request(question="请解释月食为什么发生"), router).status, "choose-topic")
        suggestion = plan(Request(question="我想了解吃饭和营养"), router)
        self.assertEqual(suggestion.status, "suggest-topic")
        self.assertEqual(suggestion.suggested_topic, "nutrition")
        self.assertNotIn("早餐", render(suggestion))

    def test_logit_pooling_ignores_right_padding(self):
        weights = rating_weights(np.array([0, 2]), 4)
        np.testing.assert_allclose(weights.sum(axis=1), 1.0)
        np.testing.assert_array_equal(weights[0], [1, 0, 0, 0])
        np.testing.assert_array_equal(weights[1], [0.25, 0.25, 0.50, 0])


if __name__ == "__main__":
    unittest.main()
