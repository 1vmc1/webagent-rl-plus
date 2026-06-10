"""tests/test_core.py
Базовые юнит-тесты для модулей WebAgent-RL+.
Запуск: pytest tests/ -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import torch


# ── DOM Utils ─────────────────────────────────────────────────────────────────

class TestDOMUtils:
    def test_extract_elements_basic(self):
        from webagent_rl_plus.env.dom_utils import extract_dom_elements

        html = """
        <html><body>
            <button id="submit">Submit</button>
            <input type="text" name="username" placeholder="Enter name">
            <a href="/about">About</a>
        </body></html>
        """
        elements = extract_dom_elements(html, max_elements=10)
        assert len(elements) >= 2
        tags = [el.tag for el in elements]
        assert "button" in tags or "input" in tags

    def test_dom_to_text(self):
        from webagent_rl_plus.env.dom_utils import extract_dom_elements, dom_to_text

        html = "<html><body><button id='btn'>Click me</button></body></html>"
        elements = extract_dom_elements(html)
        text = dom_to_text(elements, max_tokens=128)
        assert isinstance(text, str)

    def test_element_to_text(self):
        from webagent_rl_plus.env.dom_utils import DOMElement

        el = DOMElement(index=0, tag="button", text="Submit", attrs={"id": "submit-btn"})
        text = el.to_text()
        assert "[0]" in text
        assert "BUTTON" in text
        assert "submit-btn" in text


# ── Verifier ──────────────────────────────────────────────────────────────────

class TestVerifier:
    def test_text_present_predicate(self):
        from webagent_rl_plus.env.verifier import DOMVerifier

        spec = {
            "predicates": [
                {"type": "text_present", "value": "success", "weight": 1.0, "is_success": True}
            ]
        }
        verifier = DOMVerifier.from_task_spec(spec)
        result = verifier.verify("<div>Task success!</div>", {})
        assert result.success is True
        assert result.r_dom > 0.0

    def test_text_absent(self):
        from webagent_rl_plus.env.verifier import DOMVerifier

        spec = {
            "predicates": [
                {"type": "text_present", "value": "success", "weight": 1.0, "is_success": True}
            ]
        }
        verifier = DOMVerifier.from_task_spec(spec)
        result = verifier.verify("<div>Nothing here</div>", {})
        assert result.success is False
        assert result.r_dom == 0.0

    def test_url_predicate(self):
        from webagent_rl_plus.env.verifier import DOMVerifier

        spec = {
            "predicates": [
                {"type": "url_contains", "value": "/about", "weight": 1.0, "is_success": True}
            ]
        }
        verifier = DOMVerifier.from_task_spec(spec)
        result = verifier.verify("", {"current_url": "https://example.com/about"})
        assert result.success is True


# ── Reward Fusion ─────────────────────────────────────────────────────────────

class TestRewardFusion:
    def _make_verify_result(self, success=False, r_dom=0.5):
        from webagent_rl_plus.env.verifier import VerifyResult
        return VerifyResult(r_dom=r_dom, success=success, passed=[], failed=[])

    def test_success_gives_positive_reward(self):
        from webagent_rl_plus.reward.reward_fusion import RewardFusion

        cfg = {"w_orm": 0.5, "w_dom": 0.3, "w_waypoint": 0.2,
               "penalty_repeat": -0.05, "penalty_timeout": -0.2,
               "waypoint_bonus": 0.1, "orm_threshold_partial": 0.4,
               "orm_threshold_full": 0.8}
        rf = RewardFusion(cfg)
        rf.reset()

        result = rf.compute(
            verify_result=self._make_verify_result(success=True, r_dom=1.0),
            orm_score=1.0,
            action_text="click [0]",
            action_history=["click [0]"],
            waypoints_achieved=[],
            is_timeout=False,
        )
        assert result.total > 0
        assert result.success is True

    def test_timeout_gives_penalty(self):
        from webagent_rl_plus.reward.reward_fusion import RewardFusion

        cfg = {"w_orm": 0.5, "w_dom": 0.3, "w_waypoint": 0.2,
               "penalty_repeat": -0.05, "penalty_timeout": -0.2,
               "waypoint_bonus": 0.1, "orm_threshold_partial": 0.4,
               "orm_threshold_full": 0.8}
        rf = RewardFusion(cfg)
        rf.reset()

        result = rf.compute(
            verify_result=self._make_verify_result(success=False, r_dom=0.0),
            orm_score=0.0,
            action_text="none",
            action_history=["none"],
            waypoints_achieved=[],
            is_timeout=True,
        )
        assert result.penalty < 0

    def test_waypoint_bonus(self):
        from webagent_rl_plus.reward.reward_fusion import RewardFusion

        cfg = {"w_orm": 0.5, "w_dom": 0.3, "w_waypoint": 0.2,
               "penalty_repeat": -0.05, "penalty_timeout": -0.2,
               "waypoint_bonus": 0.1, "orm_threshold_partial": 0.4,
               "orm_threshold_full": 0.8}
        rf = RewardFusion(cfg)
        rf.reset()

        result = rf.compute(
            verify_result=self._make_verify_result(r_dom=0.0),
            orm_score=0.0,
            action_text="click",
            action_history=["click"],
            waypoints_achieved=["step_1"],
            is_timeout=False,
        )
        assert result.r_waypoint > 0


# ── Curriculum ────────────────────────────────────────────────────────────────

class TestCurriculum:
    def _make_sampler(self, tmp_path):
        from webagent_rl_plus.curriculum.task_sampler import TaskSampler, TaskSpec

        tasks = [
            TaskSpec(task_id=f"t{i}", description=f"Task {i}",
                     start_url="about:blank")
            for i in range(5)
        ]
        cfg = {
            "alpha": 0.4, "beta": 0.4, "gamma": 0.2,
            "min_psucc_threshold": 0.05, "max_psucc_threshold": 0.95,
            "update_freq": 5, "uncertainty_window": 10,
            "db_path": str(tmp_path / "test_curriculum.db"),
        }
        return TaskSampler(cfg, tasks)

    def test_sample_returns_tasks(self, tmp_path):
        sampler = self._make_sampler(tmp_path)
        tasks = sampler.sample(n=3)
        assert len(tasks) >= 1

    def test_update_records_episode(self, tmp_path):
        from webagent_rl_plus.curriculum.task_sampler import EpisodeStats
        sampler = self._make_sampler(tmp_path)
        sampler.update(EpisodeStats(task_id="t0", success=True, n_steps=10,
                                    total_reward=0.8))
        stats = sampler.get_stats("t0")
        assert stats["n_episodes"] == 1
        assert stats["psucc"] == 1.0


# ── Policy ────────────────────────────────────────────────────────────────────

class TestPolicy:
    def test_forward_basic(self):
        from webagent_rl_plus.executor.policy import ExecutorPolicy

        policy = ExecutorPolicy(hidden_dim=64, n_action_types=4, encoder_mode="simple")
        dom_texts = ["[0] BUTTON id=\"btn\" \"Submit\"", "[1] INPUT type=\"text\""]
        subgoal = "Click the submit button"

        out = policy.forward(dom_texts, subgoal, hidden=None)
        assert "action_type_logits" in out
        assert "element_logits" in out
        assert "value" in out
        assert out["action_type_logits"].shape[0] == 4

    def test_act_deterministic(self):
        from webagent_rl_plus.executor.policy import ExecutorPolicy

        policy = ExecutorPolicy(hidden_dim=64, n_action_types=4, encoder_mode="simple")
        dom_texts = ["[0] BUTTON \"Submit\""]

        act = policy.act(dom_texts, "click submit", deterministic=True)
        assert "action_type" in act
        assert "element_idx" in act
        assert isinstance(act["action_type"], int)


# ── Planner ───────────────────────────────────────────────────────────────────

class TestPlanner:
    def test_mock_planner_returns_output(self):
        from webagent_rl_plus.planner.llm_planner import MockPlanner

        planner = MockPlanner()
        out = planner.plan(
            task_desc="Click the login button",
            dom_text="[0] BUTTON \"Login\"",
            completed_waypoints=[],
            action_history=[],
        )
        assert out.skill is not None
        assert out.next_subgoal is not None

    def test_build_planner_mock(self):
        from webagent_rl_plus.planner.llm_planner import build_planner, MockPlanner

        planner = build_planner({}, use_llm=False)
        assert isinstance(planner, MockPlanner)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
