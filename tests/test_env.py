"""
tests/test_env.py — 環境の obs/action shape 検証（新規）

Phase 1-B 完了の確認に使用する。Phase 2-B-1 で新観測空間の shape を追加する。
"""
import unittest
import numpy as np

from yukukaba.env import env


class TestEnvObsShape(unittest.TestCase):
    def setUp(self):
        self.env = env()
        self.obs, _ = self.env.reset(seed=42)

    def test_agents_count(self):
        self.assertEqual(len(self.env.agents), 3)

    def test_obs_shape_v1(self):
        """obs_version=1 (デフォルト): observation shape は (378,)"""
        for agent in self.env.agents:
            obs_vec = self.obs[agent]["observation"]
            self.assertEqual(obs_vec.shape, (378,))
            self.assertEqual(obs_vec.dtype, np.float32)

    def test_mask_shape(self):
        """action_mask shape は (91,)"""
        for agent in self.env.agents:
            mask = self.obs[agent]["action_mask"]
            self.assertEqual(mask.shape, (91,))

    def test_mask_has_valid_actions(self):
        """マスクには少なくとも1つ以上の有効アクションがある"""
        for agent in self.env.agents:
            mask = self.obs[agent]["action_mask"]
            self.assertGreater(mask.sum(), 0)

    def test_step_returns_correct_agents(self):
        """step 後も agents が正しく管理されている"""
        actions = {
            agent: int(np.argmax(self.obs[agent]["action_mask"]))
            for agent in self.env.agents
        }
        obs2, rewards, terminations, truncations, infos = self.env.step(actions)
        self.assertIsInstance(rewards, dict)
        self.assertIsInstance(terminations, dict)

    def test_full_game_completion(self):
        """ゲームが終了するまで step し続けても例外が出ない"""
        game_env = env()
        obs, _ = game_env.reset(seed=99)
        steps = 0
        while game_env.agents:
            actions = {
                ag: int(np.argmax(obs[ag]["action_mask"]))
                for ag in game_env.agents
            }
            obs, _, _, _, _ = game_env.step(actions)
            steps += 1
            self.assertLess(steps, 10000, "Game appears to be stuck in infinite loop")


class TestOracleEnvObsShape(unittest.TestCase):
    def setUp(self):
        self.env = env(oracle=True)
        self.obs, _ = self.env.reset(seed=42)

    def test_oracle_obs_shape(self):
        """oracle モード: observation shape は (651,)"""
        for agent in self.env.agents:
            obs_vec = self.obs[agent]["observation"]
            self.assertEqual(obs_vec.shape, (651,))

    def test_oracle_mask_shape(self):
        """oracle モード: action_mask shape は (91,)"""
        for agent in self.env.agents:
            mask = self.obs[agent]["action_mask"]
            self.assertEqual(mask.shape, (91,))


if __name__ == "__main__":
    unittest.main(verbosity=2)
