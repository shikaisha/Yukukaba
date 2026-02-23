import functools
import random
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import yukukaba_core
from pettingzoo.utils.env import ParallelEnv
from pettingzoo.utils import parallel_to_aec, wrappers

class YukukabaParallelEnv(ParallelEnv):
    metadata = {
        'render_modes': ['human'],
        'name': 'yukukaba_v1',
    }

    def __init__(self, render_mode=None, oracle=False):
        self.render_mode = render_mode
        self.oracle = oracle
        self.possible_agents = ["player_0", "player_1", "player_2"]
        # action space: 91 discrete choices (card UIDs)
        # observation space: 378 dimensions (normal) or 651 dimensions (oracle)
        from gymnasium.spaces import Discrete, Box, Dict as GymDict
        
        obs_size = 651 if oracle else 378
        
        self.action_spaces = {agent: Discrete(91) for agent in self.possible_agents}
        self.observation_spaces = {
            agent: GymDict({
                "observation": Box(low=0, high=10, shape=(obs_size,), dtype=np.float32),
                "action_mask": Box(low=0, high=1, shape=(91,), dtype=np.int8),
            }) for agent in self.possible_agents
        }
        
        self.agents = []
        self._env = None

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent):
        return self.observation_spaces[agent]

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent):
        return self.action_spaces[agent]

    def reset(self, seed=None, options=None):
        if seed is None:
            seed = random.randint(0, 1000000)
            
        self.agents = self.possible_agents[:]
        self._env = yukukaba_core.YukukabaEnv(seed)
        
        raw_obs_list = self._env.reset(seed)
        if self.oracle:
            raw_obs_list = self._env.get_oracle_observations()
        valid_actions_list = self._env.valid_actions()
        
        observations = {}
        for i, agent in enumerate(self.agents):
            mask = np.zeros(91, dtype=np.int8)
            for uid in valid_actions_list[i]:
                mask[uid] = 1
                
            observations[agent] = {
                "observation": np.array(raw_obs_list[i], dtype=np.float32),
                "action_mask": mask
            }
            
        infos = {agent: {} for agent in self.agents}
        return observations, infos

    def step(self, actions: Dict[str, int]):
        if not self.agents:
            return {}, {}, {}, {}, {}

        # Convert action dict to list of uids
        action_list = [-1] * 3
        for i, agent in enumerate(self.possible_agents):
            if agent in actions:
                action_list[i] = actions[agent]
                
        raw_obs, scores, is_done = self._env.step(action_list)
        if self.oracle:
            raw_obs = self._env.get_oracle_observations()
        
        rewards = {agent: scores[i] for i, agent in enumerate(self.possible_agents) if agent in self.agents}
        terminations = {agent: is_done for agent in self.agents}
        truncations = {agent: False for agent in self.agents}
        infos = {agent: {} for agent in self.agents}
        
        if is_done:
            self.agents = []
            valid_actions_list = [[], [], []]
        else:
            valid_actions_list = self._env.valid_actions()

        observations = {}
        for i, agent in enumerate(self.possible_agents):
            if agent in self.agents or is_done: # need observations for terminating step
                mask = np.zeros(91, dtype=np.int8)
                if not is_done:
                    for uid in valid_actions_list[i]:
                        mask[uid] = 1
                        
                observations[agent] = {
                    "observation": np.array(raw_obs[i], dtype=np.float32),
                    "action_mask": mask
                }

        return observations, rewards, terminations, truncations, infos

    def render(self):
        pass
        
    def close(self):
        pass

def env(**kwargs):
    e = YukukabaParallelEnv(**kwargs)
    return e

def make_aec_env(**kwargs):
    return parallel_to_aec(env(**kwargs))

# Test script
if __name__ == "__main__":
    import time
    test_env = env()
    obs, info = test_env.reset(seed=42)
    
    start = time.time()
    num_games = 100
    for _ in range(num_games):
        while test_env.agents:
            # Random action sampling
            actions = {}
            for agent in test_env.agents:
                valid_actions = np.where(obs[agent]["action_mask"] == 1)[0]
                actions[agent] = int(np.random.choice(valid_actions))
            
            obs, rewards, terminations, truncations, infos = test_env.step(actions)
            
        obs, info = test_env.reset()
    
    print(f"Played {num_games} games in {time.time() - start:.3f} s")
