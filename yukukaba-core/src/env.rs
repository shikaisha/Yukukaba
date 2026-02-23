use pyo3::prelude::*;
use crate::models::{Card, Player, Area, CardType};
use crate::engine::{deal_hands, rotate_hands, build_deck, DRAFT_DIRECTION, HAND_SIZE, NUM_PLAYERS, NUM_ROUNDS};
use crate::solver::solve_placement;
use crate::scoring::calculate_score;
use rand::rngs::SmallRng;
use rand::{SeedableRng, Rng};
use rand::seq::SliceRandom;

pub const OBS_SIZE: usize = 378;
pub const ORACLE_OBS_SIZE: usize = 651;

#[pyclass]
pub struct YukukabaEnv {
    pub players: Vec<Player>,
    pub deck: Vec<Card>,
    pub current_round: usize,
    pub current_pick: usize,
    pub hands: Vec<Vec<Card>>,
    pub is_done: bool,
    pub rng: SmallRng,
    pub round_rewards: Vec<f32>,
}

#[pymethods]
impl YukukabaEnv {
    #[new]
    pub fn new(seed: u64) -> Self {
        let mut env = YukukabaEnv {
            players: Vec::new(),
            deck: Vec::new(),
            current_round: 1,
            current_pick: 0,
            hands: Vec::new(),
            is_done: false,
            rng: SmallRng::seed_from_u64(seed),
            round_rewards: vec![0.0; NUM_PLAYERS],
        };
        // Avoid calling reset here, user will call it
        env
    }

    pub fn reset(&mut self, seed: u64) -> Vec<Vec<f32>> {
        self.rng = SmallRng::seed_from_u64(seed);
        self.deck = build_deck(&mut self.rng);
        self.players.clear();
        
        let all_defs = crate::cards::get_all_card_defs();
        let camp_def = all_defs.into_iter().find(|c| c.name == "camp").unwrap();

        for i in 0..NUM_PLAYERS {
            let mut p = Player::new(i);
            let mut camp_clone = camp_def.clone();
            // To be robust, let's keep uid as 0 or 10000 depending on original rules.
            // The RL uses uid as index 0..90. So camp should be 0.
            camp_clone.uid = 0; 
            p.park.add_area(Area::new(camp_clone));
            self.players.push(p);
        }

        self.current_round = 1;
        self.current_pick = 0;
        self.is_done = false;
        self.round_rewards = vec![0.0; NUM_PLAYERS];

        self.deal_current_round();
        self.get_observations()
    }

    pub fn step(&mut self, actions: Vec<i32>) -> (Vec<Vec<f32>>, Vec<f32>, bool) {
        if self.is_done {
            return (self.get_observations(), vec![0.0; NUM_PLAYERS], true);
        }

        // Apply actions (UIDs)
        for i in 0..NUM_PLAYERS {
            let action_uid = actions[i];
            let hand = &mut self.hands[i];
            
            let card_idx = hand.iter().position(|c| c.uid == action_uid)
                .unwrap_or_else(|| {
                    // Fallback to random choice if invalid action provided
                    self.rng.gen_range(0..hand.len())
                });
            
            let chosen_card = hand.remove(card_idx);
            self.players[i].staged_cards.push(chosen_card);
        }

        // Rotate hands
        let direction = DRAFT_DIRECTION[self.current_round];
        rotate_hands(&mut self.hands, direction);
        self.current_pick += 1;

        // Check end of round
        if self.current_pick >= HAND_SIZE[self.current_round] {
            self.process_park_development();
            let rewards = self.round_rewards.clone();

            self.current_round += 1;
            self.current_pick = 0;

            if self.current_round > NUM_ROUNDS {
                self.is_done = true;
                return (self.get_observations(), rewards, true);
            } else {
                self.deal_current_round();
                return (self.get_observations(), rewards, false);
            }
        }

        (self.get_observations(), vec![0.0; NUM_PLAYERS], false)
    }

    pub fn valid_actions(&self) -> Vec<Vec<i32>> {
        self.hands.iter().map(|h| h.iter().map(|c| c.uid).collect()).collect()
    }

    // Helper to get raw score for RL rewards easily
    pub fn get_scores(&self) -> Vec<i32> {
        self.players.iter().map(|p| p.total_score).collect()
    }

    pub fn get_heuristic_action(&mut self, player_idx: usize) -> i32 {
        let player = &self.players[player_idx];
        let hand = &self.hands[player_idx];
        if hand.is_empty() {
            return -1;
        }

        let mut best_card_uid = hand[0].uid;
        let mut best_score = -9999.0;

        for card in hand {
            let score = crate::heuristic::score_card(card, player);
            // Tie-break with random small noise like Python agent: score += self.rng.random() * 0.01;
            // Since we can't easily add noise here without mutable rng, we'll just use score.
            // Wait, we DO have mutable self here!
            let noise: f32 = self.rng.gen_range(0.0..0.01);
            let final_score = score + noise;
            
            if final_score > best_score {
                best_score = final_score;
                best_card_uid = card.uid;
            }
        }
        best_card_uid
    }

    pub fn get_state_json(&self) -> String {
        #[derive(serde::Serialize)]
        struct State<'a> {
            players: &'a Vec<Player>,
            hands: &'a Vec<Vec<Card>>,
            current_round: usize,
            current_pick: usize,
            is_done: bool,
        }
        let state = State {
            players: &self.players,
            hands: &self.hands,
            current_round: self.current_round,
            current_pick: self.current_pick,
            is_done: self.is_done,
        };
        serde_json::to_string(&state).unwrap()
    }

    pub fn get_observations(&self) -> Vec<Vec<f32>> {
        let mut obs_all = Vec::with_capacity(NUM_PLAYERS);
        for i in 0..NUM_PLAYERS {
            obs_all.push(self.get_player_observation(i));
        }
        obs_all
    }

    pub fn get_oracle_observations(&self) -> Vec<Vec<f32>> {
        let mut obs_all = Vec::with_capacity(NUM_PLAYERS);
        for i in 0..NUM_PLAYERS {
            obs_all.push(self.get_player_oracle_observation(i));
        }
        obs_all
    }
}

impl YukukabaEnv {
    fn deal_current_round(&mut self) {
        let hand_size = HAND_SIZE[self.current_round];
        self.hands = deal_hands(&mut self.deck, hand_size);
    }

    fn process_park_development(&mut self) {
        for i in 0..NUM_PLAYERS {
            // Apply areas
            let area_cards: Vec<_> = self.players[i].staged_cards.iter().filter(|c| c.card_type == CardType::Area).cloned().collect();
            for ac in area_cards {
                self.players[i].park.add_area(Area::new(ac));
            }

            // Apply animals
            let animal_cards: Vec<_> = self.players[i].staged_cards.iter().filter(|c| c.card_type == CardType::Animal).cloned().collect();
            self.players[i].animal_pool.extend(animal_cards);

            // Apply expansions using heuristic
            let exp_cards: Vec<_> = self.players[i].staged_cards.iter().filter(|c| c.card_type == CardType::Expansion).cloned().collect();
            for exp in exp_cards {
                if !self.players[i].park.areas.is_empty() {
                    let target_idx = crate::heuristic::choose_best_expansion_target(&exp, &self.players[i]);
                    self.players[i].park.areas[target_idx].attach_expansion(exp);
                }
            }

            self.players[i].staged_cards.clear();

            for area in &mut self.players[i].park.areas {
                area.placed_animals.clear();
            }

            let (placements, unplaced) = solve_placement(&self.players[i]);
            for (idx, placement) in placements.into_iter().enumerate() {
                self.players[i].park.areas[idx].placed_animals = placement;
            }
            self.players[i].unplaced_animals = unplaced;

            let score = calculate_score(&self.players[i].park, &self.players[i].unplaced_animals);
            self.players[i].total_score += score;
            self.round_rewards[i] = score as f32;
        }
    }

    fn calculate_final_scores(&mut self) -> Vec<f32> {
        let mut final_scores = Vec::new();
        for i in 0..NUM_PLAYERS {
            final_scores.push(self.players[i].total_score as f32);
        }
        final_scores
    }

    fn get_player_oracle_observation(&self, player_idx: usize) -> Vec<f32> {
        let mut obs = vec![0.0; ORACLE_OBS_SIZE];
        let base_obs = self.get_player_observation(player_idx);
        obs[0..OBS_SIZE].copy_from_slice(&base_obs);

        let mut offset = OBS_SIZE;

        // 8. Other players' hands (91 * 2 = 182 dims)
        let left_idx = (player_idx + 1) % NUM_PLAYERS;
        let right_idx = (player_idx + 2) % NUM_PLAYERS;

        for card in &self.hands[left_idx] {
            if card.uid >= 0 && card.uid < 91 {
                obs[offset + card.uid as usize] += 1.0;
            }
        }
        offset += 91;

        for card in &self.hands[right_idx] {
            if card.uid >= 0 && card.uid < 91 {
                obs[offset + card.uid as usize] += 1.0;
            }
        }
        offset += 91;

        // 9. Remaining Deck (91 dims)
        for card in &self.deck {
            if card.uid >= 0 && card.uid < 91 {
                obs[offset + card.uid as usize] += 1.0;
            }
        }

        obs
    }

    fn get_player_observation(&self, player_idx: usize) -> Vec<f32> {
        let mut obs = vec![0.0; OBS_SIZE];
        let mut offset = 0;

        // 1. My Hand (91 dims)
        if !self.is_done {
            for card in &self.hands[player_idx] {
                if card.uid >= 0 && card.uid < 91 {
                    obs[offset + card.uid as usize] = 1.0;
                }
            }
        }
        offset += 91;

        // 2. Self Owned (91 dims)
        Self::encode_owned_cards(&self.players[player_idx], &mut obs, offset);
        offset += 91;

        // 3. Left Player Owned (91 dims)
        let left_idx = (player_idx + 1) % NUM_PLAYERS;
        Self::encode_owned_cards(&self.players[left_idx], &mut obs, offset);
        offset += 91;

        // 4. Right Player Owned (91 dims)
        let right_idx = (player_idx + 2) % NUM_PLAYERS;
        Self::encode_owned_cards(&self.players[right_idx], &mut obs, offset);
        offset += 91;

        // 5. Round (4 dims, one-hot) - we keep 4 dims to not change obs_size, but use NUM_ROUNDS
        if self.current_round >= 1 && self.current_round <= NUM_ROUNDS {
            obs[offset + self.current_round - 1] = 1.0;
        }
        offset += 4;

        // 6. Pick (9 dims, one-hot)
        if self.current_pick < 9 {
            obs[offset + self.current_pick] = 1.0;
        }
        offset += 9;

        // 7. Draft Direction (1 dim)
        if self.current_round <= NUM_ROUNDS {
            obs[offset] = DRAFT_DIRECTION[self.current_round] as f32;
        }

        obs
    }

    fn encode_owned_cards(player: &Player, obs: &mut Vec<f32>, offset: usize) {
        // Encode areas
        for area in &player.park.areas {
            if area.card.uid >= 0 && area.card.uid < 91 {
                obs[offset + area.card.uid as usize] += 1.0;
            }
            // Encode expansions attached to this area
            for exp in &area.expansions {
                if exp.uid >= 0 && exp.uid < 91 {
                    obs[offset + exp.uid as usize] += 1.0;
                }
            }
        }

        // Encode animal pool
        for animal in &player.animal_pool {
            if animal.uid >= 0 && animal.uid < 91 {
                obs[offset + animal.uid as usize] += 1.0;
            }
        }
        
        // Encode staged cards (drafted this round but not yet processed)
        for card in &player.staged_cards {
            if card.uid >= 0 && card.uid < 91 {
                obs[offset + card.uid as usize] += 1.0;
            }
        }
    }
}
