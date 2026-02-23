use pyo3::prelude::*;

use crate::models::{Card, Player, Area, Park};
use crate::engine::{deal_hands, rotate_hands, build_deck, make_camp_card, NUM_PLAYERS, NUM_ROUNDS, HAND_SIZE, DRAFT_DIRECTION};
use crate::solver::solve_placement;
use crate::scoring::calculate_score;
use rand::SeedableRng;
use rand::rngs::SmallRng;
use rand::seq::SliceRandom;

// A simple PyO3 binding that runs a benchmark of Random or Heuristic.
// For now, let's implement a Random Agent and an ILP-equivalent DFS solver agent in Rust and benchmark them directly.

pub trait RustAgent {
    fn choose_draft_card(&mut self, hand: &[Card], player: &Player, round_num: usize, pick_num: usize) -> Card;
    fn choose_expansion_targets(&mut self, expansions: &[Card], player: &Player, round_num: usize) -> Vec<(Card, Area)>;
    fn place_animals(&mut self, player: &Player, round_num: usize) -> (Vec<Vec<Card>>, Vec<Card>);
}

pub struct RustRandomAgent {
    pub rng: SmallRng,
}

impl RustAgent for RustRandomAgent {
    fn choose_draft_card(&mut self, hand: &[Card], _player: &Player, _round_num: usize, _pick_num: usize) -> Card {
        hand.choose(&mut self.rng).unwrap().clone()
    }

    fn choose_expansion_targets(&mut self, expansions: &[Card], player: &Player, _round_num: usize) -> Vec<(Card, Area)> {
        let mut result = Vec::new();
        for exp in expansions {
            let target = player.park.areas.choose(&mut self.rng).unwrap().clone();
            result.push((exp.clone(), target));
        }
        result
    }

    fn place_animals(&mut self, player: &Player, _round_num: usize) -> (Vec<Vec<Card>>, Vec<Card>) {
        let mut animals = player.animal_pool.clone();
        animals.shuffle(&mut self.rng);
        let mut unplaced = Vec::new();
        // naive placement logic
        use crate::scoring::can_place_animal;
        
        let mut park_areas = player.park.areas.clone();
        for a in &mut park_areas {
            a.placed_animals.clear(); // just in case
        }

        for animal in animals {
            let mut placed = false;
            let mut indices: Vec<usize> = (0..park_areas.len()).collect();
            indices.shuffle(&mut self.rng);
            for idx in indices {
                if can_place_animal(&animal, &park_areas[idx]) {
                    park_areas[idx].placed_animals.push(animal.clone());
                    placed = true;
                    break;
                }
            }
            if !placed {
                unplaced.push(animal);
            }
        }
        let placements = park_areas.into_iter().map(|a| a.placed_animals).collect();
        (placements, unplaced)
    }
}

pub struct RustDFSAgent {
    pub rng: SmallRng,
}

impl RustAgent for RustDFSAgent {
    fn choose_draft_card(&mut self, hand: &[Card], _player: &Player, _round_num: usize, _pick_num: usize) -> Card {
        hand.choose(&mut self.rng).unwrap().clone()
    }

    fn choose_expansion_targets(&mut self, expansions: &[Card], player: &Player, _round_num: usize) -> Vec<(Card, Area)> {
        let mut result = Vec::new();
        for exp in expansions {
            let target = player.park.areas.choose(&mut self.rng).unwrap().clone();
            result.push((exp.clone(), target));
        }
        result
    }

    fn place_animals(&mut self, player: &Player, _round_num: usize) -> (Vec<Vec<Card>>, Vec<Card>) {
        solve_placement(player)
    }
}

pub struct RustGame {
    pub players: Vec<Player>,
    pub deck: Vec<Card>,
    pub rng: SmallRng,
}

impl RustGame {
    pub fn new(seed: u64) -> Self {
        RustGame {
            players: Vec::new(),
            deck: Vec::new(),
            rng: SmallRng::seed_from_u64(seed),
        }
    }

    pub fn setup(&mut self) {
        self.deck = build_deck(&mut self.rng);
        self.players.clear();
        let camp_uid_start = 10000;
        for i in 0..NUM_PLAYERS {
            let mut p = Player::new(i);
            let camp = make_camp_card(camp_uid_start + i as i32);
            p.park.add_area(Area::new(camp));
            self.players.push(p);
        }
    }
    pub fn run_benchmark(&mut self, agents: &mut [&mut dyn RustAgent]) -> Vec<Player> {
        self.setup();
        for round_num in 1..=NUM_ROUNDS {
            self.run_round(round_num, agents);
        }
        let mut res = self.players.clone();
        res.sort_by(|a, b| b.total_score.cmp(&a.total_score));
        res
    }

    fn run_round(&mut self, round_num: usize, agents: &mut [&mut dyn RustAgent]) {
        let hand_size = HAND_SIZE[round_num];
        let direction = DRAFT_DIRECTION[round_num];

        let mut hands = deal_hands(&mut self.deck, hand_size);

        for pick in 0..hand_size {
            let mut choices = Vec::new();
            for i in 0..NUM_PLAYERS {
                let chosen = agents[i].choose_draft_card(&hands[i], &self.players[i], round_num, pick);
                choices.push(chosen);
            }

            for i in 0..NUM_PLAYERS {
                self.players[i].staged_cards.push(choices[i].clone());
                hands[i].retain(|c| c.uid != choices[i].uid);
            }

            rotate_hands(&mut hands, direction);
        }

        for i in 0..NUM_PLAYERS {
            let player = &mut self.players[i];
            
            let area_cards: Vec<_> = player.staged_cards.iter().filter(|c| c.card_type == crate::models::CardType::Area).cloned().collect();
            for ac in area_cards {
                player.park.add_area(Area::new(ac));
            }

            let exp_cards: Vec<_> = player.staged_cards.iter().filter(|c| c.card_type == crate::models::CardType::Expansion).cloned().collect();
            if !exp_cards.is_empty() {
                let targets = agents[i].choose_expansion_targets(&exp_cards, player, round_num);
                for (exp_card, target_area) in targets {
                    for area in &mut player.park.areas {
                        if area.card.uid == target_area.card.uid {
                            area.attach_expansion(exp_card.clone());
                            break;
                        }
                    }
                }
            }

            let animal_cards: Vec<_> = player.staged_cards.iter().filter(|c| c.card_type == crate::models::CardType::Animal).cloned().collect();
            player.animal_pool.extend(animal_cards);
            player.staged_cards.clear();

            for area in &mut player.park.areas {
                area.placed_animals.clear();
            }

            let (placements, unplaced) = agents[i].place_animals(&player, round_num);
            for (idx, placement) in placements.into_iter().enumerate() {
                player.park.areas[idx].placed_animals = placement;
            }
            player.unplaced_animals = unplaced;
        }

        // Phase 3: Scoring
        for player in &mut self.players {
            let round_score = calculate_score(&player.park, &player.unplaced_animals);
            player.total_score += round_score;

            for area in &mut player.park.areas {
                area.placed_animals.clear();
            }
            player.unplaced_animals.clear();
        }
    }
}
