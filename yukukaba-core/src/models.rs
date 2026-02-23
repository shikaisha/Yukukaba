use std::collections::HashSet;
use serde::Serialize;

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize)]
pub enum CardType {
    Area,
    Expansion,
    Animal,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize)]
pub enum Effect {
    AddType(String),
    AddSize(i32),
    AllFriendly,
    PenaltyShield,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Card {
    pub name: String,
    pub card_type: CardType,
    // area fields
    pub area_type: Vec<String>,
    pub area_size: i32,
    pub area_odds: i32,
    // expansion fields
    pub effect: Option<Effect>,
    // animal fields
    pub required_type: Vec<String>,
    pub base_friendly: bool,
    pub base_point: i32,
    pub base_size: i32,
    pub ability: Option<String>,
    // unique id
    pub uid: i32,
}

#[derive(Debug, Clone, Serialize)]
pub struct Area {
    pub card: Card,
    pub effective_type: Vec<String>,
    pub effective_size: i32,
    pub has_food: bool,
    pub has_observation: bool,
    pub expansions: Vec<Card>,
    pub placed_animals: Vec<Card>,
}

impl Area {
    pub fn new(card: Card) -> Self {
        Area {
            effective_type: card.area_type.clone(),
            effective_size: card.area_size,
            has_food: false,
            has_observation: false,
            expansions: Vec::new(),
            placed_animals: Vec::new(),
            card,
        }
    }

    pub fn attach_expansion(&mut self, exp_card: Card) {
        if let Some(ref effect) = exp_card.effect {
            match effect {
                Effect::AddType(t) => {
                    if !self.effective_type.contains(t) {
                        self.effective_type.push(t.clone());
                    }
                }
                Effect::AddSize(s) => {
                    self.effective_size += s;
                }
                Effect::AllFriendly => {
                    self.has_food = true;
                }
                Effect::PenaltyShield => {
                    self.has_observation = true;
                }
            }
        }
        self.expansions.push(exp_card);
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Park {
    pub areas: Vec<Area>,
}

impl Park {
    pub fn new() -> Self {
        Park { areas: Vec::new() }
    }
    pub fn add_area(&mut self, area: Area) {
        self.areas.push(area);
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Player {
    pub player_id: usize,
    pub park: Park,
    pub animal_pool: Vec<Card>,
    pub unplaced_animals: Vec<Card>,
    pub staged_cards: Vec<Card>,
    pub total_score: i32,
}

impl Player {
    pub fn new(player_id: usize) -> Self {
        Player {
            player_id,
            park: Park::new(),
            animal_pool: Vec::new(),
            unplaced_animals: Vec::new(),
            staged_cards: Vec::new(),
            total_score: 0,
        }
    }
}
