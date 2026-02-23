use crate::cards::get_all_card_defs;
use crate::models::{Card, CardType, Park, Player, Area};
use rand::rngs::SmallRng;
use rand::{SeedableRng, Rng};

pub const NUM_PLAYERS: usize = 3;
pub const NUM_ROUNDS: usize = 3;
pub const HAND_SIZE: [usize; 4] = [0, 9, 8, 7];
pub const DRAFT_DIRECTION: [i32; 4] = [0, 1, -1, 1];

pub fn build_deck(rng: &mut SmallRng) -> Vec<Card> {
    let mut deck = Vec::new();
    let all_defs = get_all_card_defs();
    for def in all_defs {
        if def.name != "camp" {
            deck.push(def);
        }
    }
    // simple shuffle
    for i in (1..deck.len()).rev() {
        let j = rng.gen_range(0..=i);
        deck.swap(i, j);
    }
    deck
}

pub fn make_camp_card(uid: i32) -> Card {
    let defs = get_all_card_defs();
    let mut camp = defs.into_iter().find(|c| c.name == "camp").unwrap();
    camp.uid = uid;
    camp
}

pub fn deal_hands(deck: &mut Vec<Card>, hand_size: usize) -> Vec<Vec<Card>> {
    let mut hands = Vec::with_capacity(NUM_PLAYERS);
    for _ in 0..NUM_PLAYERS {
        let mut hand = Vec::with_capacity(hand_size);
        for _ in 0..hand_size {
            hand.push(deck.remove(0));
        }
        hands.push(hand);
    }
    hands
}

pub fn rotate_hands(hands: &mut Vec<Vec<Card>>, direction: i32) {
    if direction == 1 {
        let last = hands.pop().unwrap();
        hands.insert(0, last);
    } else {
        let first = hands.remove(0);
        hands.push(first);
    }
}
