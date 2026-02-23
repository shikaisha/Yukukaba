use crate::models::{Card, Area, Player, CardType, Effect};
use crate::scoring::type_match;

pub fn count_area_types(player: &Player) -> Vec<String> {
    let mut types = Vec::new();
    for area in &player.park.areas {
        for t in &area.effective_type {
            if !types.contains(t) {
                types.push(t.clone());
            }
        }
    }
    types
}

pub fn total_remaining_space(player: &Player) -> i32 {
    let mut total = 0;
    for area in &player.park.areas {
        let mut used = 0;
        for a in &area.placed_animals {
            used += a.base_size;
        }
        total += area.effective_size - used;
    }
    total
}

pub fn total_animal_size(player: &Player) -> i32 {
    player.animal_pool.iter().map(|a| a.base_size).sum()
}

fn any_area_with_type(player: &Player, animal: &Card) -> bool {
    for area in &player.park.areas {
        if type_match(animal, area) {
            return true;
        }
    }
    false
}

pub fn score_animal_card(animal: &Card, player: &Player) -> f32 {
    let mut score = animal.base_point as f32;

    let placeable = any_area_with_type(player, animal);
    if !placeable {
        score -= 3.0;
    } else {
        score += 1.0;
    }

    score -= animal.base_size as f32 * 0.3;

    let same_name_count = player.animal_pool.iter().filter(|a| a.name == animal.name).count() as f32;

    if let Some(ab) = &animal.ability {
        if ab == "RED_PANDA_POINT_BOOST" {
            score += same_name_count * 1.5;
        } else if ab == "PENGUIN_POINT_BOOST" {
            score += same_name_count * 1.0;
        } else if ab == "LION_SIZE_REDUCTION" {
            score += same_name_count * 1.0;
        } else if ab == "BEAR_SOLO_BOOST" {
            if same_name_count == 0.0 {
                score += 1.0;
            }
        } else if ab == "SLOTH_SOLO_PENALTY" {
            score += 0.5;
        }
    }

    if !animal.base_friendly {
        score -= 0.5;
    }

    score
}

pub fn score_area_card(area_card: &Card, player: &Player) -> f32 {
    let mut score = 0.0;
    score += area_card.area_odds as f32 * 2.0;
    score += area_card.area_size as f32 * 0.3;

    let park_types = count_area_types(player);
    let mut new_types = 0;
    for t in &area_card.area_type {
        if !park_types.contains(t) {
            new_types += 1;
        }
    }
    score += new_types as f32 * 2.0;

    let space = total_remaining_space(player);
    let animal_demand = total_animal_size(player);
    if animal_demand > space {
        score += 3.0;
    }

    score
}

pub fn score_expansion_card(exp_card: &Card, player: &Player) -> f32 {
    let mut score = 0.0;
    if let Some(effect) = &exp_card.effect {
        match effect {
            Effect::AddType(t) => {
                let park_types = count_area_types(player);
                if !park_types.contains(t) {
                    let mut animals_needing = 0;
                    for a in &player.animal_pool {
                        if a.required_type.contains(t) && !any_area_with_type(player, a) {
                            animals_needing += 1;
                        }
                    }
                    score += 2.0 + animals_needing as f32 * 0.5;
                } else {
                    score += 0.5;
                }
            }
            Effect::AddSize(_) => {
                let space = total_remaining_space(player);
                let animal_demand = total_animal_size(player);
                if animal_demand > space {
                    score += 3.0;
                } else {
                    score += 1.0;
                }
            }
            Effect::AllFriendly => {
                let hungry_count = player.animal_pool.iter().filter(|a| !a.base_friendly).count();
                score += 1.0 + hungry_count as f32 * 0.5;
            }
            Effect::PenaltyShield => {
                score += 1.5;
            }
        }
    }
    score
}

pub fn score_card(card: &Card, player: &Player) -> f32 {
    match card.card_type {
        CardType::Animal => score_animal_card(card, player),
        CardType::Area => score_area_card(card, player),
        CardType::Expansion => score_expansion_card(card, player),
    }
}

pub fn choose_best_expansion_target(exp_card: &Card, player: &Player) -> usize {
    let mut best_idx = 0;
    let mut best_score = -999.0;

    for (i, area) in player.park.areas.iter().enumerate() {
        let mut score = 0.0;

        if let Some(effect) = &exp_card.effect {
            match effect {
                Effect::AddType(t) => {
                    if !area.effective_type.contains(t) {
                        let mut gain = 0;
                        for a in &player.animal_pool {
                            if a.required_type.contains(t) {
                                let mut has_intersect = false;
                                for rt in &a.required_type {
                                    if area.effective_type.contains(rt) {
                                        has_intersect = true;
                                        break;
                                    }
                                }
                                if !has_intersect {
                                    gain += 1;
                                }
                            }
                        }
                        score += 3.0 + gain as f32;
                    } else {
                        score -= 1.0;
                    }
                }
                Effect::AddSize(_) => {
                    let mut used = 0;
                    for a in &area.placed_animals {
                        used += a.base_size;
                    }
                    let remaining = area.effective_size - used;
                    score += (10 - remaining) as f32;
                    score += area.card.area_odds as f32;
                }
                Effect::AllFriendly => {
                    let mut hungry_placeable = 0;
                    for a in &player.animal_pool {
                        if !a.base_friendly && type_match(a, area) {
                            hungry_placeable += 1;
                        }
                    }
                    score += hungry_placeable as f32 * 2.0;
                    score += area.effective_size as f32 * 0.2;
                }
                Effect::PenaltyShield => {
                    score += area.effective_size as f32 * 0.5;
                    score -= area.card.area_odds as f32 * 0.5;
                }
            }
        }

        if score > best_score {
            best_score = score;
            best_idx = i;
        }
    }

    best_idx
}
