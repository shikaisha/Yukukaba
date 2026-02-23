use crate::models::{Area, Card, Park};

pub const PENALTY_PER_OPEN_AREA: i32 = -2;
pub const PENALTY_PER_UNPLACED_ANIMAL: i32 = -2;

pub fn get_effective_friendly(animal: &Card, area: &Area) -> bool {
    if area.has_food {
        return true;
    }
    if let Some(ref ability) = animal.ability {
        if ability == "CONDITIONAL_FRIENDLY" {
            return area.effective_type.contains(&"grass".to_string())
                && area.effective_type.contains(&"water".to_string());
        }
    }
    animal.base_friendly
}

pub fn get_effective_size(animal: &Card, area: &Area, hypothetical_extra_count: i32) -> i32 {
    if let Some(ref ability) = animal.ability {
        if ability == "LION_SIZE_REDUCTION" {
            let mut lion_count = area.placed_animals.iter().filter(|a| a.name == "lion").count() as i32;
            lion_count += hypothetical_extra_count;
            if lion_count >= 2 {
                return 2;
            } else {
                return 3;
            }
        }
    }
    animal.base_size
}

pub fn get_effective_point(animal: &Card, area: &Area) -> i32 {
    let animals = &area.placed_animals;

    if let Some(ref ability) = animal.ability {
        if ability == "RED_PANDA_POINT_BOOST" {
            let count = animals.iter().filter(|a| a.name == "red_panda").count();
            return if count >= 2 { 3 } else { 1 };
        }
        if ability == "FROG_POINT_BOOST" {
            if area.effective_type.contains(&"water".to_string())
                && area.effective_type.contains(&"forest".to_string())
            {
                return 2;
            }
            return 1;
        }
        if ability == "PENGUIN_POINT_BOOST" {
            let count = animals.iter().filter(|a| a.name == "penguin").count();
            return if count >= 3 { 2 } else { 1 };
        }
        if ability == "BEAR_SOLO_BOOST" {
            return if animals.len() == 1 { 4 } else { 3 };
        }
        if ability == "SLOTH_SOLO_PENALTY" {
            return if animals.len() == 1 { 0 } else { 2 };
        }
    }

    animal.base_point
}

pub fn type_match(animal: &Card, area: &Area) -> bool {
    for req in &animal.required_type {
        if area.effective_type.contains(req) {
            return true;
        }
    }
    false
}

pub fn can_place_animal(animal: &Card, area: &Area) -> bool {
    if !type_match(animal, area) {
        return false;
    }

    let mut used = 0;
    let mut needed = 0;

    if let Some(ref ability) = animal.ability {
        if ability == "LION_SIZE_REDUCTION" {
            let lion_count_after = area.placed_animals.iter().filter(|a| a.name == "lion").count() as i32 + 1;
            let size_after = if lion_count_after >= 2 { 2 } else { 3 };
            for a in &area.placed_animals {
                if a.name == "lion" {
                    used += size_after;
                } else {
                    used += get_effective_size(a, area, 0);
                }
            }
            needed = size_after;
        } else {
            for a in &area.placed_animals {
                used += get_effective_size(a, area, 0);
            }
            needed = get_effective_size(animal, area, 0);
        }
    } else {
        for a in &area.placed_animals {
            used += get_effective_size(a, area, 0);
        }
        needed = get_effective_size(animal, area, 0);
    }

    if used + needed > area.effective_size {
        return false;
    }

    let new_friendly = get_effective_friendly(animal, area);
    if !new_friendly {
        for existing in &area.placed_animals {
            if existing.name != animal.name {
                return false;
            }
        }
    } else {
        for existing in &area.placed_animals {
            let existing_friendly = get_effective_friendly(existing, area);
            if !existing_friendly && existing.name != animal.name {
                return false;
            }
        }
    }

    true
}

pub fn calculate_area_score(area: &Area) -> i32 {
    let mut point_sum = 0;
    for a in &area.placed_animals {
        point_sum += get_effective_point(a, area);
    }
    let mut score = point_sum * area.card.area_odds;

    let mut used = 0;
    for a in &area.placed_animals {
        used += get_effective_size(a, area, 0);
    }
    let remaining = area.effective_size - used;

    if remaining > 0 && !area.has_observation {
        score += PENALTY_PER_OPEN_AREA;
    }

    score
}

pub fn calculate_score(park: &Park, unplaced_animals: &[Card]) -> i32 {
    let mut total = 0;
    for area in &park.areas {
        total += calculate_area_score(area);
    }
    total += (unplaced_animals.len() as i32) * PENALTY_PER_UNPLACED_ANIMAL;
    total
}
