use crate::models::{Card, CardType, Effect};

pub fn get_all_card_defs() -> Vec<Card> {
    let mut cards = Vec::new();
    let mut uid = 0;

    let mut add_card = |name: &str,
                        card_type: CardType,
                        area_type: Vec<&str>,
                        area_size: i32,
                        area_odds: i32,
                        effect: Option<Effect>,
                        required_type: Vec<&str>,
                        base_friendly: bool,
                        base_point: i32,
                        base_size: i32,
                        ability: Option<&str>,
                        copies: usize| {
        for _ in 0..copies {
            cards.push(Card {
                name: name.to_string(),
                card_type: card_type.clone(),
                area_type: area_type.iter().map(|&s| s.to_string()).collect(),
                area_size,
                area_odds,
                effect: effect.clone(),
                required_type: required_type.iter().map(|&s| s.to_string()).collect(),
                base_friendly,
                base_point,
                base_size,
                ability: ability.map(|s| s.to_string()),
                uid,
            });
            uid += 1;
        }
    };

    // AREA_CARDS
    // camp (copies=0 internally handled for setup normally, we provide 1 for reference or build dynamically)
    add_card("camp", CardType::Area, vec!["water", "forest", "grass"], 6, 1, None, vec![], true, 0, 0, None, 1);
    add_card("savanna", CardType::Area, vec!["grass"], 10, 1, None, vec![], true, 0, 0, None, 3);
    add_card("lake", CardType::Area, vec!["water"], 6, 1, None, vec![], true, 0, 0, None, 3);
    add_card("oasis", CardType::Area, vec!["grass", "water", "forest"], 1, 2, None, vec![], true, 0, 0, None, 3);
    add_card("jungle", CardType::Area, vec!["forest"], 8, 1, None, vec![], true, 0, 0, None, 3);
    add_card("plateau", CardType::Area, vec!["grass", "forest"], 7, 1, None, vec![], true, 0, 0, None, 3);
    add_card("valley", CardType::Area, vec!["water", "forest"], 2, 2, None, vec![], true, 0, 0, None, 3);
    add_card("wetland", CardType::Area, vec!["grass", "water"], 5, 1, None, vec![], true, 0, 0, None, 3);

    // EXPANSION_CARDS
    add_card("add_water", CardType::Expansion, vec![], 0, 1, Some(Effect::AddType("water".to_string())), vec![], true, 0, 0, None, 2);
    add_card("add_grass", CardType::Expansion, vec![], 0, 1, Some(Effect::AddType("grass".to_string())), vec![], true, 0, 0, None, 2);
    add_card("add_forest", CardType::Expansion, vec![], 0, 1, Some(Effect::AddType("forest".to_string())), vec![], true, 0, 0, None, 2);
    add_card("expansion", CardType::Expansion, vec![], 0, 1, Some(Effect::AddSize(2)), vec![], true, 0, 0, None, 3); // note: original card name spelling is 'expanshion'
    add_card("food", CardType::Expansion, vec![], 0, 1, Some(Effect::AllFriendly), vec![], true, 0, 0, None, 3);
    add_card("observation", CardType::Expansion, vec![], 0, 1, Some(Effect::PenaltyShield), vec![], true, 0, 0, None, 3);

    // ANIMAL_CARDS
    add_card("hippo", CardType::Animal, vec![], 0, 1, None, vec!["grass", "water"], false, 5, 4, Some("CONDITIONAL_FRIENDLY"), 4);
    add_card("crocodile", CardType::Animal, vec![], 0, 1, None, vec!["grass", "water"], false, 3, 3, None, 4);
    add_card("lion", CardType::Animal, vec![], 0, 1, None, vec!["grass"], false, 3, 3, Some("LION_SIZE_REDUCTION"), 4);
    add_card("giraffe", CardType::Animal, vec![], 0, 1, None, vec!["grass"], true, 3, 4, None, 4);
    add_card("red_panda", CardType::Animal, vec![], 0, 1, None, vec!["forest"], true, 1, 2, Some("RED_PANDA_POINT_BOOST"), 4);
    add_card("frog", CardType::Animal, vec![], 0, 1, None, vec!["grass", "water"], true, 1, 1, Some("FROG_POINT_BOOST"), 4);
    add_card("penguin", CardType::Animal, vec![], 0, 1, None, vec!["water"], true, 1, 1, Some("PENGUIN_POINT_BOOST"), 5);
    add_card("bear", CardType::Animal, vec![], 0, 1, None, vec!["forest"], false, 3, 3, Some("BEAR_SOLO_BOOST"), 4);
    add_card("manatee", CardType::Animal, vec![], 0, 1, None, vec!["water"], true, 3, 3, None, 4);
    add_card("elephant", CardType::Animal, vec![], 0, 1, None, vec!["grass", "forest"], true, 5, 6, None, 4);
    add_card("sloth", CardType::Animal, vec![], 0, 1, None, vec!["forest"], true, 2, 2, Some("SLOTH_SOLO_PENALTY"), 4);
    add_card("eel", CardType::Animal, vec![], 0, 1, None, vec!["water"], false, 2, 1, None, 5);
    add_card("anteater", CardType::Animal, vec![], 0, 1, None, vec!["grass"], true, 2, 2, None, 4);

    cards
}
