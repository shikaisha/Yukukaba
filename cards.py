"""
ゆくカバくるカバ — カードデータ定義 (v0.2)
"""

AREA_CARDS = [
    {"name": "camp",    "card_type": "area",  "area_type": ["water","forest","grass"], "area_size": 6,  "area_odds": 1, "copies_in_deck": 0},
    {"name": "savanna", "card_type": "area",  "area_type": ["grass"],                  "area_size": 10, "area_odds": 1, "copies_in_deck": 3},
    {"name": "lake",    "card_type": "area",  "area_type": ["water"],                  "area_size": 6,  "area_odds": 1, "copies_in_deck": 3},
    {"name": "oasis",   "card_type": "area",  "area_type": ["grass","water","forest"], "area_size": 1,  "area_odds": 2, "copies_in_deck": 3},
    {"name": "jungle",  "card_type": "area",  "area_type": ["forest"],                 "area_size": 8,  "area_odds": 1, "copies_in_deck": 3},
    {"name": "plateau", "card_type": "area",  "area_type": ["grass","forest"],         "area_size": 7,  "area_odds": 1, "copies_in_deck": 3},
    {"name": "valley",  "card_type": "area",  "area_type": ["water","forest"],         "area_size": 2,  "area_odds": 2, "copies_in_deck": 3},
    {"name": "wetland", "card_type": "area",  "area_type": ["grass","water"],          "area_size": 5,  "area_odds": 1, "copies_in_deck": 3},
]

EXPANSION_CARDS = [
    {"name": "add_water",   "card_type": "expansion", "effect": "ADD_TYPE",       "effect_value": "water",  "copies_in_deck": 2},
    {"name": "add_grass",   "card_type": "expansion", "effect": "ADD_TYPE",       "effect_value": "grass",  "copies_in_deck": 2},
    {"name": "add_forest",  "card_type": "expansion", "effect": "ADD_TYPE",       "effect_value": "forest", "copies_in_deck": 2},
    {"name": "expansion",   "card_type": "expansion", "effect": "ADD_SIZE",       "effect_value": 2,        "copies_in_deck": 3},  # note: original card name spelling is 'expanshion'
    {"name": "food",        "card_type": "expansion", "effect": "ALL_FRIENDLY",   "effect_value": None,     "copies_in_deck": 3},
    {"name": "observation", "card_type": "expansion", "effect": "PENALTY_SHIELD", "effect_value": None,     "copies_in_deck": 3},
]

ANIMAL_CARDS = [
    {"name": "hippo",     "card_type": "animal", "required_type": ["grass","water"],  "base_friendly": False, "base_point": 5, "base_size": 4, "copies_in_deck": 4, "ability": "CONDITIONAL_FRIENDLY"},
    {"name": "crocodile", "card_type": "animal", "required_type": ["grass","water"],  "base_friendly": False, "base_point": 3, "base_size": 3, "copies_in_deck": 4, "ability": None},
    {"name": "lion",      "card_type": "animal", "required_type": ["grass"],          "base_friendly": False, "base_point": 3, "base_size": 3, "copies_in_deck": 4, "ability": "LION_SIZE_REDUCTION"},
    {"name": "giraffe",   "card_type": "animal", "required_type": ["grass"],          "base_friendly": True,  "base_point": 3, "base_size": 4, "copies_in_deck": 4, "ability": None},
    {"name": "red_panda", "card_type": "animal", "required_type": ["forest"],         "base_friendly": True,  "base_point": 1, "base_size": 2, "copies_in_deck": 4, "ability": "RED_PANDA_POINT_BOOST"},
    {"name": "frog",      "card_type": "animal", "required_type": ["grass","water"],  "base_friendly": True,  "base_point": 1, "base_size": 1, "copies_in_deck": 4, "ability": "FROG_POINT_BOOST"},
    {"name": "penguin",   "card_type": "animal", "required_type": ["water"],          "base_friendly": True,  "base_point": 1, "base_size": 1, "copies_in_deck": 5, "ability": "PENGUIN_POINT_BOOST"},
    {"name": "bear",      "card_type": "animal", "required_type": ["forest"],         "base_friendly": False, "base_point": 3, "base_size": 3, "copies_in_deck": 4, "ability": "BEAR_SOLO_BOOST"},
    {"name": "manatee",   "card_type": "animal", "required_type": ["water"],          "base_friendly": True,  "base_point": 3, "base_size": 3, "copies_in_deck": 4, "ability": None},
    {"name": "elephant",  "card_type": "animal", "required_type": ["grass","forest"], "base_friendly": True,  "base_point": 5, "base_size": 6, "copies_in_deck": 4, "ability": None},
    {"name": "sloth",     "card_type": "animal", "required_type": ["forest"],         "base_friendly": True,  "base_point": 2, "base_size": 2, "copies_in_deck": 4, "ability": "SLOTH_SOLO_PENALTY"},
    {"name": "eel",       "card_type": "animal", "required_type": ["water"],          "base_friendly": False, "base_point": 2, "base_size": 1, "copies_in_deck": 5, "ability": None},
    {"name": "anteater",  "card_type": "animal", "required_type": ["grass"],          "base_friendly": True,  "base_point": 2, "base_size": 2, "copies_in_deck": 4, "ability": None},
]

ALL_CARD_DEFS = AREA_CARDS + EXPANSION_CARDS + ANIMAL_CARDS
