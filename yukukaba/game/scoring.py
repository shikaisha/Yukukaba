# yukukaba/game/scoring.py — ルートの scoring.py を再エクスポート
from scoring import *  # noqa: F401, F403
from scoring import (  # noqa: F401
    type_match, get_effective_friendly, can_place_animal,
    get_effective_point, get_effective_size,
    calculate_area_score, calculate_score,
    PENALTY_PER_UNPLACED_ANIMAL, PENALTY_PER_OPEN_AREA,
)
