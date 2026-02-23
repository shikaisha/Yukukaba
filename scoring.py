"""
ゆくカバくるカバ — アビリティ解決・得点計算
"""
from models import Card, Area, Park

PENALTY_PER_OPEN_AREA = -2
PENALTY_PER_UNPLACED_ANIMAL = -2


# ──────────────────────────────────────────────
# Effective values
# ──────────────────────────────────────────────

def get_effective_friendly(animal: Card, area: Area) -> bool:
    """エリア状態を考慮した実効フレンドリー値"""
    if area.has_food:
        return True
    if animal.ability == "CONDITIONAL_FRIENDLY":
        return "grass" in area.effective_type and "water" in area.effective_type
    return animal.base_friendly


def get_effective_size(animal: Card, area: Area, hypothetical_extra_count: int = 0) -> int:
    """
    実効サイズ。
    hypothetical_extra_count: 配置判定時に「自分自身を含めた追加分」を加算するために使う。
    """
    if animal.ability == "LION_SIZE_REDUCTION":
        lion_count = sum(1 for a in area.placed_animals if a.name == "lion")
        lion_count += hypothetical_extra_count
        return 2 if lion_count >= 2 else 3
    return animal.base_size


def get_effective_point(animal: Card, area: Area) -> int:
    """得点計算時の実効ゴキゲン度"""
    animals = area.placed_animals

    if animal.ability == "RED_PANDA_POINT_BOOST":
        count = sum(1 for a in animals if a.name == "red_panda")
        return 3 if count >= 2 else 1

    if animal.ability == "FROG_POINT_BOOST":
        if "water" in area.effective_type and "forest" in area.effective_type:
            return 2
        return 1

    if animal.ability == "PENGUIN_POINT_BOOST":
        count = sum(1 for a in animals if a.name == "penguin")
        return 2 if count >= 3 else 1

    if animal.ability == "BEAR_SOLO_BOOST":
        return 4 if len(animals) == 1 else 3

    if animal.ability == "SLOTH_SOLO_PENALTY":
        return 0 if len(animals) == 1 else 2

    return animal.base_point


# ──────────────────────────────────────────────
# 配置判定
# ──────────────────────────────────────────────

def type_match(animal: Card, area: Area) -> bool:
    """animal.required_type のいずれか1つでも area.effective_type に含まれていれば True"""
    return bool(set(animal.required_type) & set(area.effective_type))


def can_place_animal(animal: Card, area: Area) -> bool:
    """動物をこのエリアに配置可能か"""
    # 条件1: 属性一致
    if not type_match(animal, area):
        return False

    # 条件2: スペース
    # lion の場合、自分が入ることで全lion のサイズが変わる可能性がある
    if animal.ability == "LION_SIZE_REDUCTION":
        # 自分を含めた場合のlion数で全lionのサイズを再計算
        lion_count_after = sum(1 for a in area.placed_animals if a.name == "lion") + 1
        size_after = 2 if lion_count_after >= 2 else 3
        used = 0
        for a in area.placed_animals:
            if a.name == "lion":
                used += size_after  # 既存lionも新サイズ
            else:
                used += get_effective_size(a, area)
        needed = size_after
    else:
        used = sum(get_effective_size(a, area) for a in area.placed_animals)
        needed = get_effective_size(animal, area)

    if used + needed > area.effective_size:
        return False

    # 条件3: フレンドリー/ハングリー共存ルール
    new_friendly = get_effective_friendly(animal, area)

    if not new_friendly:
        # ハングリー → 同名以外が1匹でもいたら不可
        for existing in area.placed_animals:
            if existing.name != animal.name:
                return False
    else:
        # フレンドリー → 異名のハングリーがいたら不可
        for existing in area.placed_animals:
            existing_friendly = get_effective_friendly(existing, area)
            if not existing_friendly and existing.name != animal.name:
                return False

    return True


# ──────────────────────────────────────────────
# 得点計算
# ──────────────────────────────────────────────

def calculate_area_score(area: Area) -> int:
    """エリア1つの得点を計算"""
    # 加点
    point_sum = sum(get_effective_point(a, area) for a in area.placed_animals)
    score = point_sum * area.area_odds

    # ペナルティ
    used = 0
    for a in area.placed_animals:
        used += get_effective_size(a, area)
    remaining = area.effective_size - used

    if remaining > 0 and not area.has_observation:
        score += PENALTY_PER_OPEN_AREA  # -2

    return score


def calculate_score(park: Park, unplaced_animals: list[Card]) -> int:
    """プレイヤーの1ラウンドの得点を計算"""
    total = 0
    for area in park.areas:
        total += calculate_area_score(area)
    total += len(unplaced_animals) * PENALTY_PER_UNPLACED_ANIMAL
    return total
