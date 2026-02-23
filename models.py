"""
ゆくカバくるカバ — データモデル定義
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import copy


# ──────────────────────────────────────────────
# Card
# ──────────────────────────────────────────────
@dataclass
class Card:
    """カード1枚を表す。card_def (辞書) から生成する。"""
    name: str
    card_type: str  # "area" | "expansion" | "animal"
    # area fields
    area_type: list[str] = field(default_factory=list)
    area_size: int = 0
    area_odds: int = 1
    # expansion fields
    effect: Optional[str] = None
    effect_value: object = None
    # animal fields
    required_type: list[str] = field(default_factory=list)
    base_friendly: bool = True
    base_point: int = 0
    base_size: int = 0
    ability: Optional[str] = None
    # unique id (ゲーム内でカードを区別するため)
    uid: int = 0

    @classmethod
    def from_def(cls, card_def: dict, uid: int) -> Card:
        return cls(
            name=card_def["name"],
            card_type=card_def["card_type"],
            area_type=list(card_def.get("area_type", [])),
            area_size=card_def.get("area_size", 0),
            area_odds=card_def.get("area_odds", 1),
            effect=card_def.get("effect"),
            effect_value=card_def.get("effect_value"),
            required_type=list(card_def.get("required_type", [])),
            base_friendly=card_def.get("base_friendly", True),
            base_point=card_def.get("base_point", 0),
            base_size=card_def.get("base_size", 0),
            ability=card_def.get("ability"),
            uid=uid,
        )

    def __repr__(self):
        return f"Card({self.name}#{self.uid})"


# ──────────────────────────────────────────────
# Area (配置済みエリア)
# ──────────────────────────────────────────────
@dataclass
class Area:
    """park 上のエリア1つ。元カード + 拡張適用後の実効値を保持する。"""
    card: Card
    effective_type: list[str] = field(default_factory=list)
    effective_size: int = 0
    has_food: bool = False
    has_observation: bool = False
    expansions: list[Card] = field(default_factory=list)
    placed_animals: list[Card] = field(default_factory=list)

    def __post_init__(self):
        if not self.effective_type:
            self.effective_type = list(self.card.area_type)
        if self.effective_size == 0:
            self.effective_size = self.card.area_size

    @property
    def area_odds(self) -> int:
        return self.card.area_odds

    @property
    def name(self) -> str:
        return self.card.name

    def attach_expansion(self, exp_card: Card):
        """拡張カードを付帯する。不可逆。"""
        self.expansions.append(exp_card)
        if exp_card.effect == "ADD_TYPE":
            if exp_card.effect_value not in self.effective_type:
                self.effective_type.append(exp_card.effect_value)
        elif exp_card.effect == "ADD_SIZE":
            self.effective_size += exp_card.effect_value
        elif exp_card.effect == "ALL_FRIENDLY":
            self.has_food = True
        elif exp_card.effect == "PENALTY_SHIELD":
            self.has_observation = True

    def __repr__(self):
        return f"Area({self.name}, type={self.effective_type}, size={self.effective_size})"


# ──────────────────────────────────────────────
# Park
# ──────────────────────────────────────────────
@dataclass
class Park:
    areas: list[Area] = field(default_factory=list)

    def add_area(self, area: Area):
        self.areas.append(area)


# ──────────────────────────────────────────────
# Player
# ──────────────────────────────────────────────
@dataclass
class Player:
    player_id: int
    park: Park = field(default_factory=Park)
    animal_pool: list[Card] = field(default_factory=list)
    unplaced_animals: list[Card] = field(default_factory=list)
    staged_cards: list[Card] = field(default_factory=list)
    total_score: int = 0

    def __repr__(self):
        return f"Player({self.player_id}, score={self.total_score})"
