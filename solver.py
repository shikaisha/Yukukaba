"""
ゆくカバくるカバ — 配置ソルバー (ILP)
動物カードのエリアへの配置を整数計画法で最適化する。
"""
from pulp import (
    LpProblem, LpMaximize, LpVariable, LpBinary, LpInteger,
    lpSum, PULP_CBC_CMD, value,
)
from models import Card, Area, Player
from scoring import (
    type_match, get_effective_friendly,
    PENALTY_PER_OPEN_AREA, PENALTY_PER_UNPLACED_ANIMAL,
)


def solve_placement(player: Player) -> list[Card]:
    """
    player.park.areas と player.animal_pool を読み取り、
    最適配置を area.placed_animals に書き込む。
    配置できなかった動物のリストを返す。
    """
    areas = player.park.areas
    animals = player.animal_pool
    num_areas = len(areas)
    num_animals = len(animals)

    if num_animals == 0:
        return []

    # ──────────────────────────────────────────
    # 変数定義
    # ──────────────────────────────────────────

    prob = LpProblem("YukukabaPlacement", LpMaximize)

    # x[i][j] = 1 なら animal i を area j に配置
    x = [
        [LpVariable(f"x_{i}_{j}", cat=LpBinary) for j in range(num_areas)]
        for i in range(num_animals)
    ]

    # y[j] = 1 ならエリア j に空きスペースがある (ペナルティ対象)
    y = [LpVariable(f"y_{j}", cat=LpBinary) for j in range(num_areas)]

    # u[i] = 1 なら animal i は未配置 (ペナルティ対象)
    u = [LpVariable(f"u_{i}", cat=LpBinary) for i in range(num_animals)]

    # ──────────────────────────────────────────
    # 事前計算: 配置可能性マトリクス
    # ──────────────────────────────────────────

    # type_ok[i][j]: 属性が合うか
    type_ok = [
        [type_match(animals[i], areas[j]) for j in range(num_areas)]
        for i in range(num_animals)
    ]

    # ──────────────────────────────────────────
    # 制約
    # ──────────────────────────────────────────

    # 制約1: 各動物は最大1つのエリアに配置、または未配置
    for i in range(num_animals):
        prob += lpSum(x[i][j] for j in range(num_areas)) + u[i] == 1

    # 制約2: 属性が合わないエリアには配置不可
    for i in range(num_animals):
        for j in range(num_areas):
            if not type_ok[i][j]:
                prob += x[i][j] == 0

    # 制約3: スペース制約
    # lion のサイズ変動を扱うため、lion 用の補助変数を導入
    for j in range(num_areas):
        area = areas[j]

        # このエリアに入る lion の数
        lion_indices = [i for i in range(num_animals) if animals[i].name == "lion"]
        non_lion_indices = [i for i in range(num_animals) if animals[i].name != "lion"]

        lion_count_j = lpSum(x[i][j] for i in lion_indices)

        if lion_indices:
            # lion が 2 頭以上かどうかの二値変数
            # z_j = 1 なら lion >= 2 (サイズ2), z_j = 0 なら lion < 2 (サイズ3)
            z = LpVariable(f"z_lion_{j}", cat=LpBinary)
            M = len(lion_indices)  # big-M

            # z=1 → lion_count >= 2
            prob += lion_count_j >= 2 * z
            # z=0 → lion_count <= 1
            prob += lion_count_j <= 1 + M * z

            # lion のスペース: z=1 なら 2×count, z=0 なら 3×count
            # = 3×count - 1×count×z = 3×count - count×z
            # 線形化: lion_space = 3×lion_count - lion_count_when_reduced
            # lion_count_when_reduced = lion_count × z (線形化が必要)
            # w_j = lion_count × z を補助変数で表現
            w = LpVariable(f"w_lion_{j}", lowBound=0, upBound=M, cat=LpInteger)
            prob += w <= M * z
            prob += w <= lion_count_j
            prob += w >= lion_count_j - M * (1 - z)

            lion_space = 3 * lion_count_j - w
            non_lion_space = lpSum(animals[i].base_size * x[i][j] for i in non_lion_indices)
            total_used = lion_space + non_lion_space
        else:
            total_used = lpSum(animals[i].base_size * x[i][j] for i in range(num_animals))

        prob += total_used <= area.effective_size

        # y[j] の制約: 空きがあるかどうか
        # total_used < effective_size → y[j] = 1
        # total_used == effective_size → y[j] = 0 でも 1 でもいい(最適化で 0 を選ぶ)
        big_M_size = area.effective_size + 1
        prob += area.effective_size - total_used <= big_M_size * y[j]
        prob += area.effective_size - total_used >= 0  # 念のため

    # 制約4: フレンドリー/ハングリー共存ルール
    # 同一エリアに異名のハングリー動物が共存してはならない
    # ハングリーグループ: 同名のハングリー動物をまとめる
    for j in range(num_areas):
        area = areas[j]

        # 各動物の実効フレンドリー値
        friendly_flags = [get_effective_friendly(animals[i], area) for i in range(num_animals)]

        # ハングリー動物を名前でグループ化
        hungry_names = set()
        for i in range(num_animals):
            if not friendly_flags[i]:
                hungry_names.add(animals[i].name)

        if len(hungry_names) <= 1:
            # ハングリーが0種 or 1種 → 追加制約不要（1種なら他のハングリーは存在しない）
            # ただしフレンドリーとの共存制約は必要
            if len(hungry_names) == 1:
                hname = list(hungry_names)[0]
                hungry_is = [i for i in range(num_animals) if animals[i].name == hname and not friendly_flags[i]]
                friendly_is = [i for i in range(num_animals) if friendly_flags[i]]

                # ハングリーがいるなら、フレンドリーは入れない
                # Σ x[hungry][j] >= 1 → Σ x[friendly][j] = 0
                # 線形化: Σ x[friendly][j] <= num_friendly × (1 - b), b=1 if any hungry present
                if hungry_is and friendly_is:
                    b = LpVariable(f"b_hungry_{j}_{hname}", cat=LpBinary)
                    prob += lpSum(x[i][j] for i in hungry_is) <= len(hungry_is) * b
                    prob += lpSum(x[i][j] for i in hungry_is) >= b
                    prob += lpSum(x[i][j] for i in friendly_is) <= len(friendly_is) * (1 - b)
        else:
            # 複数種のハングリー → 最大1種しかエリアに入れない
            # 各ハングリー種に二値変数を割り当て、最大1つだけ ON
            group_vars = {}
            for hname in hungry_names:
                h_is = [i for i in range(num_animals) if animals[i].name == hname and not friendly_flags[i]]
                g = LpVariable(f"g_{j}_{hname}", cat=LpBinary)
                group_vars[hname] = (g, h_is)
                # g=1 ↔ この種が1匹以上いる
                prob += lpSum(x[i][j] for i in h_is) <= len(h_is) * g
                prob += lpSum(x[i][j] for i in h_is) >= g

            # 最大1種
            prob += lpSum(g for g, _ in group_vars.values()) <= 1

            # ハングリーがいるならフレンドリーは入れない
            friendly_is = [i for i in range(num_animals) if friendly_flags[i]]
            if friendly_is:
                any_hungry = lpSum(g for g, _ in group_vars.values())
                prob += lpSum(x[i][j] for i in friendly_is) <= len(friendly_is) * (1 - any_hungry)

    # ──────────────────────────────────────────
    # 目的関数: ポイント最大化（アビリティの非線形効果も線形化）
    # ──────────────────────────────────────────

    obj_terms = []

    for j in range(num_areas):
        area = areas[j]
        odds = area.area_odds

        for i in range(num_animals):
            animal = animals[i]
            base_pt = animal.base_point

            # デフォルトの得点寄与
            # ほとんどの動物: base_point × odds × x[i][j]
            if animal.ability is None or animal.ability == "CONDITIONAL_FRIENDLY":
                obj_terms.append(base_pt * odds * x[i][j])

            elif animal.ability == "LION_SIZE_REDUCTION":
                # lion のポイントは常に 3
                obj_terms.append(3 * odds * x[i][j])

            elif animal.ability == "RED_PANDA_POINT_BOOST":
                # 2頭以上で 3pt, それ以外 1pt → 線形近似では困難なのでボーナス変数を使う
                # エリア j の red_panda 数 >= 2 なら各 red_panda に +2pt ボーナス
                obj_terms.append(1 * odds * x[i][j])  # base 1pt

            elif animal.ability == "PENGUIN_POINT_BOOST":
                obj_terms.append(1 * odds * x[i][j])  # base 1pt

            elif animal.ability == "FROG_POINT_BOOST":
                if "water" in area.effective_type and "forest" in area.effective_type:
                    obj_terms.append(2 * odds * x[i][j])
                else:
                    obj_terms.append(1 * odds * x[i][j])

            elif animal.ability == "BEAR_SOLO_BOOST":
                # bear 1頭のみ → 4pt, それ以外 → 3pt
                obj_terms.append(3 * odds * x[i][j])  # base 3pt

            elif animal.ability == "SLOTH_SOLO_PENALTY":
                # 1頭のみ → 0pt, それ以外 → 2pt
                obj_terms.append(2 * odds * x[i][j])  # base 2pt (保守的)

        # ── red_panda ボーナス (エリア j) ──
        rp_indices = [i for i in range(num_animals) if animals[i].ability == "RED_PANDA_POINT_BOOST"]
        if rp_indices:
            rp_count_j = lpSum(x[i][j] for i in rp_indices)
            rp_bonus = LpVariable(f"rp_bonus_{j}", cat=LpBinary)
            # rp_bonus=1 ↔ rp_count >= 2
            prob += rp_count_j >= 2 * rp_bonus
            prob += rp_count_j <= 1 + len(rp_indices) * rp_bonus
            # ボーナス: +2pt × rp_count × rp_bonus → 線形化
            rp_w = LpVariable(f"rp_w_{j}", lowBound=0, upBound=len(rp_indices), cat=LpInteger)
            prob += rp_w <= len(rp_indices) * rp_bonus
            prob += rp_w <= rp_count_j
            prob += rp_w >= rp_count_j - len(rp_indices) * (1 - rp_bonus)
            obj_terms.append(2 * odds * rp_w)

        # ── penguin ボーナス (エリア j) ──
        pg_indices = [i for i in range(num_animals) if animals[i].ability == "PENGUIN_POINT_BOOST"]
        if pg_indices:
            pg_count_j = lpSum(x[i][j] for i in pg_indices)
            pg_bonus = LpVariable(f"pg_bonus_{j}", cat=LpBinary)
            prob += pg_count_j >= 3 * pg_bonus
            prob += pg_count_j <= 2 + len(pg_indices) * pg_bonus
            pg_w = LpVariable(f"pg_w_{j}", lowBound=0, upBound=len(pg_indices), cat=LpInteger)
            prob += pg_w <= len(pg_indices) * pg_bonus
            prob += pg_w <= pg_count_j
            prob += pg_w >= pg_count_j - len(pg_indices) * (1 - pg_bonus)
            obj_terms.append(1 * odds * pg_w)

        # ── bear ソロボーナス (エリア j) ──
        bear_indices = [i for i in range(num_animals) if animals[i].ability == "BEAR_SOLO_BOOST"]
        if bear_indices:
            # エリア内の総動物数が1 かつ それが bear → +1pt
            # 総動物数
            total_in_j = lpSum(x[i][j] for i in range(num_animals))
            bear_in_j = lpSum(x[i][j] for i in bear_indices)
            # solo_bear_j = 1 ↔ total == 1 かつ bear == 1
            solo_bear = LpVariable(f"solo_bear_{j}", cat=LpBinary)
            # total_in_j == 1 → total_in_j <= 1 かつ bear_in_j >= 1
            prob += bear_in_j >= solo_bear
            prob += total_in_j <= 1 + (num_animals) * (1 - solo_bear)
            prob += total_in_j >= solo_bear
            obj_terms.append(1 * odds * solo_bear)

        # ── sloth ソロペナルティ (エリア j) ──
        sloth_indices = [i for i in range(num_animals) if animals[i].ability == "SLOTH_SOLO_PENALTY"]
        if sloth_indices:
            total_in_j = lpSum(x[i][j] for i in range(num_animals))
            sloth_in_j = lpSum(x[i][j] for i in sloth_indices)
            solo_sloth = LpVariable(f"solo_sloth_{j}", cat=LpBinary)
            prob += sloth_in_j >= solo_sloth
            prob += total_in_j <= 1 + (num_animals) * (1 - solo_sloth)
            prob += total_in_j >= solo_sloth
            # sloth がソロなら -2pt (base 2pt を 0pt にする)
            obj_terms.append(-2 * odds * solo_sloth)

    # ペナルティ項
    for j in range(num_areas):
        area = areas[j]
        if not area.has_observation:
            obj_terms.append(PENALTY_PER_OPEN_AREA * y[j])  # -2 × y[j]

    for i in range(num_animals):
        obj_terms.append(PENALTY_PER_UNPLACED_ANIMAL * u[i])  # -2 × u[i]

    prob += lpSum(obj_terms)

    # ──────────────────────────────────────────
    # 求解
    # ──────────────────────────────────────────

    solver = PULP_CBC_CMD(msg=0, timeLimit=5)

    prob.solve(solver)

    # ──────────────────────────────────────────
    # 結果を反映
    # ──────────────────────────────────────────

    unplaced = []
    for area in areas:
        area.placed_animals = []

    for i in range(num_animals):
        placed = False
        for j in range(num_areas):
            if value(x[i][j]) is not None and value(x[i][j]) > 0.5:
                areas[j].placed_animals.append(animals[i])
                placed = True
                break
        if not placed:
            unplaced.append(animals[i])

    return unplaced
