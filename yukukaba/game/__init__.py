"""
yukukaba/game — ゲームロジックの Python パッケージ

engine, models, scoring, solver, cards を外部からインポートできるようにする。
「eager import」は不要な依存関係を引き起こすため、各モジュールは必要時にインポートする。
"""
# モジュールは必要なときに直接インポートする：
# from yukukaba.game.engine import Game, RandomAgent
# from yukukaba.game.models import Card, Area, Park, Player
# from yukukaba.game.scoring import calculate_score
# from yukukaba.game.solver import solve_placement
# from yukukaba.game.cards import ALL_CARD_DEFS
