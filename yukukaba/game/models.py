# yukukaba/game/models.py — ルートの models.py を再エクスポート
# Phase 1-B では移動ではなく参照でインポートパスを提供する。
# ルートの Python パスが通っている間はこれで動作する。
# Phase 2 以降でルートからの削除を検討する。
from models import *  # noqa: F401, F403
from models import Card, Area, Park, Player  # noqa: F401
