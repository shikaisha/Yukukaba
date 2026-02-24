# Yukukaba アーキテクチャ刷新・強化 実装計画 (v2.1)

> **v2.1 での変更（v2 からの差分）:**
> - カード種数を 26 → **27**（エリア8 + 拡張6 + 動物13）に訂正  
> - 手札観測を可変長 → **固定長 MAX_HAND=9 + ゼロパディング**に変更  
> - **行動空間の再設計**（UID 0-90 → スロット番号 0-8）を Phase 2-B-1 スコープに追加  
> - Phase 2-B を **2-B-1**（観測空間再設計 + Rust 実装）と **2-B-2**（アーキ比較実験）に分割  
> - `expanshion` typo 処理を Phase 1-A に追加

---

## 1. 現状分析と批判的レビュー

### 構造的弱点

| # | 問題 | 場所 | 重大度 |
|---|------|------|--------|
| 1 | **`PPONet` が3箇所で完全重複定義**（Oracle版は `obs_dim=651`、通常版は `378` と異なるため単純削除では不可） | `train_online.py`, `train_oracle.py`, `distill.py` | 🔴 高 |
| 2 | **PPOロールアウトループが2箇所でほぼ完全重複** | `train_online.py` L144-198, `train_oracle.py` L99-217 | 🔴 高 |
| 3 | **`collect_logs.py` にデッドコード**（`collect_heuristic_logs()` が `pass` だらけ） | `collect_logs.py` L7-L58 | 🟡 中 |
| 4 | **20ファイルがルートに散在**し `from env import env` のような脆弱なインポートに依存 | 全体 | 🟡 中 |
| 5 | **`ILPAgent` の命名が misleading**（実態は DFS ソルバー呼び出し）、`models.py` は NN モデル名と衝突しやすい | `engine.py` L226 | 🟢 低 |
| 6 | **`engine.py::Game.run()` が全ラウンド一括実行**でデバッグ・可視化時のステップ単位制御が不可能 | `engine.py` L142 | 🟡 中 |
| 7 | **評価・デバッグスクリプト間に共通ユーティリティなし** | `evaluate_agents.py`, `show_ai_history.py`, `debug_worst.py` | 🟡 中 |

### 技術的弱点

| # | 問題 | 場所 | 重大度 |
|---|------|------|--------|
| 8 | **`num_envs=1`・シングルenv推論**で GPU 利用率が低い | `train_online.py` L117 | 🔴 高 |
| 9 | **観測が 378 次元フラットベクトル**（カード存在ビットマップのみで構造なし） | `env.rs` L274-320 | 🔴 高 |
| 10 | **ログ収集が Python 側 `.npz` のみ**で大規模時の CPU ボトルネックの可能性 | `collect_logs.py` | 🟡 中 |

### CNN/ResNet 提案を却下する理由

麻雀 AI「Mortal」が 2D テンソル+ResNet で成功したのは、牌に **「1萬→2萬→3萬」のような連続的隣接関係**があり、局所畳み込みが有効に機能するからである。一方、ゆくカバの 91 種カードには本質的な隣接関係がない。UID=42, 43, 44 を一緒に畳み込むことに意味はなく、重要なのは「lion が 2 頭同じエリアにいるかどうか」「hippo がいるエリアに glass と water 両方があるか」といった **離散的・組み合わせ的な関係**である。これは CNN ではなく Attention 機構が最も自然に捉えられる。

---

## 2. 移行フェーズ定義

実行順: **低リスクな整理 → 計測 → 計測結果に基づく最適化**

```
Phase 1-A → 1-B → 1-C → 2-A → 2-B-1 → 2-B-2 → 2-C(条件付き)
 (清掃)  (再構成) (Engine) (計測) (観測再設計) (比較実験) (バイナリ化)
```

---

### Phase 1-A: クリーンアップ（目安1日、低リスク）

**変更ファイル:**

| ファイル | 変更内容 |
|----------|----------|
| `collect_logs.py` | `collect_heuristic_logs()` 関数（L7-58）を削除。`collect_heuristic_logs_simple()` のみ残す |
| `engine.py` | `ILPAgent` → `SolverAgent` にリネーム |
| `train_oracle.py` | 内部の `PPONet` 定義を削除し `from train_online import PPONet` に差し替え（暫定。1-B で本整理） |
| `distill.py` | 同上 |
| `cards.py` + Rust 側カード定義 | `expanshion` という綴りは原典カード名のためリネームしない。定義箇所に `# note: original card name spelling` を付記し意図的であることを明示する |

**PPONet のパラメータ化（1-A での暫定対応）:**

```python
# train_online.py の PPONet を obs_dim パラメータ化
class PPONet(nn.Module):
    def __init__(self, obs_dim=378, output_dim=91, use_reward_head=False):
        ...
# train_oracle.py 側での使用
# from train_online import PPONet
# agent = PPONet(obs_dim=651)
```

---

### Phase 1-B: ディレクトリ再構成（目安2〜3日、中リスク）

> [!IMPORTANT]
> `legacy/` ディレクトリは作成しない。旧ファイルの参照が必要な場合は Git 履歴で対応する。
> Import shim は設置せず、全スクリプトを一括リライトの上 `pytest` 全通過を確認する。

**ターゲット構成:**

```
Yukukaba/
├── yukukaba-core/                # Rust エンジン（IF 整理のみ）
│   └── src/
├── yukukaba/                     # Python パッケージ
│   ├── __init__.py
│   ├── env/
│   │   ├── __init__.py
│   │   └── parallel_env.py       # env.py の移動・リネーム
│   ├── nn/
│   │   ├── __init__.py
│   │   ├── actor_critic.py       # ActorCriticNet（backbone差し替え可能）
│   │   ├── heads.py              # Policy head, Value head
│   │   └── backbones/            # Phase 2-B の比較実験用
│   │       ├── __init__.py
│   │       ├── mlp.py            # 既存 MLP バックボーン
│   │       ├── set_transformer.py # 候補1
│   │       ├── cross_attention.py # 候補2
│   │       └── cnn.py            # 候補3（ベースライン）
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── ppo_trainer.py        # 共通 PPO トレーナー基盤
│   │   ├── heuristic_agent.py    # heuristic_agent.py の移動
│   │   └── onnx_agent.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── dataset.py
│   └── utils/
│       ├── __init__.py
│       ├── checkpoint.py
│       └── viz.py                # 評価・デバッグ共通ユーティリティ
├── scripts/
│   ├── train/
│   │   ├── train_online.py       # thin wrapper（Trainer 呼び出しのみ）
│   │   ├── train_offline.py
│   │   ├── train_oracle.py
│   │   └── distill.py
│   ├── eval/
│   │   ├── evaluate_agents.py
│   │   ├── benchmark.py
│   │   ├── benchmark_ppo.py
│   │   ├── debug_worst.py
│   │   └── show_ai_history.py
│   └── collect_logs.py
├── tests/
│   ├── test_engine.py            # 既存テストを移動
│   ├── test_env.py               # obs shape 検証（新規）
│   └── test_dataset.py           # Phase 2-C 用（後追い追加）
└── pyproject.toml                # pip install -e . 対応
```

**`ActorCriticNet` の設計:**

```python
class ActorCriticNet(nn.Module):
    """backbone を差し替え可能にすることで Phase 2-B の比較実験に対応"""
    def __init__(self, backbone: nn.Module, obs_dim: int, action_dim: int = 91):
        # note: action_dim will change to 9 in Phase 2-B-1 (slot-based action space)
        ...
    def get_action_and_value(self, x, mask=None, action=None): ...
    def get_value(self, x): ...
```

**`PPOTrainer` の設計:**

```python
class PPOTrainer:
    """rollout 収集・GAE 計算・PPO 更新の共通実装"""
    def __init__(self, env, model: ActorCriticNet, config: PPOConfig): ...
    def collect_rollout(self) -> RolloutBuffer: ...
    def compute_advantages(self, buffer: RolloutBuffer) -> RolloutBuffer: ...
    def update(self, buffer: RolloutBuffer) -> dict[str, float]: ...
```

`train_online.py` と `train_oracle.py` は `PPOTrainer` のインスタンス化と設定差異（Oracle 観測の有無、補助タスクの有無、`obs_dim` 引数）のみを記述する thin wrapper とする。

---

### Phase 1-C: `engine.py` ステップ実行対応（目安1〜2日、中リスク）

**目的:** デバッグ・可視化・将来の Python 側環境統合のため、1意思決定ごとに制御を返すインターフェースを追加する。

```python
class Game:
    def run(self) -> list[Player]:
        """既存APIを互換維持。内部で step_iter を使用する"""
        for _ in self.step_iter():
            pass
        return sorted(self.players, key=lambda p: p.total_score, reverse=True)

    def step_iter(self):
        """ジェネレータ。各意思決定点で GameState を yield する"""
        self.setup()
        for round_num in range(1, NUM_ROUNDS + 1):
            for pick_num, state in self._round_iter(round_num):
                yield state  # 呼び出し側が decisions を注入して next() を呼ぶ
```

---

### Phase 2-A: プロファイリングと並列化（目安3〜5日、中リスク）

**ステップ1 — ボトルネック計測:**

```python
# torch.profiler で各フェーズを計測
with torch.profiler.profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
    trainer.collect_rollout()   # Rust 環境ステップ + テンソル変換
    trainer.compute_advantages()
    trainer.update()
```

計測結果を以下のマークダウンテーブルで報告する:

| フェーズ | CPU時間 | GPU時間 | 全体に占める割合 |
|----------|---------|---------|---------------|
| Rust 環境ステップ | | | |
| テンソル変換 | | | |
| GPU 推論 | | | |
| GAE 計算・PPO 更新 | | | |

**ステップ2 — Python 側並列化:**

計測でボトルネックが「環境ステップ」または「推論バッチ効率」にある場合、`torch.multiprocessing` で複数ゲームを並列実行してバッチ推論に渡す仕組みを実装する。

**ステップ3 — 判断基準:**

並列化後の SPS が**現状比 3 倍未満**の場合のみ Rust 側非同期バッチ推論の設計に着手する。その場合は**改めて Planning を提出し承認を得てから**実装する。

---

### Phase 2-B-1: 観測空間再設計 + Rust 側実装（目安4〜5日、高リスク）

**前提:** Phase 1-B で `ActorCriticNet` の backbone 差し替え機構が完成していること。

#### 観測空間の再設計

現状の 378 次元フラットベクトルに加え、`obs_version=2` フラグで切り替え可能な構造化観測を `env.rs` と `parallel_env.py` の両方に実装する。

```
【種別レベル観測】  shape: (27, C_type)   ← 27 カード種（エリア8 + 拡張6 + 動物13）
  ch 0: 自分の所持数 (normalized: 0〜5枚)
  ch 1: 左プレイヤーの公開所持数
  ch 2: 右プレイヤーの公開所持数
  ch 3-5: カードタイプ one-hot (area / animal / expansion)
  ch 6-8: エリアタイプ or 動物生息地 (water / glass / forest)
  ch 9: animal_friendly (boolean)
  ch 10: animal_size (normalized)
  ch 11: animal_base_point (normalized)

【パーク状態観測】  shape: (8, C_area)    ← 最大8エリア (camp + 7種)
  ch 0-2: 実効エリアタイプ (water / glass / forest) ※拡張適用後
  ch 3: 実効エリアサイズ (expansion 適用後)
  ch 4: 残り容量 (実効サイズ - 配置済み動物サイズ合計)
  ch 5: food 拡張の有無
  ch 6: observation 拡張の有無
  ch 7+: 配置済み動物の種別ごとの頭数

【手札観測】        shape: (MAX_HAND=9, C_instance)  ← R1の手札枚数が最大
  各カードの種別 ID (0〜26) + 属性チャネル（行動空間と直接対応）
  有効カード数未満のスロットはゼロパディング
  マスクベクトル shape: (9,) で有効スロットを示す

【コンテキスト】    shape: (14,)
  ラウンド(4) + ピック番号(9) + ドラフト方向(1)
```

> [!NOTE]
> **固定長手札観測の理由:** PyTorch のバッチ処理は固定長テンソルが前提。最大手札枚数でパディングしマスクで有効範囲を制御する。Set Transformer と Cross-Attention はマスク付き Attention で有効スロットのみ参照する。

> [!NOTE]
> **動物の条件付き能力への対応:** lion の「2頭同エリアで size 縮小」、red_panda の「2頭同エリアで point 増加」、hippo の「glass+water 両方でfriendly」等の相互作用は、パーク状態観測の「配置済み動物の種別ごとの頭数」チャネルと実効エリアタイプチャネルで表現する。

#### 行動空間の再設計

```
現状:   action ∈ {0, 1, ..., 90}  手札にない82枚分を毎回マスク
改訂案: action ∈ {0, 1, ..., 8}   手札スロット番号。無効スロットのみマスク
```

拡張カードの配置先選択が行動に含まれる場合は、フェーズ別 Discrete または MultiDiscrete として設計する。具体的な定義は Phase 2-B-1 で確定し報告すること。

**波及範囲（事前リストアップ）:**

| 変更箇所 | 内容 |
|----------|------|
| `env.rs` | `valid_actions()` の返り値をスロット番号に変更。`step()` の action 引数の解釈変更 |
| `parallel_env.py` | `action_spaces` の `Discrete(91)` → `Discrete(9)`。マスクベクトル shape 変更 |
| `ppo_trainer.py` | `actions_buffer` の shape 変更。マスク適用ロジックの更新 |
| `actor_critic.py` | `action_dim=9` に変更 |
| ONNX export | `output_names`, `dynamic_axes` の更新 |
| `onnx_agent.py` | 推論結果のスロット→UID変換処理の追加 |

旧行動空間（UID 0-90）も `action_version` フラグで切り替え可能にし、既存モデルとの比較を可能にする。

**Phase 2-B-1 完了時の報告:**

- 新観測空間の最終テンソルサイズ（各層の shape と合計次元数）
- 行動空間の最終定義
- `test_env.py` で新旧両方の obs shape・action shape が正しく生成されることの確認結果

---

### Phase 2-B-2: ネットワークアーキテクチャ比較実験（目安5〜7日、高リスク）

**前提:** Phase 2-B-1 の完了報告と承認を得ていること。

#### 4候補アーキテクチャ

| 候補 | backbone | 入力処理 | 特徴 |
|------|----------|----------|------|
| MLP | `backbones/mlp.py` | 全観測を結合してフラット化 | ベースライン（既存相当） |
| Set Transformer | `backbones/set_transformer.py` | 手札・パーク両方を集合として処理、マスク付き Attention | 順序不変、ゼロパディングに対応 |
| Cross-Attention | `backbones/cross_attention.py` | 手札 × パーク状態の相互 Attention、マスク付き | 「このカードが自分のパークに何をもたらすか」を直接計算 |
| 1D-CNN | `backbones/cnn.py` | カードをカテゴリ別ソート後 `(C, 27)` で畳み込み | ベースライン比較用 |

**実験設計:**

- 同一条件: 同じ学習ステップ数・シード・ハイパーパラメータ・対戦相手（ヒューリスティック AI）
- `obs_version=1`（旧フォーマット）と `obs_version=2`（新フォーマット）も MLP で比較し、観測空間再設計の効果を単独確認する

**報告フォーマット:**

| Backbone | obs_version | vs Heuristic 勝率 | 平均スコア | 学習時間 |
|----------|-------------|-------------------|------------|----------|
| MLP | v1 (378d flat) | | | |
| MLP | v2 (structured) | | | |
| Set Transformer | v2 | | | |
| Cross-Attention | v2 | | | |
| 1D-CNN | v2 | | | |

---

### Phase 2-C: Rust バイナリパッキング（条件付き、目安3〜4日）

> [!IMPORTANT]
> **着手条件:** Phase 2-A のプロファイリング結果で、模倣学習のデータロード（`.npz` パース + テンソル変換）が学習全体の **20% 以上**を占めることが確認された場合のみ着手する。

**実装方針（条件達成時）:**

- **Rust side** — `yukukaba-core/src/dataset.rs` (NEW): `StepRecord` を `bincode` でシリアライズしてディスクに書き込む。ファイル先頭にマジックバイト + バージョン番号を付与。エンディアンはリトルエンディアンに明示固定。
- **Python side** — `yukukaba/data/dataset.py`: `numpy.memmap` でゼロコピー読み込みする `BinaryStepDataset`

---

## 3. リスクと回避策

| リスク | フェーズ | 詳細 | 回避策 |
|--------|---------|------|--------|
| **インポートパス一斉変更** | 1-B | 全スクリプトが壊れる | shim なしで一括リライト。`pip install -e .` 後に `pytest` 全通過を確認 |
| **PPONet 統合時の次元差異** | 1-A | Oracle の `obs_dim=651` vs 通常の `378` | `ActorCriticNet(backbone, obs_dim=...)` で吸収。backbone の入力層が `obs_dim` を受け取る設計に |
| **観測空間の互換性破壊** | 2-B-1 | 既存 `.pt`/`.onnx` が無効化 | `obs_version` フラグで旧フォーマット互換維持。比較実験完了後にサポート削除を判断 |
| **Rust side 変更の波及** | 2-B-1 | `env.rs` 変更が PyO3 バインディング経由で Python 全体に影響 | `get_player_observation()`（旧）と `get_player_observation_structured()`（新）を並行公開し、`obs_version` で呼び分ける |
| **行動空間変更の波及** | 2-B-1 | `action_dim` 変更が Rust 環境・PPO・マスク処理・ONNX に波及 | 影響範囲を事前リストアップ（Phase 2-B-1 参照）。旧行動空間も `action_version` フラグで切り替え可能にする |
| **バイナリフォーマット互換性** | 2-C | `bincode` バージョン変更でデシリアライズ不能 | ファイルヘッダにマジックバイト + バージョン番号を付与 |

---

## 4. ガントチャート

```mermaid
gantt
    title Yukukaba 移行ロードマップ (v2.1)
    dateFormat  YYYY-MM-DD
    section Phase 1 (構造整理)
    1-A クリーンアップ              :p1a, 2026-02-25, 1d
    1-B ディレクトリ再構成          :p1b, after p1a, 3d
    1-C engine.py ステップ実行      :p1c, after p1b, 2d
    section Phase 2 (技術強化)
    2-A プロファイリング・並列化     :p2a, after p1c, 5d
    2-B-1 観測空間再設計+Rust実装   :p2b1, after p2a, 5d
    2-B-2 アーキテクチャ比較実験    :p2b2, after p2b1, 7d
    2-C バイナリパッキング(条件付き) :p2c, after p2b2, 4d
```

---

## 5. 検証計画

### Phase 1 完了時

```powershell
cd c:\Users\T0544390\Desktop\Yukukaba
pip install -e .
python -m pytest tests/ -v
# scripts/train/train_online.py が正常に起動し数ステップ回ることを確認
# scripts/eval/evaluate_agents.py がヒューリスティック vs ランダムの対戦を完走することを確認
```

### Phase 2-A 完了時

プロファイリング結果をマークダウンテーブルで報告。並列化前後の SPS 比較を含める。

### Phase 2-B-1 完了時

新観測空間の最終テンソルサイズ・行動空間の最終定義・`test_env.py` の確認結果を報告。**承認を得てから** Phase 2-B-2 に着手する。

### Phase 2-B-2 完了時

5行比較テーブル（backbone × obs_version × 勝率 × スコア × 学習時間）を報告。本採用アーキテクチャを決定し承認を得てから次フェーズへ進む。
