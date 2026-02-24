# Yukukaba 開発ガイド (DEVELOPMENT.md)

> **目的:** 職場PC・環境制約がある状況でも「次に何をすれば良いか」が一目でわかるように、現在の状態・残タスク・コマンド集をすべてここに記録する。

---

## 目次

1. [現在の状態](#1-現在の状態)
2. [依存パッケージのセットアップ](#2-依存パッケージのセットアップ)
3. [フェーズ別残タスク](#3-フェーズ別残タスク)
4. [既知の問題と迂回策](#4-既知の問題と迂回策)
5. [よく使うコマンド集](#5-よく使うコマンド集)
6. [ディレクトリ構成](#6-ディレクトリ構成)
7. [Git ワークフロー](#7-git-ワークフロー)

---

## 1. 現在の状態

### 完了済みフェーズ

| フェーズ | 内容 | 状態 |
|---------|------|------|
| **Phase 1-A** | クリーンアップ（デッドコード削除・リネーム・PPONet統合） | ✅ 完了 |
| **Phase 1-B** | ディレクトリ再構成・パッケージ化 | 🔶 ほぼ完了（テスト未通過） |

### Phase 1-B の現状詳細

新しいパッケージ構造（`yukukaba/`）は作成済みだが、以下の理由でテストが通っていない。

#### ブロッカー1: `yukukaba_core` が未ビルド（Rust）
- `yukukaba_core` は PyO3 で書かれた Rust 拡張モジュール
- `maturin develop --release` でビルドできるが、**rustc が PATH に必要**
- 職場PCで `rustup` が制限されている場合は「GPU 転送先 PC（Colab/Linux）でビルド」が代替

#### ブロッカー2: `pulp` が未インストール
- `solver.py` が `pulp`（整数計画法ライブラリ）に依存している
- `pip install pulp` で解決できる

#### テスト状況（手動確認用）
```powershell
# 1. 依存インストール
pip install pulp

# 2. Rust ビルド（rustc が使える環境で）
cd yukukaba-core
maturin develop --release
cd ..

# 3. テスト実行
python -m pytest tests/ -v
```

期待されるテスト結果:
- `tests/test_engine.py` — 約 20 ケース全通過
- `tests/test_env.py`   — 約 6 ケース全通過

---

## 2. 依存パッケージのセットアップ

### Python 依存関係

```powershell
# 基本 Python パッケージ
pip install torch numpy pettingzoo gymnasium onnxruntime
pip install pulp          # solver.py 用（整数計画法）
pip install maturin       # Rust ビルド用
pip install pytest        # テスト用
pip install -e .          # yukukaba パッケージを editable install
```

### Rust コンパイラ（要管理者またはユーザーインストール）

```powershell
# https://rustup.rs からインストーラーをダウンロードして実行
# または
winget install Rustlang.Rustup
```

### `yukukaba_core` ビルド

```powershell
cd yukukaba-core
maturin develop --release
cd ..
```

ビルドに成功すると `yukukaba_core.pyd` が Python の site-packages に入る。

---

## 3. フェーズ別残タスク

### Phase 1-B 残作業（テスト通過確認）

- [ ] `pip install pulp` を実行
- [ ] `maturin develop --release` を実行（rustc 必要）
- [ ] `python -m pytest tests/ -v` を実行して全テスト通過を確認
- [ ] `python scripts/train/train_online.py --total-timesteps 1000` でスモークテスト
- [ ] `python scripts/eval/evaluate_agents.py --num-games 5` でスモークテスト

### Phase 1-C: `engine.py` ステップ実行対応（未着手）

**目的:** `Game.run()` を全ラウンド一括実行から、1意思決定ごとに `yield` するジェネレータ形式に変更。

**変更ファイル:** `engine.py`

**設計:**

```python
class Game:
    def run(self) -> list[Player]:
        """既存 API を互換維持。内部で step_iter() を使用する。"""
        for _ in self.step_iter():
            pass
        return sorted(self.players, key=lambda p: p.total_score, reverse=True)

    def step_iter(self):
        """1意思決定ごとに GameState を yield するジェネレータ。"""
        self.setup()
        for round_num in range(1, NUM_ROUNDS + 1):
            for pick_num, state in self._round_iter(round_num):
                yield state

    def _round_iter(self, round_num):
        ...
```

**完了条件:**
- `test_engine.py::TestFullGame::test_random_game_runs` が通過する
- `for state in game.step_iter()` でゲームが正常完了する

---

### Phase 2-A: プロファイリングと並列化（Phase 1-C 完了後）

**目的:** 現在の PPO ループのボトルネックを計測し、必要なら並列化する。

**Step 1 — プロファイリング実行:**

```python
# scripts/train/train_online.py に以下を追加（一時的）
import torch.profiler
with torch.profiler.profile(
    activities=[
        torch.profiler.ProfilerActivity.CPU,
        torch.profiler.ProfilerActivity.CUDA,
    ]
) as prof:
    trainer.collect_rollout(obs_dict, done)
    trainer.compute_advantages(buffer, obs_dict, done)
    trainer.update(buffer, adv, ret, minibatch_size=192)
print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=15))
```

**報告フォーマット（計測後に記録）:**

| フェーズ | CPU時間 | GPU時間 | 全体に占める割合 |
|----------|---------|---------|---------------|
| Rust 環境ステップ | TODO | - | TODO% |
| テンソル変換 | TODO | - | TODO% |
| GPU 推論 | TODO | TODO | TODO% |
| GAE 計算・PPO 更新 | TODO | TODO | TODO% |

**Step 2 — 判断基準:**
- 「環境ステップ」または「テンソル変換」が全体の > 50% → Python 並列化
- 「GPU 推論」が < 60% GPU 利用率 → バッチサイズ拡大（`num_steps` 増加）
- 並列化後 SPS が現状比 3倍未満 → Rust 側非同期 I/O の Planning を再提出

---

### Phase 2-B-1: 観測空間再設計 + Rust 実装（Phase 2-A 後）

**目的:** 観測を多層構造化テンソルに変更し、行動空間をスロット番号化する。

**変更ファイル:**
- `yukukaba-core/src/env.rs` — `get_player_observation_structured()` を新規追加
- `yukukaba/env/parallel_env.py` — `obs_version` フラグ対応
- `yukukaba/nn/actor_critic.py` — `action_dim` を 9 に変更（`action_version` フラグ）

**新観測空間 (obs_version=2):**

```
種別レベル観測:  (27, 12)  ← 27種の各カードについて12チャネル
パーク状態観測:  (8, 21)   ← 8エリアについて21チャネル
手札観測:        (9, 12)   ← MAX_HAND=9、ゼロパディング
手札マスク:      (9,)      ← 有効スロット
コンテキスト:    (14,)     ← ラウンド・ピック・ドラフト方向
```

**行動空間 (action_version=2):**
```
action ∈ {0..8}   ← 手札スロット番号（有効スロット外はマスク）
```

**完了時の報告:**
1. 新観測空間の最終 shape と合計次元数を記録
2. 行動空間の最終定義を記録
3. `python -m pytest tests/test_env.py -v` で新旧両フォーマット通過

---

### Phase 2-B-2: 4候補アーキテクチャ比較実験（Phase 2-B-1 後）

**目的:** MLP / Set Transformer / Cross-Attention / 1D-CNN を同一条件で学習し勝率比較。

**実装ファイル:**

| ファイル | 状態 |
|---------|------|
| `yukukaba/nn/backbones/mlp.py` | ✅ 作成済み |
| `yukukaba/nn/backbones/set_transformer.py` | ❌ 未作成 |
| `yukukaba/nn/backbones/cross_attention.py` | ❌ 未作成 |
| `yukukaba/nn/backbones/cnn.py` | ❌ 未作成 |

**実験条件:**
- 同一学習ステップ数・シード・ハイパーパラメータ
- 対戦相手: Heuristic AI（Rust DFS）
- 評価指標: 勝率・平均スコア・学習時間

**報告テーブル（実験後に更新）:**

| Backbone | obs_version | Heuristic勝率 | 平均スコア | 学習時間 |
|----------|-------------|--------------|----------|---------|
| MLP | v1 (378d flat) | - | - | - |
| MLP | v2 (structured) | - | - | - |
| Set Transformer | v2 | - | - | - |
| Cross-Attention | v2 | - | - | - |
| 1D-CNN | v2 | - | - | - |

---

### Phase 2-C: Rust バイナリパッキング（条件付き）

**着手条件:** Phase 2-A プロファイリングで `.npz` データロードが学習の **20% 以上**を占める場合のみ着手する。

**実装方針（条件達成時）:**
- `yukukaba-core/src/dataset.rs` (NEW): `bincode` + マジックバイト + リトルエンディアン
- `yukukaba/data/dataset.py`: `BinaryStepDataset` (numpy memmap)

---

## 4. 既知の問題と迂回策

### 問題1: 職場PCで `rustc` がインストールできない

**症状:** `maturin develop` が失敗する

**迂回策 A — Google Colab でビルドしてコピー:**
1. Colab で `!pip install maturin` して `!maturin build --release`
2. 生成された `.whl` ファイルをダウンロードして `pip install *.whl`

**迂回策 B — テストを条件付きスキップ:**
```python
# tests/ 冒頭に追加
import importlib, pytest
yukukaba_core = importlib.util.find_spec("yukukaba_core")
pytest.importorskip("yukukaba_core") if not yukukaba_core else None
```
→ `yukukaba_core` なしでも `test_engine.py` は通過する（pure Python テスト）

### 問題2: `pulp` が職場PCにインストールできない

**症状:** `solver.py` のインポートが失敗する

**迂回策 A — pip インストール（一般的に許可される）:**
```powershell
pip install pulp --user
```

**迂回策 B — solver.py の遅延インポート（既に実施済みのはず）:**
`solver.py` の `pulp` インポートはトップレベルにあるので、`yukukaba/game/solver.py` の `from solver import *` が失敗する。
`test_engine.py` では `solve_placement` は直接テストされていないため、solver のインポートを lazy 化すれば回避可能。

### 問題3: PowerShell で `&&` が使えない

**症状:** `command1 && command2` が構文エラー

**迂回策:** セミコロン区切りまたはスクリプト化
```powershell
pip install -e .; python -m pytest tests/ -v
```

### 問題4: `git config user.name/email` が未設定

**症状:** `git commit` が失敗する

**解決策:**
```powershell
git config --global user.name "Your Name"
git config --global user.email "your@email.com"
```

---

## 5. よく使うコマンド集

### 初回セットアップ

```powershell
# リポジトリのクローン（初回）
git clone https://github.com/shikaisha/Yukukaba.git
cd Yukukaba

# Python 依存関係インストール
pip install torch numpy pettingzoo gymnasium onnxruntime pulp pytest maturin
pip install -e .

# Rust ビルド（rustc が使える環境のみ）
cd yukukaba-core
maturin develop --release
cd ..
```

### テスト実行

```powershell
# 全テスト
python -m pytest tests/ -v

# エンジンテストのみ（Rust 不要）
python -m pytest tests/test_engine.py -v

# 環境テストのみ（Rust 必要）
python -m pytest tests/test_env.py -v
```

### 学習スクリプト

```powershell
# PPO 通常学習（10M ステップ）
python scripts/train/train_online.py --total-timesteps 10000000

# Oracle PPO 学習
python scripts/train/train_oracle.py --total-timesteps 5000000

# 行動クローニング（事前にログ収集が必要）
python scripts/collect_logs.py --num-games 1000
python scripts/train/train_offline.py --data logs.npz

# 知識蒸留（Oracle → Student）
python scripts/train/distill.py --teacher oracle_model.pt
```

### 評価スクリプト

```powershell
# PPO vs Heuristic 評価（1000ゲーム）
python scripts/eval/evaluate_agents.py --model ppo_actor.onnx --num-games 1000

# ベースライン計測
python scripts/eval/benchmark.py

# PPO ベンチマーク
python scripts/eval/benchmark_ppo.py --num-games 50

# AI の手順を表示
python scripts/eval/show_ai_history.py --num-games 1

# ワーストケース分析
python scripts/eval/debug_worst.py --num-games 5
```

### Git 操作

```powershell
# 現在の変更を確認
git status
git diff

# ステージングとコミット
git add -A
git commit -m "feat: Phase 1-B directory restructuring"

# プッシュ
git push origin main

# 新しいフィーチャーブランチ
git checkout -b feature/phase-2a-profiling
```

---

## 6. ディレクトリ構成

```
Yukukaba/
├── .gitignore
├── DEVELOPMENT.md           ← このファイル
├── pyproject.toml           ← pip install -e . 用
├── yukukaba-core/           ← Rust エンジン（PyO3）
│   ├── Cargo.toml
│   └── src/
│       ├── lib.rs
│       ├── bindings.rs      ← PyO3 バインディング
│       ├── env.rs           ← YukukabaEnv（観測・ステップ）
│       ├── models.rs
│       ├── cards.rs         ← カード定義
│       ├── scoring.rs
│       ├── heuristic.rs
│       └── solver.rs
│
├── yukukaba/                ← Python パッケージ（NEW）
│   ├── __init__.py
│   ├── env/
│   │   ├── __init__.py
│   │   └── parallel_env.py  ← PettingZoo 環境ラッパー
│   ├── nn/
│   │   ├── __init__.py
│   │   ├── actor_critic.py  ← ActorCriticNet（backbone 差し替え可能）
│   │   ├── heads.py         ← Policy / Value ヘッド
│   │   └── backbones/
│   │       ├── __init__.py
│   │       ├── mlp.py       ← ✅ 実装済み
│   │       ├── set_transformer.py  ← ❌ Phase 2-B-2 で実装
│   │       ├── cross_attention.py  ← ❌ Phase 2-B-2 で実装
│   │       └── cnn.py              ← ❌ Phase 2-B-2 で実装
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── ppo_trainer.py   ← PPOTrainer（共通ループ）
│   │   ├── heuristic_agent.py
│   │   └── onnx_agent.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── dataset.py       ← NPZStepDataset
│   ├── game/                ← Python ゲームロジック再エクスポート
│   │   ├── __init__.py
│   │   ├── engine.py        ← re-export from root engine.py
│   │   ├── models.py        ← re-export from root models.py
│   │   ├── scoring.py       ← re-export from root scoring.py
│   │   ├── solver.py        ← re-export from root solver.py
│   │   └── cards.py         ← re-export from root cards.py
│   └── utils/
│       ├── __init__.py
│       ├── checkpoint.py    ← save/load ユーティリティ
│       └── viz.py           ← 表示・デバッグ共通
│
├── scripts/
│   ├── collect_logs.py
│   ├── train/
│   │   ├── train_online.py  ← thin wrapper
│   │   ├── train_offline.py ← thin wrapper
│   │   ├── train_oracle.py  ← thin wrapper
│   │   └── distill.py       ← thin wrapper
│   └── eval/
│       ├── evaluate_agents.py
│       ├── benchmark.py
│       ├── benchmark_ppo.py
│       ├── show_ai_history.py
│       └── debug_worst.py
│
├── tests/
│   ├── __init__.py
│   ├── test_engine.py       ← エンジンテスト（Rust 不要）
│   └── test_env.py          ← 環境テスト（Rust 必要）
│
└── [旧ルートファイル（Phase 1-B 移行済み）]
    ├── engine.py
    ├── models.py
    ├── scoring.py
    ├── solver.py
    ├── cards.py
    ├── env.py
    ├── heuristic_agent.py
    ├── onnx_agent.py
    ├── collect_logs.py
    ├── train_online.py
    ├── train_oracle.py
    ├── train_offline.py
    └── distill.py
    ※ これらは新パッケージが完全動作確認後に削除予定
```

---

## 7. Git ワークフロー

### ブランチ戦略

```
main          ← 安定版（フェーズ完了ごとにマージ）
  └─ refactor/phase-1-ab  ← Phase 1-A + 1-B（現在の作業ブランチ）
  └─ refactor/phase-1-c   ← Phase 1-C
  └─ feature/phase-2a     ← Phase 2-A
  └─ feature/phase-2b1    ← Phase 2-B-1
  └─ feature/phase-2b2    ← Phase 2-B-2
  └─ feature/phase-2c     ← Phase 2-C（条件付き）
```

### 推奨コミットメッセージ形式

```
<type>(<scope>): <short description>

type: feat / fix / refactor / docs / test / chore
scope: phase-1a / phase-1b / phase-1c / phase-2a / etc.

例:
feat(phase-1b): add ActorCriticNet with swappable backbone
refactor(phase-1a): remove dead code in collect_logs.py
docs: update DEVELOPMENT.md with Phase 2-B-1 spec
```

### GitHub へプッシュする前の確認

```powershell
# テストが通っているか
python -m pytest tests/ -v

# インポートエラーがないか
python -c "import yukukaba; print('OK')"
python -c "from yukukaba.env import env; print('OK')"
python -c "from yukukaba.nn.actor_critic import ActorCriticNet; print('OK')"

# オプション: onnx agent が動くか（bc_model.onnx があれば）
python scripts/eval/evaluate_agents.py --num-games 3
```
