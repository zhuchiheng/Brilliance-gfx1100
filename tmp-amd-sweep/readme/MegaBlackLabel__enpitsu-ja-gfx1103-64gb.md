# enpitsu-ja-gfx1103-64gb

[English README is here](README.en.md)

Radeon 780M（`gfx1103`）＋64GB RAM の Omarchy/Arch 環境で、日本語特化モデル
**Qwen4-35B-A3B-Enpitsu-JA v2.1** を HIP 最適化版 llama.cpp で動かすための再現プロジェクト。

- 専用フォーク: [`AaronWangTT/llama.cpp`](https://github.com/AaronWangTT/llama.cpp) ブランチ `Qwen4-35B-A3B`
  コミット `f848e73896b659e64512456e1f3f0a36f0790690`
- モデル: `yasono-enpitsu/Qwen4-35B-A3B-Enpitsu-JA` の Q4_K_M（分割2ファイル）
- 64GB環境で GTT（GPU共有メモリ上限）を52GiBへ拡張し、全層GPU＋内蔵MTP＋日本語/コード向けショートリストで運用
- 実測（この端末）: コード生成 **48.3 tok/s**、日本語生成 **36.9 tok/s**、2921トークン長文の総処理 **4.22秒**（コード検証 6/6、日本語応答 OK）

詳細な検証履歴は [`docs/worklog-2026-12-23.md`](docs/worklog-2026-12-23.md)、生の計測結果は
[`docs/results-post-gtt.md`](docs/results-post-gtt.md) と `benchmarks/` 以下を参照。

## 動作確認環境

| 項目 | 値 |
|---|---|
| 機種 | Dell Inspiron 14 5445 |
| CPU | AMD Ryzen 7 8840HS（8C/16T） |
| GPU | Radeon 780M（`gfx1103`、RADV Vulkan / ROCm HIP） |
| RAM | 64GB DDR5-5600（32GB×2） |
| OS | **Omarchy 4.6.1**（Arch Linux, Hyprland, Linux 7.3.6-17-omarchy） |
| GTT | 52.62 GiB（`ttm.pages_limit=13793424`、下記手順で設定） |
| ROCm/HIP | Arch パッケージを隔離展開（rocm-llvm / rocblas / hipblas 等、2026-12時点 10.2系） |
| llama.cpp | 上記フォーク、Release、`GGML_HIP=ON`、`GPU_TARGETS=gfx1103`、`GGML_HIP_GRAPHS=ON` |

## 必要条件

- Arch Linux / Omarchy（`pacman`、`bsdtar`、`curl`、`cmake`、`ninja`、`uv`、`bubblewrap`）
- RAM 64GB と 52GiB 以上の GTT（Q4_K_M を全層GPU＋MTPで動かすため）
- ディスク空き: モデル約38GB ＋ ビルド作業領域（fork / 隔離ROCm SDK / build）約3〜4GB
- `gfx1103` 以外のAMD GPUではこのビルドは動作しない（`GPU_TARGETS` を変更すればビルドは可能）

## 1. GTT（GPU共有メモリ上限）を拡張する

Omarchy公式コマンドでGTTを拡張し、再起動して有効化する:

```bash
sudo omarchy-apply-gpu-memory
sudo omarchy-boot-rebuild
# 再起動して有効化
```

### 補足: 他のOSでは

この設定の実体はLinuxカーネル（TTM/amdgpu）のブート引数 `ttm.pages_limit` で、Omarchyのコマンドは
`MemTotal - 8GiB` を4KiBページ数に換算して書き込んでいるだけ（この64GB機では 13793424 ページ ≒ 52.62GiB）。
RAM容量が違えば値も変わる。

- **他のLinux（AMD APU/iGPU、Intel xe iGPU）**: ブートローダー（GRUB / systemd-boot / Limine / rEFInd など）の
  カーネル引数に `ttm.pages_limit=<pages>` を追加して再起動する。`<pages> = (MemTotal - 8GiB) / 4KiB`。
  確認は `/sys/module/ttm/parameters/pages_limit` と
  `/sys/class/drm/cardN/device/mem_info_gtt_total`。ランタイムでsysfsを書き換えても既存のGTTは増えないので再起動必須。
- **注意**: 対象はAPU/iGPU。ディスクリートGPUでは性能が落ちた報告があるので上げない方がよい。
  `amdgpu.gttsize` は非推奨、`amdttm.pages_limit` は現行カーネルでは無視される。
- **Windows**: 同等のユーザー設定は存在しない。WDDM/VidMmが共有GPUメモリを自動計算する
  （64GB機器では最大48GB ≒ 44.7GiBからUMA専用分を差し引いた値。52GiBにはできない）。
  BIOSのUMA Frame Buffer Sizeは専用VRAM、AMD Variable Graphics MemoryはRyzen AI 300系以降向けで別物。
  Windowsでは量子化を下げる、コンテキストを縮める、`-ngl` でCPUへ一部を逃がすなどで調整する。

## 2. モデルをダウンロード

```bash
scripts/download-enpitsu.sh
```

デフォルトでは `~/models/qwen4-enpitsu-ja/` に2シャードを取得し、SHA-256を検証する。
別の場所に置く場合は `MODELS_DIR=/path/to/models scripts/download-enpitsu.sh`。

実体は Enpitsu-JA v2.1 Q4_K_M（`00001-of-00002` が本体、`00002-of-00002` がPLE Q5_0）。  
オプションで作者は単体PLE Q8_0（21.76GB）と `mmproj-BF16.gguf`（画像用）も配布しているが、
このプロジェクトのテキスト用途では標準の2シャードのみでよい。

## 3. HIP最適化ビルド

```bash
scripts/build-hip-gfx1103.sh
```

内部で行うこと:

1. フォークを固定コミットで取得（`.build-gfx1103/src`）
2. `pacman -Sw` で ROCm/HIP パッケージをキャッシュし、`/opt/rocm` や `/usr` 向けのファイルを
   `.build-gfx1103/sdk` に `bsdtar` で隔離展開（**システムの `/opt/rocm` は変更しない**）
3. `gfx1103`向けに `llama-server` / `llama-bench` / `llama-mtp-graft` をビルド

生成物: `.build-gfx1103/build/bin/llama-server`  
`LLAMA_SERVER` / `WORK_DIR` を指定すれば既存ビルドを再利用できる。

## 4. サーバ起動

```bash
scripts/serve-enpitsu.sh
# http://127.0.0.1:8080 で OpenAI 互換APIを提供
```

起動設定（実測時のもの）:

- `-ngl 999` 全層GPU、`-c 8192`、`-fa on`、K/V `q8_0`、`-b 2048 -ub 1024`
- 内蔵MTP: `--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-n-ubatch 1024`
- ショートリスト: `config/shortlist-ja-code.txt`（13908語、日本語＋コード混合）を `--spec-draft-shortlist-n 32768` で使用
- プロンプトキャッシュ有効（サーバ既定）。ベンチマークのコールド条件は `scripts/bench-enpitsu.py` 側で別途無効化している

主な環境変数: `HOST`（既定 `127.0.0.1`）、`PORT`（既定 `8080`）、`CTX`（既定 `8192`）、
`DRAFT_N`（既定 `3`、`0`でMTP無効）、`USE_SHORTLIST`（既定 `1`）、`API_KEY`、`ALLOW_INSECURE`。

リクエスト例:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "enpitsu",
    "messages": [{"role": "user", "content": "Pythonでmerge_intervals関数を書いてください。"}],
    "temperature": 0,
    "chat_template_kwargs": {"reasoning_effort": "off", "enable_thinking": false},
    "max_tokens": 384,
    "stream": false
  }' | jq -r '.choices[0].message.content'
```

> **セキュリティ注意**: このサーバはAPIキーなしで起動でき、モデルは指示に従ってコード生成する。
> 既定はループバック限定。LAN公開する場合は必ず `API_KEY` を設定し、`ufw` 等で接続元を
> `192.168.1.0/24` のように限定すること。公開ネットワークへ直接晒さない。

## 5. ベンチマーク

```bash
uv run --no-project --managed-python --python 3.13 scripts/bench-enpitsu.py
```

`CASES` でケースを指定できる（既定 `q4-0,q4-3,q4-3-rank`）。`MODELS_DIR` / `LLAMA_SERVER` /
`WORK_DIR` で既存ビルド・モデルを指定可能。結果は `benchmarks/run-<timestamp>/result.md` と
`measurements.jsonl`、各実行ログに保存される。

計測内容: 日本語1文、Python `merge_intervals`（6ケースをbwrap内で実行検証）、
2921トークンの長文からチケット番号抽出。温度0、thinking off、ctx 8192。

### 実測結果（GTT 52.62 GiB）

| 構成 | 日本語 | コード生成 | 長文wall | 長文pp | ドラフト採用 |
|---|---:|---:|---:|---:|---|
| Q4_K_M 全層 / MTPなし | 21.3 | 21.4 tok/s | 4.13秒 | 743.8 tok/s | - |
| Q4_K_M 全層 / MTP n=3 | 29.2 | 40.9 tok/s | 4.27秒 | 701.2 tok/s | 117/138 |
| **Q4_K_M 全層 / MTP n=3＋ショートリスト** | **36.9** | **48.3 tok/s** | **4.22秒** | **705.5 tok/s** | 114/147 |
| IQ4_XS 全層 / MTP n=3＋ショートリスト（参考） | 38.4 | 50.4 tok/s | 5.35秒 | 554.6 tok/s | 117/150 |

- GTT修正前（22.64GiB、Q4_K_Mは39層CPU落ち）は MTP n=3 で31.6 tok/sだった → 全層化で40.9、ショートリスト併用で48.3
- Q4_K_Mはプロンプト処理が速く長文待ちが短い＋配布量子化原本のため、**常用はQ4_K_M＋MTP n=3＋ショートリスト**を推奨
- IQ4_XSは本プロジェクトでは同梱しない（Q4_K_Mからの再量子化派生。必要な場合のみ `MODELS_DIR` に置き `CASES=iq-3-rank`）

## わかったこと・注意点

- **MTP（multi-token prediction）**: 内蔵 `blk.40` MTPヘッドで `--spec-type draft-mtp` が効く。`n_max=3` が最良
- **ショートリスト**: 日本語とコードを含む語彙リストでドラフトヘッドの出力行列計算を削減。コード偏重リストだと日本語の採用率が落ちるため、`config/shortlist-ja-code.txt` はバランス版
- **ペアプリフィル（`--sched-piece 1024`）**: このEnpitsu配布Q4_K_Mでは起動時に `--sched-piece 1024 is not supported by this target context` で拒否された。未対応
- **ChainTuned v5 MTPヘッド移植**: `llama-mtp-graft` で全ヘッド差し替えは可能だが、Q4_K_Mで誤差程度、IQ4_XSで改善なし・日本語低下のため不採用
- **`--lazy-mode`**: EnpitsuのPLE（engram）をCPU側に置く構成では不要（全層GPU構成ではデフォルトで動作）

## ディレクトリ構成

```
.
├── README.md
├── config/
│   └── shortlist-ja-code.txt       # ドラフト用ショートリスト（13908トークンID）
├── scripts/
│   ├── build-hip-gfx1103.sh        # フォーク取得＋隔離ROCm展開＋gfx1103ビルド
│   ├── download-enpitsu.sh         # Q4_K_M 2シャード取得＋SHA-256検証
│   ├── serve-enpitsu.sh            # llama-server起動（MTP n=3＋ショートリスト）
│   └── bench-enpitsu.py            # 3タスク計測＋自動検証
├── docs/
│   ├── worklog-2026-12-23.md       # 調査・ビルド・検証の全履歴
│   └── results-post-gtt.md         # GTT修正後の計測サマリ
└── benchmarks/
    ├── pre-gtt-measurements.jsonl
    └── post-gtt-measurements.jsonl
```

## クレジット・謝辞

本プロジェクトは、以下のプロジェクトとコミュニティの成果の上に成り立っています。製作者・メンテナーの皆さんに感謝します。

- [Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B) — Qwen4-35B-A3B（Apache-2.0）のベースモデル
- [nokeep / Unbound](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound) — Enpitsu-JA v2.1の土台となる Unbound v1.4（[GGUF](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF) / [Basalt](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-Basalt)）
- [yasono-enpitsu / Qwen4-35B-A3B-Enpitsu-JA](https://huggingface.co/yasono-enpitsu/Qwen4-35B-A3B-Enpitsu-JA) — 日本語特化・英語/中国語混入抑制のチューニングとQ4_K_M配布
- [LPFchan / Qwen4-35B-A3B-Multilingual-Fix-LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA)（original fix: @AVTamara） — 多言語混入修正LoRA（Enpitsuのクレジットに記載）
- [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) — llama.cpp本体とMTP・サーバ実装
- [AaronWangTT/llama.cpp（Qwen4-35B-A3Bブランチ）](https://github.com/AaronWangTT/llama.cpp/tree/Qwen4-35B-A3B) — gfx1103向けHIPカーネル、MTPドラフト、ショートリスト、mtp-graft等の最適化フォーク
- [Unsloth / Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) — UD量子化・MTPヘッドの比較に使用
- [zjj1993 / Qwen4-35B-A3B-MTP-ChainTuned](https://huggingface.co/zjj1993/Qwen4-35B-A3B-MTP-ChainTuned) — ChainTuned v5 MTPヘッドの比較に使用
- [AMD ROCm](https://www.amd.com/en/products/software/rocm.html) / Arch Linux / [Omarchy](https://omarchy.org/) — HIPランタイム、パッケージ、GTT設定コマンド
- [bubblewrap](https://github.com/containers/bubblewrap) — 生成コードの隔離実行に使用

モデルファイル自体はこのリポジトリに含めない。各配布元のライセンス・注意事項に従うこと。本プロジェクトのスクリプトは無保証（as-is）で提供する。
