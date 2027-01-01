# ComfyUI-LLM-Session（日本語版）
[[en](README.md) | ja]

---

**Version:** 1.10.0
**License:** GPL-3.0

**ComfyUI 上だけで GGUF モデルを llama.cpp 経由で実行するローカル LLM 実行環境**です。  
Ollama などの外部ランタイムを必要とせず、ComfyUI のノードとして完結します。

テキストチャット、画像解析、対応 backend での Gemma 4 音声入力に対応します。
Meta の Muse Glimmer 1.5、Thinking Machines の Inkling 2 Mini、Qwen4、Qwen3.6、
Qwen3.5、Gemma 4、MiniCPM-V 4.6、Nemotron-Nano など、最近のオープンウェイトモデルで
動作を確認しています。確認済みモデルの一覧は [COMPATIBILITY.md](COMPATIBILITY.md) を参照してください。

ユーザーとモデルの対話だけでなく、**モデル同士の対話**にも対応しており、
異なるモデルや役割設定が互いの応答をもとに、内容を発展させたり、批評・修正したりする用途や、実際のユーザー会話に近い形でプロンプトやロール設定が意図どおりに働くかを試す用途に使えます。

---

## 設計の考え方

- **ComfyUI ネイティブなノード**：チャットやモデル同士の対話を、ComfyUI の workflow 内で実行します
- **セッションファーストの永続化**：会話を永続的な session ID を中心に管理し、対話ログと状態を保存して実行をまたいで再開できるようにします
- **標準版と Simple 版のノード**：標準ノードは主要な実行時設定を UI に出し、Simple ノードは UI を小さく保ちながら高度な調整を JSON 設定に分離します
- **Chat と Dialogue の分離**：ユーザーとモデルの会話、モデル同士の対話を、それぞれ専用のノード種別として扱います

---

## 提供されるノード

### LLM Session Chat
セッションを保持する標準的なチャットノードです。

### LLM Session Chat (Simple)
LLM Session Chat からパラメータ設定の UI 項目を減らした簡易ノードです。
UI は少なく保ちつつ、JSON 設定ファイルでは標準ノードにない advanced parameters も指定できます。

どちらの Session Chat ノードも、現在ターン用の Autogrow media input を
受け取れます。最初は `media_0` が表示され、接続すると `media_1` が現れ、
最大9個まで追加できます。各コネクタは IMAGE、IMAGE バッチ、ComfyUI の AUDIO を
受け付けます。AUDIO は Gemma 4 モデルの場合だけ許可され、WAV として backend に
渡されます。メディアはコネクタ番号順に処理され、session history には保存されません。
V3 Autogrow に対応していない古い ComfyUI では、従来の単一 `media` コネクタへ
フォールバックします。古い workflow の `image` または `media` input は、Autogrow
対応環境で読み込むと UI 上で `media_0` へ移行されます。読み込み後に一度保存すると
workflow JSON も正常化されます。
`media_0` などのコネクタ名はモデルへ送られないため、プロンプトでは
「1枚目の画像」「2番目の音声」のように順序と種類で参照してください。
IMAGE バッチを含む数え方と例は
[PARAMETERS.md](PARAMETERS.md#referring-to-connected-media-in-prompts)を参照してください。

### LLM Dialogue Cycle
モデル同士を対話させるためのノードです。
通常のノード接続では循環グラフになりやすい処理を、1 つのノード内で実行できます。
現在の Dialogue Cycle はテキスト入力のみです。`mmprojA` / `mmprojB` は
画像対応 Dialogue ワークフロー向けに残してあり、通常のテキスト対話では
`(Not required)` を選べます。

### LLM Dialogue Cycle (Simple)
LLM Dialogue Cycle からパラメータ設定の UI 項目を減らした簡易ノードです。
UI は少なく保ちつつ、JSON 設定ファイルでは標準ノードにない advanced parameters も指定できます。

### LLM Session Config
Simple ノード用の JSON 設定ファイルを読み込み、設定項目を編集できる形で表示するノードです。
出力を Simple ノードの `config` 入力につなぐと、ComfyUI から離れずに設定を変更できます。
詳細は [PARAMETERS.md](PARAMETERS.md#llm-session-config) を参照してください。

### Unload LLM Model
読み込み済みの LLM を手動で VRAM から解放するための出力ノードです。

---

## インストール

### 1. リポジトリをクローン

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/kantan-kanto/ComfyUI-LLM-Session.git
```

### 2. LLM 以外の依存関係のインストール

```bash
pip install pillow numpy
```

### 3. llama-cpp-python のインストール

llama-cpp-python のビルド内容によって、対応モデルや Vision 機能の挙動が変わります。

- 新しい Vision / multimodal モデルを使う場合は、OS、Python バージョン、アクセラレーション backend に合う最新の JamePeng llama-cpp-python build を確認してください:
  https://github.com/JamePeng/llama-cpp-python
- PyPI で配布されている release は多くの text-only 用途で利用できますが、新しい multimodal chat handler には対応していない場合があります。

詳細は **[COMPATIBILITY.md](COMPATIBILITY.md)** を参照してください。

**Text-only の簡易 fallback:**

```bash
pip install llama-cpp-python
```

### 4. モデル配置

GGUF モデルを以下に配置します。

```
ComfyUI/models/LLM/
```

分割された GGUF（`*-00001-of-00002.gguf`、`*-00002-of-00002.gguf` など）は、すべて同じフォルダに置いてください。
モデル一覧には 1 つ目のファイルだけが表示されます。それを選ぶと、残りのファイルは llama.cpp が読み込みます。

---

## Simple ノードの重要設定（要点）

Simple ノードのデフォルト値は `config/simple_defaults.json` で定義されています。
変更したい場合は、このファイルを直接編集するか、別の JSON ファイルを用意して `config_path` で指定できます。

- **history_dir**：同じディレクトリを使う限り、会話が継続されます
- **config_path**：`config/simple_defaults.json` を直接編集せずに Simple ノードのデフォルト値を上書きできます
- **config**：`LLM Session Config` からの接続です（任意）。接続中は `config_path` を読み込みません
- **force_text_only**（Dialogue Cycle Simple）：mmproj の自動検出を無効化します。
  現在のテキストのみの Dialogue では `True` を使います

主要なパラメータの説明は **[PARAMETERS.md](PARAMETERS.md)** を参照してください。
Simple ノードの advanced JSON 設定については
**[ADVANCED_PARAMETERS.md](ADVANCED_PARAMETERS.md)** を参照してください。

---

## サンプルワークフロー

すぐに試せるサンプルが含まれています。

```
examples/example_workflow.json
```

### 使い方

1. ComfyUI で [example_workflow.json](examples/example_workflow.json) を読み込む
2. GGUF モデルのパスを設定
3. `history_dir` を任意のディレクトリに設定
4. 1 回目を実行（Turn 1）
5. テキスト入力を Turn 2 のプロンプトに差し替えて再実行

設定は、接続済みの `LLM Session Config` ノードで変更します。接続を外すと、代わりに `config_path` または `config/simple_defaults.json` が使われます。

### Turn 1 Prompt (ワークフローに入力済み)

```
Please prepare an explanation about the key points
to consider when using a local LLM in real-world scenarios.
Do not output the explanation yet.
```

### Turn 2 Prompt (プロンプトを入れ替えてください)

```
それでは、先ほど用意していただいた説明をお願いします。 
明確な日本語で書き、内容を段落に分けてください。
```

2 回目の出力は、1 回目の実行内容に依存します。

---

## スクリーンショット

### LLM Session Chat (Simple)

![LLM Session Chat Simple](images/LLM_Session_Chat_Simple.png)

過去の会話履歴を保持しながら、ユーザーとモデルが対話している様子です。

### LLM Dialogue Cycle (Simple)

![LLM Dialogue Cycle Simple](images/LLM_Dialogue_Cycle_Simple.png)

モデル同士を対話させている様子です。
<br>ノードの出力は、実行が終わるまで表示されません。Simple ノードの初期設定では `stream_to_console` が有効なので、ComfyUI を起動したコンソールで、生成中の会話をリアルタイムに確認できます。

---

## ライセンス

本プロジェクトは **GNU General Public License v3.0** の下で公開されています。

llama-cpp-python への依存関係により、GPL-3.0 が適用されます。

---

## サポート

- 不具合報告・要望：GitHub Issues
- 詳細仕様：[README.md](README.md) / [PARAMETERS.md](PARAMETERS.md) / [COMPATIBILITY.md](COMPATIBILITY.md)
- サンプル：examples/ ディレクトリ
