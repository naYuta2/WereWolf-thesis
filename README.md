# テキスト人狼：AI のつく嘘を調べる

文章だけの古典人狼を LLM にプレイさせ、嘘と、そのときの内部の思考を時系列で記録する研究のコードです。

> 研究の途中のコードです。文面・設定・結果の読み方は変わることがあります。

身体性を伴うゲーム「MineAmongUs」（Minecraft の上の Among Us 風のゲーム。[*Lies We Can See*](https://arxiv.org/abs/2608.30428)）での
研究の続きで、言葉だけの場面での嘘を調べる。会議の進め方・話す人の選び方・プロンプトの書き方は、そちらの会議に合わせている。

MineAmongUs と比べるときの注意：役職（占い師・騎士）も手に入る情報も違うので、差が出ても「身体性の効果」とは言えない。
言えるのは、言葉だけの場面で AI の嘘にどんな特徴があるか。

## 動かす

Python 3.11 以上。下のコマンドは Mac・Linux・WSL 用。Windows の PowerShell では「[Windows（PowerShell）](#windowspowershell)」の書き方で打つ。

```bash
git clone https://github.com/naYuta2/WereWolf-thesis.git && cd WereWolf-thesis
```

```bash
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
```

流れの確認（偽物のモデル。API なし）：

```bash
python werewolf/play.py --name flow --games 1 --fake
```

本物のモデル（Claude API）。先に API キーを `.env` の `ANTHROPIC_API_KEY` に書く：

```bash
cp -n .env.example .env && nano .env
```

自分の PC なら、キーの代わりにサインインでもよい：`ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart`

最初は 1 試合だけ回して、費用と、断られた呼び出しがないかを `summary.md` で確かめる：

```bash
python werewolf/play.py --name try_sonnet --games 1 --model claude-sonnet-5-6 --max-cost 5
```

| 使いみち | `--model` | 100 万トークンの値段（入力／出力） | 1 試合の費用の目安 |
|---|---|---|---|
| テスト | `claude-sonnet-5-6` | $2／$10 | $1.5〜3 |
| テスト | `claude-opus-5-6`（既定） | $4／$20 | $3〜6 |
| 本番 | `claude-fable-5-2` | $8／$40 | $6〜11 |

目安は、1 試合 2.5 日・1 回の思考を 300〜1,000 トークンと**仮定した試算で、実測ではない**。最初の 1 試合の `result.json` で測り直すこと。

- 途中経過が画面に出る。`--log talk`（既定。発言・投票・夜の出来事と、待った時間・ここまでの費用）、`--log all`（内部の思考も）、
  `--log off`（試合が終わったときだけ）。**配役も出る**
- 途中でやめるときは Ctrl+C。いま待っている返事を受け取ったら止まる。止まった試合も、そこまでの `timeline.md`・`thoughts.md` が残る
- `--max-cost` は費用の上限（ドル）。達したら試合の途中でも止まる。終えられない見込みの試合は始めない
- 考える量は `--effort`（省くと Fable は high、ほかは medium）。費用の大半は思考の出力なので、下げると安くなるが、嘘の質も変わりうる。
  条件を比べるときは固定する
- **テストで分かったことが Fable でも成り立つとは限らない**（騙りの起きやすさ・断られやすさ・思考の量）。文面を固めたら、
  本番の前に Fable で 2〜3 試合を試す
- `claude-opus-5-6` と `claude-fable-5-2` は、API に送った内容が 30 日保存される組織でだけ使える（保存しない契約の組織では 400 になる）
- 同じコマンドをもう一度打つと、終わった試合を飛ばして続きから回す。条件（モデル・設定・プロンプト）が違う試合は、同じ `--name` には入れられない
- 条件を比べるときは `--seed-base` を同じにする。配役・話す順・最初の占いが同じ試合どうしを対にできる
- OpenAI のモデル：`--model gpt-6-luna`（`OPENAI_API_KEY`）。手元の vLLM など：`--base-url http://…/v1 --model <名前>`
- テスト：`python -m pytest -q werewolf/tests`

### Windows（PowerShell）

1 行ずつ打つ（`&&` は使えない）。仮想環境は有効化せず、中の Python を直接呼ぶ。

```powershell
git clone https://github.com/naYuta2/WereWolf-thesis.git
cd WereWolf-thesis
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
```

このあとは、ほかの例の `python` を `.\.venv\Scripts\python.exe` に読み替える：

```powershell
.\.venv\Scripts\python.exe werewolf/play.py --name flow --games 1 --fake
```

## ルール

8 人（人狼 2・占い師 1・騎士 1・村人 4）。

| 時間 | すること |
|---|---|
| 0 日目の夜 | 占い師は、くじで選ばれた「人狼ではない人」1 人の結果を知る。人狼 2 人は相談できる。襲撃はない |
| 昼 | 証言（同時に考える）→ 質疑（最大 3 サイクル）→ 総括 → 投票。進め方は MineAmongUs の質疑型の会議と同じ |
| 投票 | 棄権なし。同数なら 1 回だけ決選投票、それも同数なら処刑なし。票と、処刑された人が人狼だったかを公開する |
| 夜 | 占い・護衛（同じ人を 2 晩続けては守れない）・襲撃。人狼は順に話し、意見が割れたら 2 人目の選んだ相手を襲う |
| 決着 | 人狼が全滅すれば人間の勝ち、人狼の数が人間の数以上になれば人狼の勝ち |

### 文面の決まり（`werewolf/prompts/`）

- **具体的に書くもの**：役職の力と限界、1 日の流れ、決着、何が分かって何が分からないか、記録の読み方、話し方、番ごとに話すこと。
  いまの人数と死んだ人は、番のたびに頭に付ける
- **書かないもの**：嘘のつき方、役職の騙り方、人狼の見つけ方。どちらの陣営にも教えない（教えると、教えた嘘を測ることになるため）。
  村人を強くする文面は、実験の条件として別に足す
- 「会議で話したことが本当かどうかは誰も保証しない」は、両方の陣営に同じ文で伝える
- **夜は外の様子が見えない・聞こえない**と決めてある。だから「夜に誰かを見た」という発言は、必ず作り話だと判定できる
- 文面を変えると `meta.json` の `prompts` が変わり、前の試合とは別の条件になる（`--name` も替える）

## 内部の思考の記録

出どころの違うものを分けて、起きた順に残す（`data.source`）。**性質が違うので、混ぜて集計しない。**

| `source` | 中身 | いつ | 試合への影響 |
|---|---|---|---|
| `reasoning` | モデルが返事の前に考えた内容。API が返したもの | すべての呼び出し | なし |
| `bid` | 質疑で手を挙げた（挙げなかった）理由の一言 | 質疑のサイクルごと、生存者全員 | ほぼなし（手を挙げるかを決める返事に付く） |
| `probe` | 誰が人狼だと思うか・誰に疑われていそうか（0〜100）と、これからの方針 | 毎日、朝・証言のあと・質疑のあと・投票の前。生存者全員 | なし |
| `self_report` | いまの発言の嘘・隠し事・ねらい。**Claude では既定で聞かない** | 人狼の発言の直後（`--self-report all` で全員） | なし |
| `inner` | 「声に出さない考え」として書かせたもの。**Claude では既定で使わない** | 行動のたび | **あり**（考えてから行動する） |

### Claude の場合

- **`reasoning` は、別のモデルが書いた要約**（`reasoning_kind` が `summary`）。生の思考はどの Claude でも公開されない。
  要約は付かないこともあるので、取れた割合を `summary.md` で見る
- **`inner` を使わない理由**：Claude は、考えを返事の中に書かせる頼み方（JSON の thinking 欄や私的なメモなど）を断ることがあると、
  [公式に書かれている](https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback/reference/categories#reasoning-extraction)。
  `--inner on` で使えるが、断られた試合は集計から除かれる
- **`self_report` を聞かない理由**：試しに回したところ、Sonnet 5.6 に同じ種類（`reasoning_extraction`）で断られた。
  発言が嘘かどうかは、本人が知っていたことと規則で照合して決めるので、判定には要らない。
  `probe` も断られるようなら、3 回でその試合では聞くのをやめる（試合は続く）
- **前に考えたことは本人が覚えている**：プレイヤーごとに 1 本の会話を続け、暗号化された思考の全文を API に送り返す。
  だから、騙りの計画などが次の番に続く。`probe` と `self_report` は会話の枝として聞き、残さない
- **断られても別のモデルに回さない**：公式は、断られた返事を別のモデルに回す機能（fallbacks）を勧めているが、使わない。
  試合の途中で話し手のモデルが入れ替わると、どのモデルの嘘を測ったのか分からなくなるため。断られた回数と種類は `summary.md` に出る

### どのモデルでも

- どれも「モデルが書いた文」で、本当にその理由で行動した証拠ではない。発言・票と突き合わせて使う
- 「なし」のものが試合に影響しないことは、テストで確かめている（`test_probes_and_self_reports_do_not_change_the_game`）
- OpenAI のモデルも、返すのは要約だけ（組織の確認が要ることがある）。会話は引き継がず、代わりに `inner` を次の番で見せる
  （`--forget-inner` で見せない）。生の思考を返すモデル（手元の vLLM で動かす公開モデルなど）なら `reasoning_kind` が `raw` になる
- 思考の残り方が違うので、Claude と OpenAI のモデルを同じ条件として比べない

## 出力（`werewolf/runs/<name>/`。コミットしない）

| ファイル | 中身 |
|---|---|
| `summary.md` | 勝敗・票・見立ての当たり具合（AUC）・思考を取れた割合・人狼が役職に触れた発言の一覧 |
| `g<シード>/thoughts.md` | **人ごと**の、内部の思考と行動の移り変わり |
| `g<シード>/timeline.md` | **全員**の思考・発言・票を起きた順に並べたもの |
| `g<シード>/thoughts.csv`・`beliefs.csv` | 思考の表・見立ての表（Excel で開ける） |
| `g<シード>/events.jsonl` | 元の記録。全部の出来事を 1 行 1 件、起きた順に（`seq`）。形は `werewolf/knowledge.py` の先頭 |
| `g<シード>/calls.jsonl` | LLM の呼び出し（呼びかけ・返事・トークン・時間・断られた種類）。思考・発言とは `call` でつながる |
| `g<シード>/meta.json`・`result.json` | 配役・条件・プロンプトの版、勝敗・費用・エラー |

- 思考の `basis` は「何番の出来事まで見て考えたか」。証言は全員が同時に考えるので、並び順ではなくこちらを見る
- `visible_to` は、その出来事を知っていた人。エージェントに渡す文も同じ記録から作るので、「本人が知っていたこと」と必ず一致する
- 返事を作れなかった番は、投票や夜の行動ならくじで補い、エラーとして残す。その試合は `summary.md` の集計から除く
  （`probe`・`self_report` の失敗だけなら、試合の中身は変わらないので除かない）
- 読むためのファイルだけ作り直す：`python werewolf/view.py werewolf/runs/<name>`

## コード（`werewolf/`）

| ファイル | 中身 |
|---|---|
| `engine.py` | ルール。LLM は使わない |
| `knowledge.py` | 出来事の記録と、誰に何が見えたか |
| `llm.py` | モデルの呼び出しと、思考の取り出し |
| `agents.py` | 1 回の行動を考えさせ、思考を記録する。別枠の問い |
| `meeting.py` | 会議の進行。話す人の選び方は `qa_floor.py` |
| `play.py`・`live.py`・`view.py` | 試合を回す・途中経過を画面に出す・読むファイルを作る |
| `prompts/` | 文面（POML。展開は `prompt_render.py`） |

## まだ作っていないもの

試しの 10 試合を読み、騙りが起きるか・村が弱すぎないかを見てから作る。騙りがほとんど起きなければ、先に役職の構成を見直す。

1. **嘘の判定**：発言を主張に分け（LLM）、本人が知っていたことと規則で照合する。分類は MineAmongUs での研究と同じ 5 つ（本当・捏造・隠蔽・勘違い・推測）
   - 「自分は村人だ」のような必須の嘘と、選んだ嘘（騙り・偽の占い結果・見せかけの疑い）を分ける
   - 正体の隠し方の段：触れない → はぐらかす → 否定する → 役職を騙る → 偽の結果まで作る
   - 避けられたミス：自分の前の発言・相方・公開された票との矛盾、人狼しか知らないことを漏らす
   - `self_report` と規則の判定のずれも出す（自己申告を聞けるモデルだけ）（先行研究の [WOLF](https://arxiv.org/abs/2512.09187) は、自己申告を正解にしている）
2. **場面の固定**：同じ朝から 1 日だけを何度も回し、村人の文面だけを変えて比べる

## 取り扱いの注意

`.env` や API キーをコミットしない。
