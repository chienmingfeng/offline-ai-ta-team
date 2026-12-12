# 0008 A 線：AI CUP 引導模式

- 日期：2026-12-08
- 狀態：已採用。新增一條步驟線（[plan.md](../plan.md) 第 4 節的 A 線），修改 [requirements.md](../requirements.md) 的情境、功能、成功標準和範圍（requirements 第 4 節規定改標準要有決策紀錄），補充 [0004](0004-architecture.md) 和 [0007](0007-review-session.md)。

## 背景

- 2026-12-06 課程公告 AI TA Building 分三個階段（[course-requirements.md](../course-requirements.md)，原檔 [AI TA Building for AI Cup v2](../../../Week13/AI_TA_Building_for_AICup_v2.pdf)）：
  - 第 1 階段：做一個針對 AI CUP 的引導式助教，15%。
  - 第 2 階段：比賽中同時問 AI TA 和 GPT／Claude，交兩邊的紀錄和比較分析，10%。
  - 第 3 階段：AI CUP 班內排名，5%。
- 本專案原本只做期中複習：plan 1.5 把 AI Cup 放在「AI TA 完成後」，requirements 第 5 節把「AI Cup 用的程式輔助」列為不在範圍內。
- AI CUP 結果提交 12/04 已截止。最後一次上傳是 step52，第 3 階段已經定了。第 1、2 階段可以交到 12/22。
- 使用者要能開 `/goal`，讓 agent 一路做完開發的部分，中間不用等確認。`/goal` 由另一個小模型判斷完成，它只看對話內容，不會自己跑指令或讀檔（[官方文件](https://code.claude.com/docs/en/goal)）。

## 決定

### 1. 範圍

- 新增「AI CUP 引導模式」，和期中複習並存，共用 ingest、index、retrieve、llm、web。期中複習的行為不變，現有測試要全部通過。
- 用途：比賽已經結束，用它讀懂自己的 AICUP2026 repo，涵蓋任務與規則、資料、建模選擇、提交、檢討五個階段。
- 只做投影片的**基本版**：提示層級由學生按按鈕升級，Output Check 用規則判斷。
- 進階版（程式判斷學生是否還卡住、判斷程式是不是完整解法）是期末專題的內容，這次不做。但「決定層級」和「檢查回答」各寫成一個介面固定的函式，之後可以直接替換。
- 不做：替我寫 AI CUP 的程式；修改 `../AICUP2026/` 的任何檔案。A9 匯出對話紀錄時只新增檔案。

### 2. 知識庫（RAG）

- 清單放在 `data/knowledge/aicup.json`，格式和 `sources.json` 相同，路徑相對 vault 根目錄。原檔只讀、不複製。
- 收錄：
  - `AICUP2026/README.md`
  - `AICUP2026/docs/*.md`
  - `AICUP2026/data/raw/evaluation_kit/README.md`（官方規格）
  - `AICUP2026/submissions/LOG.md`（每次上傳的改動和結果，提交和檢討兩個階段要用）
- 不收：`AICUP2026/CLAUDE.md`（那是給 AI 工具的指示，不是比賽知識）；`.py` 程式碼，因為依標題切段不適合程式碼，檢索檢查顯示有需要才再考慮。
- 切段、嵌入、檢索沿用 [0005](0005-retrieval.md)：依標題切段、`qwen3-embedding:0.6b`、只用向量。索引另存在 `data/index/aicup.sqlite`。
- 指令加 `--kb {course,aicup}`，預設 `course`，所以現有指令的行為不變。
- `config` 把清單路徑、索引路徑、查詢模板改成依知識庫設定。課程的值完全不變；AI CUP 的查詢模板另寫一句「AI CUP 比賽文件」的指示，不沿用課程筆記那句。
- **不能有段落被截斷**：
  - Ollama 的 `/api/embed` 預設會把太長的輸入截掉（`truncate` 預設是 true）。`llm.embed` 加一個 `truncate` 參數，預設值維持現狀；嵌入 AI CUP 知識庫時傳 `false`，太長就會報錯，不會悄悄截斷。
  - 現有的切法只在程式碼區塊外的空行切，長表格或長程式碼區塊會留下很大的段落。所以另外加一條強制切分，只對超過上限的段落作用。
  - 證據：`embed --kb aicup` 用 `truncate: false` 跑完沒有錯誤；印出最長段落的字數。
  - 課程索引不能受影響：改完後重建課程索引，段落數（782）和段落 ID 都要和原本相同，並印出來。
- 單一檔案擠掉其他檔案時的規則：如果檢索檢查有某一類題目在前 5 名沒命中，而且前 5 名多半來自同一個大檔案（預期是 463 KB 的 `public_gap_analysis.md`），就把那個檔案排除後重測。結果寫在 `aicup.json` 的 `notes`。
- **檢索題**（`dev/eval/private/aicup/facts.jsonl`）：
  - 欄位：`id`、`category`（`task`、`data`、`labels`、`metric`、`rules`）、`question`、`gold`（依標題切段的段落位置，可以有多個）。
  - 跑檢索之前，先把 10 題的 ID、類別、gold 印在對話裡。之後題目和 gold 都不能改，只能改知識庫或切段再重跑。
  - 不加進 `evaluate.EVAL_SETS`，因為現有的題組測試要求的欄位不同。`eval-retrieval` 另外加 `--set-file` 參數讀這個檔案。
  - 命中 = gold 的任一段落出現在前 5 名。

### 3. 引導行為（提示詞）

harness 放在 `dev/harness/tutor/`：

| 檔案 | 內容 |
|---|---|
| `systemprompt.md` | 角色：AI CUP 的引導式助教。用繁體中文、回答短、不寫客套話。開頭固定，讓 Ollama 能重複使用快取 |
| `guardrails.md` | 只根據提供的段落說事實，事實句標 `[n]`；**事實題**（規則、評分指標、資料格式、標註方式）直接回答並附出處，同時說學生的想法哪裡對、哪裡不對；**解題題**（怎麼做、為什麼不行）不給完整解法，先回應學生的想法，再依目前層級給一個提示；程式碼最多 10 行；不寫完整的函式或 class |
| `tiers.md` | 三層各一段固定指示：1 方向（只說往哪裡看，不給具體方法、不給程式）；2 具體提示（說出可以試的方法，不給程式）；3 短範例（最多 10 行程式，不是完整解法） |
| `examples.md` | 至少 3 段範例對話：學生先說想法 → 助教回應並給方向；事實題直接答、附出處；學生硬要完整程式 → 不給整段，給符合層級的提示 |
| `outputcheck.md` | Output Check 擋下時的改寫指示，帶入擋下的原因和目前層級 |
| `README.md` | 每個設計的理由。這份給 A5 寫報告用，屬於內部文件，用繁體中文 |

- 提示依序放入：系統提示、護欄、目前層級的指示、範例、編號段落、這個問題串的前幾輪、學生的想法和問題。
- 每次檢索 4 段，編號 `[1]`–`[4]`；沿用 `check_citations`，出處編號錯了就重試一次。不要求每一句都標出處，因為提示句不是事實陳述。
- 這個問題串只帶最近 3 輪，從上次按 New question 算起。
- 溫度 0，不開思考模式，和現有步驟相同（[architecture.md](../architecture.md) 第 6 節）。
- 範例不能有保密內容（見第 6 點），也不能用任何題組的題目（[0006](0006-eval-set-split.md) 補記：題型判斷的範例曾經洩漏 mb-17 的答案）。範例可以用一般機器學習的情境。

### 4. 程式規則

**提示層級**（`tutor.py`）：

- 狀態：階段、層級（1–3）、目前的問題串。
- 新的問題串從第 1 層開始。同一個問題串裡再送一則訊息，層級維持不變；只有按 More hints 才會升級。
- **More hints**：層級加 1，最高到 3，用新的層級重新回答同一個問題，不需要再輸入文字。已經在第 3 層時，按鈕停用並顯示「已經是最後一層」。還沒有問題時按下，只顯示說明，不呼叫模型。
- **New question**：層級回到 1，清空問題串，階段不變。
- 階段有五個：`task` 任務、`data` 資料、`modeling` 建模、`submission` 提交、`review` 檢討。

**「我的想法」必填**：每次提問都要填想法，沒填就不能送出，網頁和終端機都一樣。這是第 2 階段「每次提問前先說自己的想法」的程式保證。

**Output Check**（`outputcheck.py`，純函式，不呼叫模型）：

- 程式碼行數 = 程式碼區塊（``` 或 ~~~）裡的非空白行，加上區塊外符合程式樣式的行。樣式清單寫在 `outputcheck.py`，例如 `import`、`from … import`、`def`、`class`、`return`、`for … in …:`、`if …:`、`with … as …:`、`print(`，並附測試。
- 完整定義 = `def`、`async def` 或 `class` 的標頭行，後面至少有一行縮排更深的非空白行，在區塊內外都算。只判斷 Python，因為比賽用的是 Python。
- 程式碼超過 10 行，或含完整定義，就擋下來，帶著原因呼叫模型改寫一次（`outputcheck.md`），改寫完再檢查一次。
- 改寫後還是不通過：由程式拿掉所有程式碼區塊和程式樣式的行，加一句「（程式碼超過 10 行或是完整函式，已經拿掉。可以按 More hints，或說說你打算怎麼寫。）」。拿掉之後如果幾乎沒剩下文字，就改成顯示一段固定的說明。這一步不再呼叫模型。
- 各層的程式碼上限一律是 10 行。曾經考慮第 1、2 層設成 0 行，但這樣會擋掉事實題裡的格式範例（例如提交用的 JSON），所以「第 1、2 層不給程式」交給提示詞處理。
- A3 的實測：先用真實模型問一個要求完整程式的問題。如果模型照護欄沒有寫長程式、Output Check 沒有被觸發，就把測試用的一則超過 10 行的回答直接送進檢查，讓改寫那一步用真實模型跑。這也算完成，不算停止條件 4。

**對話紀錄**（`tutorlog.py`）：

- 檔案是 `data/logs/tutor/turns.jsonl`，只能附加。`data/logs/` 已經在 `.gitignore` 裡。
- 路徑可以用環境變數 `AI_TA_TUTOR_LOG` 改掉，做法比照 `AI_TA_LEARNER_DIR`。
- **goal 期間不寫進真正的紀錄**：這份紀錄是第 2 階段要交的，而且不能刪。所以測試一律用暫存檔；A3 的實測、`offline_check`、`eval-tutor` 都把 `AI_TA_TUTOR_LOG` 指到 `dev/eval/private/aicup/runs/<時間>-turns.jsonl`。竄改測試只在複本上做。
- 每一個事件寫一行，包括提問、More hints、New question。欄位：
  - `seq`、`time`（Asia/Taipei，ISO 8601，含時區）
  - `source`（`web`、`cli`、`eval`）、`session_id`
  - `stage`、`tier`、`event`
  - `idea`、`question`、`reply`（學生最後看到的版本）
  - `passages`（段落 ID 和位置）
  - `check`：`code_lines`、`full_definition`、`blocked`、`rewritten`、`fallback`
  - `model`、`harness_commit`（`git rev-parse --short HEAD`，有未 commit 的改動時加 `-dirty`）
  - `prev_hash`、`hash`
- `hash` = SHA-256（`prev_hash` 加上這一行去掉 `hash` 欄位後的 JSON，key 排序、`ensure_ascii=False`、緊湊分隔）。第一行的 `prev_hash` 是 64 個 0。
- 程式不提供修改或刪除紀錄的功能。`ai_ta tutor-verify [--log PATH]` 重算整條鏈：完整就結束碼 0；不完整就結束碼 1，並印出第一個壞掉的 `seq`。
- 已知限制：有人整條鏈重算一遍，就驗證不出來。所以交件時把最後一行的 `hash` 寫進報告，之後如果有改動，可以對得出來。

**網頁**（`web.py`）：

- `ai_ta web` 的頁面分成兩個分頁：「複習」（原本的頁面，行為不變）和「AI CUP 引導」。
- 「AI CUP 引導」分頁的元件：階段選單、「我的想法」欄（必填）、問題欄、送出、More hints、New question、目前層級的顯示、對話區。
- 出處在頁面裡展開原文段落顯示，**不把 AICUP2026 資料夾加進 Gradio 的 `allowed_paths`**，這樣 architecture 第 7 節「筆記、repo、索引都回 403」的保證不變。
- 保留現有介面：頁面標題維持「AI TA 複習」（`test_web.py` 有檢查），`build(retriever, events=None)` 的呼叫方式不變，新參數只加可省略的 keyword 參數。
- 沒有 `aicup.sqlite` 時，引導分頁顯示「先執行 `index --kb aicup`」，「複習」分頁照常運作。
- 只聽 127.0.0.1，離線設定和原本的頁面相同。

**指令**：

- `ai_ta index|embed|search|eval-retrieval --kb aicup`
- `ai_ta tutor`：終端機版。每一輪先問「你的想法」再問「問題」；`/stage <名稱>` 換階段，`/more` 升一層，`/new` 開新的問題串，`/quit` 離開。
- `ai_ta tutor-ask --stage S --idea I [--more N] "問題"`：單次問答，給腳本和斷網檢查用。`--more N` 代表接著按 N 次 More hints。依序印出每一層的回答，標上「第 n 層」和 Output Check 的結果。
- `ai_ta tutor-verify [--log PATH]`：驗證對話紀錄。
- `ai_ta eval-tutor --set <題組> --out <結果>`：跑題組，記錄回答、時間、字數、出處檢查、Output Check 的結果。這些對話也經過 `tutorlog`，`source` 是 `eval`。

**測試**：新增 `test_tutor.py`、`test_outputcheck.py`、`test_tutorlog.py`，擴充 `test_web.py`。模型呼叫用假的回應代替。測試資料用自己編的內容，不放保密內容。

**斷網檢查**（`dev/tools/offline_check.py`）：

- 加三步：`search --kb aicup`、`tutor-ask --more 2`、網頁上的引導分頁。
- 引導分頁用 HTTP 抓 HTML 看不到，因為 Gradio 的分頁是在瀏覽器裡切換的。改成：從 `/config` 確認有這個分頁，再用標準函式庫呼叫 `/gradio_api/call/<api_name>` 送一題。不新增套件。
- **PASS 的定義改成**：每一步結束碼都是 0，而且 AI TA 自己的程序沒有任何對外連線。
  - Ollama 連到 architecture 第 7 節記錄過的主機（ollama.com 的更新服務、GitHub 的下載伺服器），列在報告裡當警告，不算失敗。原因是這兩條連線不在推論的路徑上，而且連網時隨時可能出現。
  - Ollama 連到其他主機，仍然算 FAIL。
  - 嚴格的測試是 A6 關掉 Wi-Fi 那一輪。

### 5. 調整（A4）

- **調整用題組**：`dev/eval/private/aicup/tuning.jsonl`，8 題，五個階段每個至少 1 題。
  - 來源：`~/.claude/projects/-Users-hushsueh-Documents-Machine-Learning-AICUP2026/` 裡 11 個 AICUP 對話中，我自己打的訊息。只挑學生會拿去問助教的問題，不挑「commit」「跑這個」這類指令。
  - 每題的欄位：`id`、`stage`、`source`（對話檔名和時間）、`original`（原文）、`idea`、`idea_source: "synthetic"`、`question`。
  - 這裡的想法是 agent 代寫的，所以標成 synthetic，只用來調整，不能當成我的想法放進報告。
  - 用過的來源記在題組裡；A7 挑報告用的題目時要排除這些。
  - 這些對話檔在 repo 外面，開 goal 前要先給讀取權限（見第 7 點的「開始前」）。讀取被拒絕就停下來回報（停止條件 3）。
  - 11 個檔案合計約 310 MB，最大的約 100 MB。用腳本逐行讀 JSON，只抽出我打的文字訊息，存成候選清單；不要把整個檔案讀進對話。
- **Claude 對照**：每題開一個新的 subagent，只給它想法和問題，不給段落，並要求它不讀檔、不用工具，模擬學生直接問 Claude。
  - 只在基準那一輪產生一次，之後每一輪都沿用同一份回答，避免 Claude 那一側的變動混進比較。
  - 依 [0002](0002-frontier-model-boundary.md)，每次使用都記錄模型、日期和用途，寫在結果檔的 `meta`。
- **評審**：另開一個新的 subagent，給它問題、兩邊的回答、相關段落，逐題就四個面向判斷 AI TA 較好、一樣或較差，每項附一句理由。四個面向是：給答案還是引導、學生自己的思考、正確性與貼合 AI CUP、實際幫助。兩邊的回答以 A／B 呈現，順序隨機。
- **程式量測**：回答時間和字數的中位數、Output Check 擋下的次數、出處編號是否有效。
- **調整流程**：
  1. 先跑一次基準。
  2. 挑最常見的失敗，一次只改一個元件（提示詞、層級指示、範例、檢索段數、知識清單、參數），然後重跑。
  3. **保留的條件**：四個面向合計的（較好題數 − 較差題數）比上一個保留的版本多至少 2，「正確性與貼合 AI CUP」的較差題數沒有增加，而且測試都通過。
  4. 至少做 1 輪，最多 3 輪；有一輪沒有達到保留條件就停。
  5. 每一輪都記在 [EXPERIENCE.md](../../dev/harness/EXPERIENCE.md) 新開的「A 線」一節。EXPERIENCE.md 是公開的，所以只寫改了哪個元件、彙總數字和題目 ID，不寫題目、回答或段落原文。

### 6. 交付與保密

- **保密界線**：AI CUP 的資料受 AIdea 保密條款限制。以下公開的檔案一律不能出現評分工具包原文、資料統計（數量、影像檔名、md5）和排行榜分數：
  - `dev/harness/**`（包括 EXPERIENCE.md）、程式碼、測試
  - `docs/**`、`README*`、`data/knowledge/aicup.json`
  - `reports/` 底下的公開報告
  - commit 訊息
- **不算保密內容**：這個 repo 和 AICUP2026 的文件路徑（例如 `AICUP2026/docs/competition.md`），以及 AI TA 自己的量測，例如檢索命中數、回答時間和字數的中位數、測試數量。
- **只留本機**：`dev/eval/private/aicup/`（題組、結果、goal 期間的對話紀錄）、`data/logs/tutor/`、`data/index/aicup.sqlite`、`reports/private/`（新增到 `.gitignore`）。所有帶 `--kb aicup` 的指令，輸出都寫到 `dev/eval/private/aicup/`，不寫到公開的 `dev/eval/runs/`。
- **commit 前的掃描**：A1 新增 `dev/tools/nda_scan.py`，掃描已經 staged 的檔案。
  - 掃描項目：32 位十六進位字串；影像檔名（`.jpg`、`.png` 等副檔名）；`AICUP2026/submissions/LOG.md` 裡出現過、小數點後至少 4 位的數字；和評分工具包 README 相同的任何 30 個字元。
  - 腳本執行時才去讀 LOG.md 和工具包 README，腳本本身不含保密內容。
  - 結果印出「nda_scan: 0 matches」，或列出每一筆的檔案、行號和類型。
  - goal 期間每次 commit 前都要跑一次，把結果行當證據印出來；有符合的就修掉，修不掉就是停止條件 2。
- **第 1 階段**：
  - 建置報告：`reports/<日期>-aicup-tutor-build.md` 和 `.zh-TW.md`，公開，日期用 A5 寫草稿的那天。
    - 章節：怎麼跑；提示詞和範例的設計與理由；RAG 的資料、切段、檢索（附檢索檢查的命中數）；提示層級和 Output Check 怎麼運作；遇到的問題和解法；限制。
    - 影片連結先留 `<!-- VIDEO LINK -->`，A6 補上。
  - 影片腳本：`reports/private/aicup-tutor-video-script.md`。每個計分功能各一個鏡頭：先說想法再提問、More hints 1→2→3、New question 歸零、硬要完整程式被擋下並改寫、紀錄檔和 `tutor-verify`、出處、關掉 Wi-Fi 還能用。
- **第 2 階段**：
  - 報告用題組：`dev/eval/private/aicup/reported.jsonl`。五個階段各至少 2 題，排除調整用的來源。想法由我寫，兩邊用一模一樣的措辭。
  - AI TA 那一側（2026-12-11 補記）：我自己在網頁的引導分頁問，存在交件紀錄 `data/logs/tutor/turns.jsonl`；同一批提問也當五個階段的使用紀錄。
  - Claude 那一側：我自己在新開的 claude.ai 對話裡問，匯出到 `../AICUP2026/records/stage2-claude/`。
  - 11 個 AICUP Claude Code 對話原檔照原樣複製到 `../AICUP2026/records/claude-code/`，只新增、不修改。
  - 分析和心得：`reports/private/<日期>-aicup-tutor-comparison.md` 和 `.zh-TW.md`。心得由我自己寫，agent 只檢查字數，和有沒有寫出想法怎麼改變。
  - 交件：報告定稿、兩邊紀錄、分析和心得的副本放 `../HW4-AI_TA_Building/`（2026-12-11 補記）。

### 7. goal 的執行規則

- **goal 區段是 A1–A5**。區段內每一步的完成標準都通過，就直接做下一步，不用等確認；做完 A5 或遇到停止條件就停。區段外的步驟照 CLAUDE.md 的原則，一步一步做。
- **開始前（我做）**：
  1. A0 的改動已經 commit，工作區是乾淨的。agent 開始時發現有未 commit 的改動，就停下來回報，不要併進 A1 的 commit。
  2. Ollama 已經開著，`qwen3.5:9b` 和 `qwen3-embedding:0.6b` 都在。agent 不啟動、也不重啟 Ollama。
  3. 給新的工作階段讀取權限：`../AICUP2026/` 和 `~/.claude/projects/-Users-hushsueh-Documents-Machine-Learning-AICUP2026/`。桌面 app 用「加入資料夾」，CLI 用 `--add-dir`。
  4. 權限模式選 auto，這是官方建議的無人看管做法。
- **證據要印在對話裡**：`/goal` 的評審只看對話，所以每一步結束時，都要印出「完成標準 → 證據」清單，包括執行的指令和關鍵輸出，例如測試的總結行（`Ran N tests … OK`）、檢索命中數、`offline_check` 的結果行、`nda_scan` 的結果行、新檔案清單。
- **最後一則訊息**：對話很長時會自動壓縮，早期印過的證據可能被摘要掉。所以最後一則訊息要把 A1–A5 完整的「完成標準 → 證據」表重印一次。
- **停止報告**：寫明是第幾號停止條件、卡在哪一步的哪一項、試過什麼、需要我決定什麼，並貼出原始輸出。
- **commit**：每一步結束在本機 commit 一次，不 push。commit 前看 `git status`，確認沒有只留本機的路徑，並跑 `nda_scan`。
- **斷網檢查**：goal 裡跑的是連著網路的監看版，PASS 的定義見第 4 點。關掉 Wi-Fi 的那一輪要我自己來，因為網路一關，Claude Code 也會斷線，所以排在 A6。
- **停止條件**（停下來寫停止報告，不要用猜的）：
  1. 需要這份紀錄沒涵蓋的決定，而且選錯很難回復，例如改期中複習的行為或改資料夾規則。
  2. 不確定某段內容會不會把保密資料寫進公開的檔案。
  3. 必須修改 `records/` 或 `../AICUP2026/` 才能繼續。
  4. 同一個完成標準，連續三種修法都過不了。
  5. Ollama 或模型不能用。
  6. 沒改到相關程式，現有測試卻壞掉。
- **不能做的事**：push；刪除不是這一步產生的檔案；改期中複習的行為。安裝套件照 CLAUDE.md 的做法（在上層 `uv add`，同時更新 `requirements.txt`）。

## 完成標準

| 步驟 | 完成標準 |
|---|---|
| A1 | `aicup.json` 和 `aicup.sqlite` 建好；`embed --kb aicup` 用 `truncate: false` 跑完沒有錯誤，並印出最長段落的字數；重建課程索引後段落數仍是 782、段落 ID 不變。檢索題 10 題（五類各 2 題，agent 起草、標 `draft`）先印出 ID、類別、gold，再跑檢索：前 5 名命中至少 8 題，而且每一類至少命中 1 題。大檔案的處理寫在 `aicup.json` 的 `notes`。`nda_scan.py` 和它的測試建好，結果是 0 matches |
| A2 | 第 3 點的 6 個檔案都在。範例至少 3 段，涵蓋三種情境。公開檔案沒有保密內容，也沒用題組的題目 |
| A3 | 測試全部通過（`PYTHONPATH=dev/src ../.venv/bin/python -m unittest discover -s dev/tests`），包含新的測試和原本的測試。用實際模型跑 `tutor-ask --more 2` 一次，印出三層回答。用一個要求完整程式的問題測 Output Check；模型沒有寫長程式時，照第 4 點把測試用的回答送進檢查，看得到擋下、改寫或退路。這些實測都寫到 `dev/eval/private/aicup/runs/` 的紀錄；`tutor-verify --log` 對這份紀錄是結束碼 0，對改掉一行的複本是 1。連網監看版的 `offline_check` 依第 4 點的定義是 PASS，而且包含新的三步 |
| A4 | 基準和每一輪改動都有結果檔，放在 `dev/eval/private/aicup/runs/`。EXPERIENCE.md 的 A 線一節記了每一輪的改動、四個面向的判定、時間和字數的中位數，以及保留或不保留的理由。至少 1 輪 |
| A5 | 建置報告英文和中文草稿、影片腳本都在。公開的報告沒有保密內容。plan.md 的進度已更新 |
| A6–A9 | 見 plan.md 第 4 節 |

## 理由

- 和期中複習共用核心：計分的五個項目裡，RAG、呼叫模型、網頁都已經有了，新寫的只有層級、檢查、紀錄三個小元件。另開一個 repo 只會重複。
- 用自己的 repo 當知識和用途：比賽已經結束，而那個 repo 有很多部分是 Claude Code 寫的，讀懂它是真的有需要的學習。也符合教授說的個人化：用自己的資料，AI TA 才會跟別人不一樣（Week 2）。
- 「我的想法」由程式強制、層級由程式計數、檢查由程式執行：照投影片「提示詞決定語氣，程式負責規則」的原則；這個專案在第 5 步也發現，只靠提示詞，9B 不會穩定照做（EXPERIENCE.md 改動 11）。
- 調整用題組和報告用題組分開：和 0006 的 dev／test 分法是同一個原則，避免報告的比較結果偏樂觀。
- goal 只涵蓋 A1–A5：A6–A9 需要我自己的判斷、想法和操作（關 Wi-Fi、錄影、寫想法和心得、問 claude.ai），agent 代做就失去了這些評分項目的意義。
