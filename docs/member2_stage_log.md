# Member 2 工作紀錄

## 2026-12-05: wrapper validation and retrieval-through-fusion timing

- The unmodified corrected wrapper completed one full run per held-out split with exit status 0. Both RRF verifications passed, and both outputs matched prior rankings and saved scores. Evidence: `results/member2-wrapper-validation-v2/`; complete raw runs are Git-ignored.
- Per-query in-process BM25 + dense + RRF timing was measured for every query across three trials per split. All 3,915 rankings matched previous RRF references. Data and manifests are under `results/member2-online-timing-v1/`; checksums, coverage, per-stage sums and summaries were independently verified by `scripts/verify_online_timing.py`.
- See `docs/member2_online_timing.md` for exact commands, warm-up and latency boundaries. Other applications were active and swap usage was high: results are not controlled-load or full QA/service latency.

## 2026-12-05: repeated held-out stage timing

- Repeated the complete BM25, dense, and offline RRF runs three times on SciFact test and QASPER dev; independently rechecked all six RRF runs. Saved stage timings and run checksums in `results/member2-heldout-timing-v1/`; complete rankings and logs remain in the Git-ignored `runs/member2-heldout-timing-v1/`.
- Commands, configuration, per-trial summary, comparison method and limitations are documented in `docs/member2_pipeline_benchmark.md`. This is not a measured end-to-end or controlled-load experiment.
- The orchestration script was edited while active and exited with an error after the six runs had been produced. The six outputs were independently revalidated and the environment end record was collected afterward. The spurious console claim of a fourth QASPER trial was not a real run.
- A separate full-data wrapper validation was stopped during SciFact dense retrieval because swap usage rose to approximately 15 GB. Partial validation outputs are not benchmark results; the modified wrapper is syntax-checked but has not completed a subsequent full run.

## 階段 1 — Development 交接資料（2026-12-05）

- 已建立本機 `runs/member2-development-handoff.zip`，約 40 MB；壓縮檔完整性檢查通過。
- 已重新驗證 QASPER train 2,593 個 queries / 259,300 筆 RRF 排名，以及 SciFact train 809 個 queries / 80,900 筆排名；checksum、coverage、分數與順序吻合。
- 未傳送給隊友。壓縮檔不含完整 indexes 或程式碼；程式碼版本為 GitHub commit `90d1a65`。

## 階段 2 — 最終設定

- 2026-12-05：依使用者表示可自行決定，記錄所選設定於 `docs/member2_final_settings.json`：BM25 和 dense 各取前 100、RRF k=60／輸出前 100、dense BGE-M3 float16/MPS；reranking 交接使用前 50 筆，不足時全給、空結果不得虛構。下游是否遵守此介面尚未驗證。
- 這個確認在 held-out retrieval runs 產生後才做；設定是 run 前選定的 development 設定，但不得描述成事前完成的全組 freeze。未根據 held-out 品質分數調參或評分。

## 階段 3 — Timing

- PACE job `7575321` 原本 PENDING；依使用者要求不在 PACE 執行，已取消。接續以本機工作為準。
- 既有 RRF latency 僅為離線 fusion；Mac BM25 與 PACE dense 不應直接比較為同硬體 timing。
- 已在同一台 Mac 依序跑完兩個 train splits 的 BM25、dense float16 和 RRF，兩份 RRF 均通過獨立驗證。統一使用 nearest-rank、每題一筆 latency 計算；結果及限制見 `docs/member2_local_timing.md`。這是一次 development 測量，並非控制負載、重複實驗或 final timing。

## 階段 4 — Held-out 資料準備（未進行最終評估）

- QASPER dev：已處理 281 篇、14,176 chunks、1,005 questions；646 題 evidence 全部可映射。SciFact test：8,424 chunks、300 queries、339 qrels。
- `runs/validation-qasper-dev.json` 和 `runs/validation-scifact-test.json` 的來源、checksum、ID、join 及 split 結構檢查通過；這不是 retrieval 或 QA 評估。
- QASPER train/dev 有 58 個完全相同的問題文字；SciFact train/test 有 2 個。兩者 query ID 都不重疊。應向 Member 4 說明，勿將其解讀為資料污染已排除。
- 使用者要求先執行 held-out；已於本機執行，採用既有 development 設定，不在 held-out 上調參。檔案路徑保留 `provisional` 名稱；之後使用者已確認選用設定，確認時間見階段 2。
- SciFact test 暫定 BM25、dense、RRF 已完成，300 queries / 30,000 RRF rows 通過 checksum、coverage、分數及排序驗證。Dense index 是在確認 train/test corpus 的 SHA-256 完全一致且 index 內容校驗後複製，test manifest 保留來源及 provenance；沒有重做 embedding。
- QASPER dev 暫定 BM25、dense、RRF 已完成，1,005 queries / 100,500 RRF rows 通過 checksum、coverage、分數及排序驗證。索引包含 14,176 chunks，以 float16/MPS、batch 1 建立；編碼耗時 987.8 秒。
- 兩個 split 的結果位置是 `runs/qasper-dev-provisional/` 和 `runs/scifact-test-provisional/`；QASPER corpus/queries 在 `data/processed/qasper/dev/`，SciFact 在 `data/processed/scifact/test/`。完整命令見 `scripts/local_heldout_provisional.sh`。結果未經 retrieval quality 或 QA evaluator 評分。
- 已建立 `runs/member2-heldout-provisional.zip`，內容包含上述 runs、processed data、標註、index manifests、結構驗證報告和相關腳本；解壓完整性檢查通過。未包含大型實際 index 或完整 repository，尚未傳給隊友。
- 這批設定是執行前選定的 development 預設，但尚未取得團隊確認。不要依 held-out 結果反覆調參；如設定需修改，先與隊友討論評估有效性及重跑協定。

## 階段 5 — 文件與交接準備

- README 已修正：兩個 train corpus 的低記憶體 indexing 與 retrieval 已在本機完成；float16 與 float32 不應混同。
- 已新增 `docs/member2_local_timing.md` 和 `scripts/local_timing_member2.sh` 作為 development timing 指引；實際結果位於被 Git 忽略的 `runs/local-timing-member2-v1/`，尚未傳送。
- 已建立 `runs/member2-timing-update.zip`，包含這批 runs、相關文件與 timing scripts，壓縮完整性檢查通過；尚未傳送。
- 既有架構圖是規劃系統圖，尚待與團隊最終系統核對；held-out runs 已存在，但未經品質評分，尚不能完成最終報告數字到結果檔的索引。
- 之後依使用者決定記錄設定並建立 `runs/member2-complete-handoff.zip`（約 73 MB），整合 train、held-out、timing runs、processed inputs、標註及 manifests；壓縮檔檢查通過，不含大型 indexes。尚未實際傳送，且壓縮檔內的此工作紀錄為建立當下的版本。

## 階段 6 — 報告與個人提交

- 已有 `docs/member2_report_evidence.md` 作事實及引用檢查清單；未撰寫可提交的實質報告段落，也未代替使用者確認 AI 使用聲明。
- 完整報告審閱、交給 Member 4、確認 Canvas 繳交以及個人 team dynamics form 均尚未完成。
