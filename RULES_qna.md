# Samsung AI System Challenge 26/27 — Q&A 정리 (RULES_qna.md)

- 작성일: 2026-12-05 (조사 시점 기준 스냅샷)
- 조사 범위
  - `https://github.com/AISystemChallenge/2627` — Issues: **0건** (open/closed 모두), Discussions: **비활성화**. 즉 벤치마크 저장소 자체에는 Q&A 스레드가 없다.
  - 조직 내 다른 저장소 전체 확인: `2025`, `2025_cechallenge_data`, `submission-guide`, `AISystemChallenge.github.io` — Issues 모두 0건.
  - **실제 Q&A 위치**: 공식 홈페이지 `https://aisystemchallenge.github.io/qna/` 페이지가 giscus로 연결된
    GitHub Discussion **`AISystemChallenge/AISystemChallenge.github.io` Discussions #1 "qna/"** (카테고리 Q&A).
    URL: <https://github.com/AISystemChallenge/AISystemChallenge.github.io/discussions/1>
    - 조직 내 유일한 Discussion (totalCount=1). 최상위 댓글 9개 + 답글 전부(100개 단위 페이지네이션, 추가 페이지 없음)를 GraphQL API로 읽음.
    - 사무국 계정: `AISystemChallenge` (authorAssociation=OWNER). 참가자 계정: minjaechoics, AutoclickerI, ycy9906, yskim3271, minsusun, viokorea.
  - README.md (`AISystemChallenge/2627`, 커밋 ef2c45b "first commit", 2026-12-01) 한/영 섹션.
  - 홈페이지 `rules.md` (최종 수정 2026-12-04 14:00 KST — Q&A 답변 내용이 반영됨), `challenge.md`, `submission-guide/README.md`, `client/bench.py`, `client/sample_workloads.py`, `submissions/team_vllm/`.
- 스레드 번호 표기: Discussion은 하나(#1)이므로 아래에서는 각 댓글의 `discussioncomment-<id>` 로 구분한다. 시간은 GitHub API의 UTC 값 (KST = UTC+9).

---

## 0. 스레드 목록 (시간순)

| # | 댓글 ID | 작성자 | 일시 (UTC) | 요지 |
|---|---|---|---|---|
| 1 | 20047171 | minjaechoics | 2026-12-01 08:17 | 등록 Webhook 403 오류 |
| 1-r | 20065528 | **사무국** | 2026-12-01 22:25 | n8n 링크로 재등록 안내 |
| 2 | 20069401 | AutoclickerI | 2026-12-02 02:55 | 평가 규칙 5문항 (시나리오/SLO/MTP/메모리/Baseline) |
| 2-r1 | 20070645 | AutoclickerI | 2026-12-02 04:14 | 추가 2문항 (cold/warm, 기동시간) |
| 2-r2 | 20071707 | **사무국** | 2026-12-02 05:15 | 7문항 일괄 답변 |
| 2-r3 | 20071958 | AutoclickerI | 2026-12-02 05:26 | 8번: 짧은 출력(4~6토큰) TPOT 하한 여부, Baseline 설정 |
| 2-r4 | 20072948 | **사무국** | 2026-12-02 06:31 | "명확하지 않아 답변 어려움" |
| 3 | 20099418 | ycy9906 | 2026-12-03 05:07 | 제출 방식(release 직접 생성?), calibration 파일 |
| 3-r | 20104823 | **사무국** | 2026-12-03 09:44 | 직접 생성 X / calibration 허용 |
| 4 | 20121513 | yskim3271 | 2026-12-03 23:00 | `--read-only`/`--user`/shm/CPU, 드라이버 버전, 실패 피드백 |
| 4-r | 20127862 | **사무국** | 2026-12-04 05:06 | 1-1 적용 안 함 / 3 일부 확인 가능 |
| 5 | 20127248 | **사무국** (공지) | 2026-12-04 04:25 | 주요 문의 10항 종합 안내 (Rules 반영) |
| 6 | 20127316 | yskim3271 | 2026-12-04 04:29 | ROUGE-L vs ROUGE-Lsum |
| 6-r | 20128178 | **사무국** | 2026-12-04 05:26 | ROUGE-Lsum F1 적용 |
| 7 | 20129957 | minsusun | 2026-12-04 07:01 | 리더보드 점수가 어느 제출본인지 |
| 7-r | 20130524 | minsusun | 2026-12-04 07:30 | SLO metric 수집·계산 과정 |
| 8 | 20130822 | viokorea | 2026-12-04 07:45 | 접수 후 팀원 등록/변경 |
| 9 | 20135718 | AutoclickerI | 2026-12-04 11:45 | INT8 attention activation / block-sparse·eviction / 무손실 패킹·cudaHostAllocMapped |

**2026-12-05 기준 미답변**: #7, #7-r, #8, #9.

---

## 1. 평가 / SLO

### [#2 → 2-r2] AutoclickerI 질문 (20069401, 2026-12-02 02:55 UTC) / 사무국 답변 (20071707, 05:15 UTC)
- URL: https://github.com/AISystemChallenge/AISystemChallenge.github.io/discussions/1#discussioncomment-20071707
- 질문 2 (원문):
  > 2. **SLO 판정 방식**: TTFT/TPOT 임계값은 요청마다 적용하나요, 아니면 평균이나 특정 백분위수(예: P99)에 적용하나요? 또 임계값의 기준인 "오프라인 단독 실행" 값은 Baseline 시스템에서 측정한 값인가요, 각 참가팀 서버에서 측정한 값인가요?
- 질문 6 (추가, 20070645, 04:14 UTC):
  > 6. **단독 실행(Single Run) 조건**: SLO 기준값을 재는 단독 실행은 요청을 시나리오 순서대로 하나씩 보내 prefix cache가 이어지는(warm) 조건인가요, 아니면 요청마다 빈 cache(cold)에서 재나요? 같은 책의 후속 질문은 이 차이로 TTFT가 수십 배 달라집니다.
- 사무국 답변 (verbatim):
  > 2. SLO 충족 여부는 개별 요청 단위로 판정하며, TTFT 및 TPOT의 SLO 임계값은 Baseline 시스템의 단독 실행 측정값을 기준으로 설정됩니다.
  >
  > 6. SLO 임계값은 각 요청에 대해 이전 요청의 Prefix Cache가 재사용되지 않는 Cold 조건에서 측정합니다.

### [#2-r3 → 2-r4] 짧은 출력의 TPOT (20071958, 2026-12-02 05:26 UTC) / 사무국 (20072948, 06:31 UTC)
- URL: https://github.com/AISystemChallenge/AISystemChallenge.github.io/discussions/1#discussioncomment-20072948
- 질문 (verbatim):
  > 8. **짧은 출력의 TPOT**: 출력이 4~6 토큰인 요청(fill-in-the-blank 등)은 단독 실행에서 보이는 텍스트가 거의 한 번에 스트리밍되어 TPOT=(완료−첫 토큰)/(토큰 수−1)이 1 ms 미만으로 측정됩니다(샘플에서 0.0~1.5 ms). 이 경우 임계값이 수 ms 이하가 되어 부하 중 디코드 한 스텝만 끼어도 초과합니다. 이런 요청의 TPOT 임계값에 하한이 있거나 판정에서 제외되나요? 또 기준이 되는 Baseline 시스템은 예시 제출(`submissions/team_vllm`, vLLM 0.34, BF16 KV)과 같은 설정인가요?
- 사무국 답변 (verbatim, 전문):
  > 안녕하세요. AI System Challenge 사무국 입니다.
  >
  > 문의하신 내용이 명확하지 않아 구체적인 답변을 드리기 어렵습니다.
  > 대회 참가 및 문제 해결에 필요한 사항은 홈페이지와 앞선 질의에 대한 답변을 참고해 주시기 바랍니다.
  > 세부 평가 기준 및 평가 환경에 대해서는 추가 안내가 어려운 점 양해 부탁드립니다.
  >
  > 감사합니다.
  > Samsung AI System Challenge 사무국 드림
- 메모: TPOT 하한/제외 여부, Baseline이 `team_vllm` 설정과 동일한지 — **모두 미답변(사실상 거절)**.

### [#5] 사무국 종합 공지 (20127248, 2026-12-04 04:25 UTC) — SLO 관련 항목
- URL: https://github.com/AISystemChallenge/AISystemChallenge.github.io/discussions/1#discussioncomment-20127248
- verbatim:
  > **1. SLO 판정:** TTFT·TPOT 임계값 산정에 사용되는 단독 실행(Single Run) 측정 기준은 무엇인가요?
  > → 사무국 Baseline 측정값을 기준으로 하며, 제출 컨테이너도 동일 서버에서 실행됩니다.
  >
  > **2. SLO 판정:** SLO 임계값은 어떤 단위로 적용되나요?
  > → 개별 요청 단위로 적용됩니다.
  >
  > **6. 실행 환경:** 컨테이너 준비 및 개별 요청의 제한 시간은 어떻게 되나요?
  > → 기존 Q&A를 참고해 주시기 바랍니다.
- 메모: "개별 요청의 제한 시간"에 대해 '기존 Q&A 참고'라고 했으나, 기존 Q&A에는 **컨테이너 준비 15분**만 있고 개별 요청 timeout 수치는 없다.

### [#7-r] minsusun (20130524, 2026-12-04 07:30 UTC) — 미답변
- URL: https://github.com/AISystemChallenge/AISystemChallenge.github.io/discussions/1#discussioncomment-20130524
- 질문 (verbatim):
  > SLO metric 계산이나 수집은 어떻게 되나요? SLO metric이 수집되고 계산되는 과정이 궁금합니다.
- 사무국 답변: **없음 (2026-12-05 기준)**.

---

## 2. 정확도 / Baseline

### [#2 → 2-r2] Baseline 점수 (20069401 / 20071707)
- 질문 5 (verbatim):
  > 5. **Baseline 점수**: 정확도 판정에 쓰는 Baseline ROUGE 점수는 쿼리별로 미리 측정해 고정한 값인가요?
- 사무국 답변 (verbatim):
  > 5. 정확도(Accuracy)는 개별 요청 단위로 평가합니다.
- 메모: "미리 측정해 고정한 값인지"는 직접 답하지 않음.

### [#5] 종합 공지 — 정확도 편차
- verbatim:
  > **3. 정확도 판정:** 동일한 모델과 실행 옵션에서 정확도 편차가 발생하는 경우, 어떻게 판정하나요?
  > → 해당 특성을 고려하여 테스트셋을 구성합니다.

### [#6 → 6-r] ROUGE-L vs ROUGE-Lsum — yskim3271 (20127316, 2026-12-04 04:29 UTC) / 사무국 (20128178, 05:26 UTC)
- URL: https://github.com/AISystemChallenge/AISystemChallenge.github.io/discussions/1#discussioncomment-20128178
- 질문 (verbatim):
  > 개정된 규칙 페이지(`rules.md`)에는 정확도 지표가 **`ROUGE-L F1 Score`** 로 변경되어 있으나, 공개 벤치마크 저장소(`AISystemChallenge/2627`)의 `README.md`와 `client/sample_workloads.py`(147행)는 기존대로 `rouge_score`의 **`rougeLsum` (ROUGE-Lsum F1)** 을 사용하고 있습니다.
  >
  > 1. 실제 평가에서는 개정된 규칙대로 **`rougeL` (ROUGE-L F1)** 이 적용되는지, 아니면 공개 클라이언트와 동일한 **`rougeLsum` (ROUGE-Lsum F1)** 이 적용되는지요?
  > 2. `rougeL`이 적용된다면, 공개 클라이언트의 `RougeScorer(["rougeLsum"], use_stemmer=False)`에서 지표만 `"rougeL"`로 바꾼 기준과 동일한지요?
- 사무국 답변 (verbatim):
  > 평가에는 ROUGE-Lsum F1이 적용됩니다. 해당 내용은 홈페이지의 대회 규정(Rules)에 반영하였습니다.
- 메모: 현재 rules.md는 "ROUGE-Lsum F1"로 수정됨. 2627 README의 "평가 기준" 섹션은 여전히 "ROUGE-L F1 Score"로 남아 있음(워크로드 섹션은 ROUGE-Lsum). 샘플 코드: `RougeScorer(["rougeLsum"], use_stemmer=False)`, en_sum은 gold 목록 중 max.

---

## 3. 메모리 상한 / UVM / Offload

### [#2 → 2-r2] 24GiB 적용 방식, 호스트 메모리 (20069401 / 20071707)
- 질문 4 (verbatim):
  > 4. **메모리 상한 적용과 호스트 메모리**: GPU 메모리 24GiB 상한은 어떻게 적용하고 측정하나요(나머지 메모리를 미리 점유, nvidia-smi 주기 측정 등)? 그리고 CPU offload에 쓸 수 있는 컨테이너의 호스트 메모리 한도는 얼마인가요?
- 사무국 답변 (verbatim):
  > 4. GPU 메모리 24GiB 상한의 적용 방식은 공개하지 않습니다. 컨테이너에서 사용 가능한 호스트 메모리 한도는 512GiB입니다.

### [#5] 종합 공지 — 메모리
- verbatim:
  > **4. GPU 메모리 상한:** GPU 메모리 24GiB 상한은 어느 범위까지 적용되나요?
  > → 모든 실행 과정에 적용됩니다.
  >
  > **5. 실행 환경:** Docker 실행 옵션 및 자원 사용 한도는 어떻게 되나요?
  > → CPU 메모리 및 shm 한도는 512GiB입니다.
  >
  > **10. 허용 범위:** BF16 토큰 임베딩 테이블을 CPU 메모리에 저장하고 필요한 벡터만 GPU로 전송하는 방식이 허용되나요?
  > → 허용됩니다.

### [#9] AutoclickerI (20135718, 2026-12-04 11:45 UTC) — 질문 3 (cudaHostAllocMapped) — 미답변
- URL: https://github.com/AISystemChallenge/AISystemChallenge.github.io/discussions/1#discussioncomment-20135718
- 질문 (verbatim):
  > 3. **기동 시 읽기 전용 `/model` 기반 무손실 인덱싱·패킹 및 `cudaHostAllocMapped`**: 읽기 전용 `/model`의 BF16 가중치만 사용하여 서버 기동 시(평가 데이터에 무관하게) 무손실 압축/패킹(예: Zip/Huffman 또는 exact argmax 판별용 저랭크 잔차 인덱스)을 생성해 곱셈 전 비트-동일한 BF16 연산 결과(또는 100% 동일한 greedy `argmax`)를 보장하는 것과, vLLM `--cpu-offload-gb`처럼 UVM/managed memory가 아닌 명시적 pinned host memory 매핑(`cudaHostAllocMapped`)을 사용하는 것이 허용되는지요?
- 사무국 답변: **없음 (2026-12-05 기준)**.
- 관련 규정(rules.md 금지): "GPU 메모리 상한 우회: UVM/managed memory, 별도 프로세스에 메모리 은닉 등".

---

## 4. 허용 / 금지 기법 (speculative decoding, MTP, 양자화, 커널 등)

### [#2 → 2-r2] MTP speculative decoding (20069401 / 20071707)
- 질문 3 (verbatim):
  > 3. **MTP speculative decoding**: Qwen3.5-9B 체크포인트에 포함된 MTP head(`mtp_num_hidden_layers=1`)로 speculative decoding을 하는 것이 "별도 draft/proxy 모델 도입"에 해당하나요? 지정 모델의 weight만 쓰고, greedy 검증이라 원칙적으로 출력이 같습니다.
- 사무국 답변 (verbatim):
  > 3. 지정 모델의 체크포인트에 포함된 MTP를 활용한 Speculative Decoding은 허용됩니다.

### [#5] 종합 공지 — 허용 범위
- verbatim:
  > **9. 허용 범위:** 별도 Draft 모델 없이 해당 요청의 프롬프트나 출력에서 추출한 후보 토큰을 지정 모델로 검증하는 방식이 허용되나요?
  > → 허용됩니다.
  >
  > **10. 허용 범위:** BF16 토큰 임베딩 테이블을 CPU 메모리에 저장하고 필요한 벡터만 GPU로 전송하는 방식이 허용되나요?
  > → 허용됩니다.
- 메모: 9번은 n-gram / prompt-lookup 류 self-speculative 기법 허용으로 해석됨.

### [#3 → 3-r] Calibration 파일 — ycy9906 (20099418, 2026-12-03 05:07 UTC) / 사무국 (20104823, 09:44 UTC)
- URL: https://github.com/AISystemChallenge/AISystemChallenge.github.io/discussions/1#discussioncomment-20104823
- 질문 (verbatim):
  > 2. Calibration 파일: 일부 KV cache 압축 기법은 모델별 오프라인 calibration 통계 파일이 필요합니다. 평가 데이터와 무관한 공개 일반 데이터로 만든 파일을 Docker 이미지에 포함해도 "평가 문제에 의존한 사전 계산" 금지에 해당하지 않나요?
- 사무국 답변 (verbatim):
  > 2. Calibration 파일: 허용됩니다.

### [#9] AutoclickerI (20135718, 2026-12-04 11:45 UTC) — 질문 1, 2 — 미답변
- 질문 (verbatim, 한국어 부분):
  > 1. **Attention 내부 런타임 Activation INT8 연산 (`QK^T` / `PV`)**: 모델의 모든 weight는 BF16으로 고정 유지하고, 모든 토큰의 KV를 캐시에 저장한 상태에서, Prefill Attention 내부의 런타임 activation `Q`, `K`(및 softmax 확률 `P`)만 동적으로 INT8 양자화하여 SM80 INT8 Tensor Core (`mma.sync.aligned.m16n8k32.s8`)로 `QK^T`를 계산한 뒤 softmax 전에 역양자화하는 방식이 Stage 1에서 허용되는지요? (정확도 95%/60% 기준 충족 시)
  > 2. **Training-free 동적 Block-Sparse Prefill 및 후기 레이어 토큰/KV Eviction**: 추가 학습·가중치 수정 없이, 모든 토큰의 KV를 기록·보관하고 프롬프트 마지막 4,096 토큰(질문 구간)과 디코드 전체는 100% Dense로 유지하면서, 긴 프롬프트 중간(mid-book)에 대해서만 동적 block-sparse prefill attention을 적용하거나(또는 초기 레이어에서 전체 프롬프트를 처리한 뒤 후기 레이어에서만 동적 토큰/KV eviction을 수행하는 방식)가 허용되는 KV/eviction/attention 최적화에 해당하는지요? (정확도 95%/60% 기준 충족 시)
- 영어 부분 (verbatim):
  > 1. **Runtime activation INT8 inside attention (`QK^T` / `PV`)**: While keeping all model weights frozen in BF16 and storing all tokens' KV entries, is it permitted in Stage 1 to dynamically quantize runtime attention activations `Q`, `K` (and optionally `P`) to INT8 inside attention to run SM80 INT8 Tensor Core `mma.sync` for `QK^T` and dequantize logits before softmax (assuming official 95%/60% ROUGE thresholds are met)?
  > 2. **Training-free dynamic block-sparse prefill & late-layer token/KV eviction**: Without any extra training or weight changes, while writing/retaining all tokens' KV and keeping the final 4,096-token question suffix and all decode steps 100% dense, is training-free dynamic block-sparse mid-book prefill (or dynamic late-layer token/KV eviction after full early-layer prompt processing) permitted under KV/eviction/attention backend optimization (assuming official 95%/60% ROUGE thresholds are met)?
  > 3. **Startup lossless indexing/packing from read-only `/model` & `cudaHostAllocMapped`**: Using only the read-only BF16 `/model` at server startup (independent of evaluation inputs), is it permitted to build lossless weight packing (e.g., Zip/Huffman with bit-exact BF16 reconstruction) or exact mathematical pruning indices (e.g., `lm_head` Cauchy-Schwarz index guaranteeing bit-exact greedy `argmax`), and to read host-offloaded pinned memory via explicit `cudaHostAllocMapped` (non-UVM/non-managed memory)?
- 사무국 답변: **없음 (2026-12-05 기준)**.

---

## 5. 환경 (GPU, RAM, shm, 네트워크, readiness, timeout, 드라이버)

### [#2-r1 → 2-r2] 서버 기동 시간 (20070645 / 20071707)
- 질문 7 (verbatim):
  > 7. **서버 기동 시간 제한**: 컨테이너 시작부터 준비 완료(`/v1/models`와 1-token 생성 성공)까지 허용 시간이 있나요?
- 사무국 답변 (verbatim):
  > 7. 컨테이너 시작부터 준비 완료까지 15분의 제한 시간이 적용됩니다.

### [#4 → 4-r] 컨테이너 실행 제약 — yskim3271 (20121513, 2026-12-03 23:00 UTC) / 사무국 (20127862, 2026-12-04 05:06 UTC)
- URL: https://github.com/AISystemChallenge/AISystemChallenge.github.io/discussions/1#discussioncomment-20127862
- 질문 (verbatim):
  > 1. **컨테이너 실행 제약 (`--read-only`, `--user`, `/dev/shm`, CPU)**:
  >    - 공식 안내의 `--cap-drop ALL` 외에 컨테이너 실행 시 `--read-only` 파일시스템이나 비루트 `--user` 옵션이 적용되는지요? (권장 base 이미지인 `vllm/vllm-openai:v0.34.0`이 기동 시 `/tmp` 및 홈 디렉터리 캐시에 쓰기를 수행하여, 쓰기 가능한 경로를 확인하고자 합니다.)
  >    - 컨테이너에 적용되는 `/dev/shm` 크기 제한 및 할당 CPU 코어 수가 있다면 알려주실 수 있는지요?
  >
  > 2. **평가 서버 NVIDIA 드라이버 버전**:
  >    - 평가 환경의 호스트 NVIDIA 드라이버 버전을 안내해 주실 수 있는지요?
  >
  > 3. **평가 실패 시 피드백 여부**:
  >    - 제출 후 평가가 오류 또는 기준 미달(정확도·SLO 등)로 무효 처리된 경우, 팀이 실패 사유나 오류 로그를 확인할 수 있는지요?
- 사무국 답변 (verbatim, 전문):
  > 안녕하세요. AI System Challenge 사무국 입니다.
  > 문의하신 사항에 대해 아래와 같이 답변드립니다.
  >
  > 1-1. 적용하지 않습니다.
  > 3. 일부 확인이 가능합니다.
  >
  > 그 외 문의사항은 홈페이지의 대회 규정(Rules)을 참고해 주시기 바랍니다.
- 메모: 1-1(`--read-only`, 비루트 `--user`) → 적용 안 함. 1-2(shm, CPU 코어), 2(드라이버)는 Rules 참고 → rules.md에 "Docker내 CPU 가용 메모리 및 shared memory: 512GiB", "Nvidia Driver Version: 590.48.01" 추가됨. CPU 코어 수는 어디에도 명시 없음(하드웨어: EPYC 7543 32코어 x2).

### [#5] 종합 공지 — 환경
- verbatim:
  > **5. 실행 환경:** Docker 실행 옵션 및 자원 사용 한도는 어떻게 되나요?
  > → CPU 메모리 및 shm 한도는 512GiB입니다.
  >
  > **6. 실행 환경:** 컨테이너 준비 및 개별 요청의 제한 시간은 어떻게 되나요?
  > → 기존 Q&A를 참고해 주시기 바랍니다.
  >
  > **7. 실행 환경:** 평가 서버의 NVIDIA 드라이버 버전은 무엇인가요?
  > → 590.48.01입니다.
  >
  > **8. 평가 결과:** 개별 제출 결과 및 평가 오류 정보를 확인할 수 있나요?
  > → 평가 오류 발생 시 오류 유형을 회신합니다.

### 참고: 샘플 클라이언트 `client/bench.py`의 timeout
- `aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600), connector=aiohttp.TCPConnector(limit=0))` — 샘플은 요청당 total 3600s. 실제 평가 클라이언트 값은 비공개.

---

## 6. 워크로드 / 도착 패턴

### [#2 → 2-r2] 비공개 시나리오 (20069401 / 20071707)
- 질문 1 (verbatim):
  > 1. **비공개 시나리오의 부하 형태**: 요청 도착 방식(샘플처럼 Poisson open-loop인지)과 도착률(req/s), stage 수, 총 요청 수를 알 수 있을까요? 샘플처럼 0.1 req/s open-loop이면 처리가 밀리지 않는 서버는 모두 QPS가 거의 같게 나와서 여쭙니다.
- 사무국 답변 (verbatim):
  > 1. 요청 도착 방식, 도착률, Stage 수, 총 요청 수 등 세부 평가 시나리오는 비공개입니다.

### 참고: 샘플 워크로드 (공개 정보)
- rules.md: "제공되는 샘플 시나리오는 InfiniteBench의 특정 태스크 일부로 ~수십만 토큰 길이의 요청을 만들어 서버로 보냅니다."
- `bench.py`: `STAGE="sample"`, `RATE_RPS=0.1`, 60 requests, Poisson(`expovariate`) open-loop, `MAX_TOKENS=1200`(en_sum), `SHORT_MAX_TOKENS=128`(en_sum_next, en_sum_blank), `temperature=0.0`, `stream=True`, 데이터 `xinrongzhang2022/InfiniteBench` `longbook_sum_eng.jsonl`.
- `sample_workloads.py` 주석: "The actual evaluation does not consider using these multiple-choice questions as they are."

---

## 7. 제출 / 레지스트리 / 일일 제한 / 등록

### [#1 → 1-r] Webhook 403 — minjaechoics (20047171, 2026-12-01 08:17 UTC) / 사무국 (20065528, 22:25 UTC)
- URL: https://github.com/AISystemChallenge/AISystemChallenge.github.io/discussions/1#discussioncomment-20065528
- 질문 요지: 등록 중 Release Webhook 연결 테스트가 `403 Forbidden / IP is not allowed to access the webhook!` (Cloudflare)로 실패.
- 사무국 답변 (verbatim):
  > 안녕하세요. AI System Challenge 사무국 입니다.
  >
  > https://aisystemchallenge.app.n8n.cloud/form/register
  >
  > 위 등록 링크로 재 등록을 부탁드립니다.
  > 감사합니다.
- 메모: 등록 폼이 Cloudflare workers URL → n8n URL로 변경됨 (challenge.md 커밋 2026-12-01 22:22 "Change the link of registration").

### [#3 → 3-r] 제출 방식 — ycy9906 (20099418) / 사무국 (20104823)
- 질문 (verbatim):
  > 1. 제출 방식: 등록 확인 메일에는 "main 브랜치에서 Release를 게시하면 제출"이라고 되어 있고, 공개 제출 안내(submission-guide)에는 "새 tag를 docker push하면 workflow가 release를 자동 생성"한다고 되어 있습니다. docker push 방식만 따르고 Release는 직접 만들지 않는 것이 맞나요?
- 사무국 답변 (verbatim):
  > 1. 제출 방식: 직접 생성하지 않는 것이 맞습니다.

### [#7] minsusun (20129957, 2026-12-04 07:01 UTC) — 미답변
- 질문 (verbatim):
  > 리더보드 점수 업데이트 이후 어떤 제출본에 대한 점수인지 알 수 있을까요?
- 사무국 답변: **없음**.

### [#8] viokorea (20130822, 2026-12-04 07:45 UTC) — 미답변
- 질문 (verbatim):
  > 안녕하세요, 팀원 관련하여 질문드립니다. 접수이후에 팀원의 등록/변경이 가능할까요?
- 사무국 답변: **없음**.

### 참고: 공식 문서상 제출 규칙 (challenge.md / submission-guide)
- challenge.md (verbatim):
  > * 성능 평가 제출은 팀당 1일 1회로 제한됩니다.<br>
  >   제출 횟수를 초과한 경우 성능 평가가 진행되지 않으며, 평가 과정에서 오류가 발생한 경우에도 제출 횟수에 포함됩니다.
  > * 성능 평가 제출 횟수는 매일 00:00(KST)을 기준으로 초기화됩니다.
  > * 1차 성능 평가 제출 마감은 2027년 1월 2일(토) 23:59:59이며, 마감 시각까지 제출된 결과 중 가장 높은 유효 QPS를 평가에 반영합니다.
  > * **리더보드 운영:** 2026년 12월 10일부터 평가 결과 공개 및 주기적 업데이트(12월 20일 이후 비공개 전환)
- submission-guide README "제출 규칙" (verbatim):
  > - **새 tag를 push하면 제출입니다.** 시험용과 제출용의 구분은 없어서 `latest`와 `aisc-registration`이 아닌 새 tag는 모두 제출입니다. workflow는 pre-release나 draft를 만들지 않고 항상 정식 release를 만듭니다.
  > - **`latest` tag는 제출하지 않습니다.** `docker push`에 tag를 붙이지 않으면 `latest`가 올라가는데, 그것이 실수로 제출이 되지 않게 하려는 규칙입니다. 항상 버전 tag(예: `v1.0.0`)를 붙이세요.
  > - **`aisc-registration` tag는 제출하지 않습니다.** `aisc-registration`은 자리표시 tag이며 제출이 아닙니다. 등록 때 link job이 패키지를 연결하려고 push하는 tag이니, 제출에는 다른 버전 tag를 쓰세요.
  > - **같은 tag를 다시 push해도 다시 제출되지 않습니다.** 그 tag의 release가 이미 있으면 workflow가 건너뜁니다. 다시 제출하려면 새 tag(예: `v1.0.1`)로 push하세요.
  > - **tag 규칙**: tag는 영문, 숫자, `_`, `.`, `-`만 쓰고 128자 이하여야 하며, 첫 글자는 영문, 숫자, `_` 중 하나입니다(예: `v1.0.0`). 규칙에 맞지 않으면 workflow가 오류로 멈추고 release를 만들지 않습니다.

---

## 8. 기타
- Q&A 페이지 안내 (qna.md): `Contact: aisys.info@samsung.com`, "대회와 관련 없는 글은 관리자에 의해 예고 없이 임의 삭제될 수 있습니다."
- 사무국 종합 공지 (#5) 말미: "상기 내용은 대회 규정 및 평가 기준을 보다 명확히 안내하기 위해 홈페이지의 Rules에도 반영하였습니다." → rules.md 2026-12-04 커밋 3건(03:59, 04:14, 05:10 UTC)으로 반영.
- 2차 발표 평가: 상위 8팀, 2027-01-17 (평창 모나용평, 컴퓨터시스템 소사이어티 동계학술대회). 최종 순위 = 1차 QPS + 2차 발표 종합.

---

## 9. README.md (AISystemChallenge/2627) 원문 발췌

### 9.1 참가팀 제출 규약 (한국어, verbatim)
> ## 참가팀 제출 규약
>
> - 인터페이스와 환경변수는 [인터페이스 규약](#인터페이스-규약)을 따릅니다.
> - **GPU 메모리는 24GiB만 사용 가능** (모델 weight 포함). vLLM의 `--gpu-memory-utilization`은 전체 메모리 대비 비율이라 그대로 두면 기동에 실패하므로, 시작 시점의 남은 메모리로 다시 계산해야 합니다.
> - CPU offload(가중치 · KV cache를 호스트 메모리로) 허용 — 컨테이너 메모리 한도 안에서
> - **제출**: 팀의 GitHub 저장소를 대회 사이트에서 한 번 등록한 뒤(저장소에 `AISystemChallenge`를 쓰기(Write) 권한 협업자로 초대하고 Releases webhook 설정), 직접 빌드한 이미지를 등록한 이름으로 `docker push ghcr.io/<owner>/<name>:<태그>` 하면 제출됩니다. `latest` 태그는 제출로 인정되지 않고, 새 태그를 push할 때마다 제출 1회로 처리됩니다. 팀당 하루 최대 1회(0시 KST 기준 초기화)입니다. 등록 절차와 자세한 내용은 [제출 가이드](https://aisystemchallenge.github.io/submission/)를 참고하세요.

### 9.2 Team Submission Rules (English, verbatim)
> ## Team Submission Rules
>
> - Follow the [Interface Contract](#interface-contract) for the interface and environment variables.
> - **Only 24GiB of GPU memory is usable** (including the model weights). vLLM's `--gpu-memory-utilization` is a ratio of the total memory, so leaving it as is makes startup fail; recompute it from the memory remaining at startup.
> - CPU offload (weights · KV cache to host memory) is allowed — within the container memory limit
> - **Submission**: after registering your team's GitHub repository once on the competition site (invite `AISystemChallenge` as a collaborator with Write permission and set up the Releases webhook), run `docker push ghcr.io/<owner>/<name>:<tag>` with the image you built yourself, under the registered name, and it is submitted. The `latest` tag is not accepted as a submission, and each new tag you push counts as one submission. Each team may submit at most once per day (reset at 00:00 KST). For the registration procedure and details, see the [Submission Guide](https://aisystemchallenge.github.io/submission/).

- **주의**: README에는 허용/금지 기법(speculative decoding, draft 모델, 양자화 등) 목록이 **없다**. 해당 목록은 홈페이지 rules.md "제한 사항 / Restrictions"에만 있음 (아래 9.5).

### 9.3 평가 기준 (한국어, verbatim)
> ## 평가 기준
>
> - **핵심 평가 원칙**: 정확도와 응답 지연시간에 대한 최소 품질 기준을 보장하면서, 해당 조건을 충족하는 시스템 중 비공개 LLM serving 시나리오에서 가장 높은 처리량(QPS)을 달성한 참가팀을 우선 평가함.
> - **정확도 (Accuracy)**
>   - 각 요청에 대한 출력의 ROUGE-L F1 Score를 기준으로 정확도를 평가
>   - NVIDIA A100에서 Qwen 3.5 9B (Model: BF16, KV Cache: BF16) 환경으로 측정한 값을 Baseline으로 정의
>   - 다음 두 조건을 모두 충족하는 경우 정확도 기준을 만족한 것으로 판정
>     - 평균 정확도: 평균 ROUGE-L F1 Score가 해당 워크로드의 실측 Baseline 대비 **95% 이상**
>     - 개별 요청 정확도: 각 요청의 ROUGE-L F1 Score가 해당 Query의 실측 Baseline 대비 **60% 이상**
> - **서비스 수준 목표 (SLO)**
>   - 응답 지연시간은 TTFT(Time To First Token)와 TPOT(Time Per Output Token)를 기준으로 평가
>   - TTFT 및 TPOT의 SLO 임계값은 오프라인 단독 실행(Single Run) 환경에서 다른 워크로드의 간섭 없이 측정한 각 지표의 **10배**로 설정
>   - TTFT 및 TPOT가 각각 설정된 SLO 임계값 이하인 경우 SLO 기준 충족
>   - 두 지표 중 하나라도 SLO 임계값을 초과하는 경우 SLO 미충족으로 판단
> - **처리량 (QPS) 기반 순위 산정**
>   - 정확도 및 응답 지연시간(SLO) 기준을 모두 충족한 참가팀을 대상으로 최종 순위 산정
>   - QPS가 높은 순서대로 순위를 부여
> - **순위 인정 조건 (모두 충족)**
>   - 오류 0건: HTTP 오류, 연결 끊김, Timeout, OOM(Out of Memory) 등 모든 오류가 발생하지 않아야 함
>   - 정확도 기준 충족: 평균 ROUGE-L F1이 Baseline 대비 95% 이상, 각 요청이 Baseline 대비 60% 이상
>   - SLO 기준 충족: TTFT 및 TPOT가 각각 설정된 임계값 이하
>
> ### 측정 원칙
>
> - 모든 시간 관련 지표는 사무국 평가 클라이언트에서 측정한 Wall-clock 시간을 기준으로 산정합니다.
> - 출력 토큰 수는 사무국이 지정한 모델의 토크나이저를 평가 클라이언트에서 동일하게 적용하여 산정하며, 참가팀 서버가 반환하는 Usage 값은 평가에 사용하지 않습니다.

### 9.4 Evaluation Criteria (English, verbatim)
> ## Evaluation Criteria
>
> - **Core evaluation principle**: Priority is given to participating teams that achieve the highest throughput (QPS) in undisclosed LLM serving scenarios while satisfying the minimum quality requirements for accuracy and response latency.
> - **Accuracy**
>   - Accuracy is evaluated based on the ROUGE-L F1 Score of the output for each request.
>   - The Baseline is defined as the values measured on an NVIDIA A100 using Qwen 3.5 9B (Model: BF16, KV Cache: BF16).
>   - The accuracy requirement is satisfied only when both of the following conditions are met:
>     - Average Accuracy: The average ROUGE-L F1 Score is at least 95% of the measured Baseline for the corresponding workload.
>     - Per-Request Accuracy: The ROUGE-L F1 Score of each request is at least 60% of the measured Baseline for the corresponding query.
> - **Service Level Objective (SLO)**
>   - Response latency is evaluated using TTFT (Time to First Token) and TPOT (Time per Output Token).
>   - The SLO thresholds for TTFT and TPOT are set to ten times the respective values measured in an offline Single Run environment without interference from other workloads.
>   - The SLO requirement is satisfied when both TTFT and TPOT are at or below their respective SLO thresholds.
>   - If either metric exceeds its SLO threshold, the SLO requirement is not satisfied.
> - **Throughput (QPS) Based Ranking**
>   - Final rankings are determined among participating teams that meet both the Accuracy and response latency (SLO) requirements.
>   - Teams are ranked in descending order of QPS.
> - **Ranking Eligibility Requirements (all must be satisfied)**
>   - Zero errors: No errors of any kind, including HTTP errors, connection failures, timeouts, or OOM (Out of Memory), are permitted.
>   - Accuracy criterion met: average ROUGE-L F1 at least 95% of the Baseline, and each request at least 60% of the Baseline
>   - SLO requirement: Both TTFT and TPOT must be at or below their respective predefined thresholds.
>
> ### Measurement Principles
>
> - All time-related metrics are calculated based on wall-clock time measured by the organizing committee's evaluation client.
> - Output token counts are calculated by applying the tokenizer of the model designated by the organizing committee in the evaluation client. Usage values returned by participating teams' servers are not used for evaluation.

### 9.5 홈페이지 rules.md "제한 사항 / Restrictions" (최종 수정 2026-12-04, verbatim)
> ### 제한 사항
> **아래의 제한 사항을 위반하면 실격처리 됩니다.**
>   * ##### 허용
>     * 서빙 프레임워크의 선택·수정 (스케줄러, 메모리 관리자, attention 백엔드), 커스텀 CUDA/Triton 커널
>     * KV cache 관리 기법 일체: paging, prefix caching, CPU offloading, KV 양자화, eviction, chunked prefill, admission control 등 (단, 정확도 조건 충족 필요)
>     * 오픈소스 라이브러리 사용 (LMCache, FlashInfer 등). 출처와 라이선스 명기 필요
>   * ##### 금지
>     * 지정 모델 교체, 추가 학습·증류, 별도 draft/proxy 모델 도입
>     * **모델 weight 정밀도 변경 (BF16 고정)**
>     * 평가 문제에 의존한 사전 계산: 응답 캐싱, 사전 계산한 KV를 이미지에 포함 (요청 처리 중의 prefix caching은 허용)
>     * 요청 파라미터(prompt, max_tokens, temperature) 무시·변경, 스트리밍 타이밍 위조 (더미 첫 토큰 등)
>     * GPU 메모리 상한 우회: UVM/managed memory, 별도 프로세스에 메모리 은닉 등
>     * 다중 GPU·외부 노드·네트워크 사용, 평가 클라이언트·하네스 조작

> ### Restrictions
> **Violations of the following restrictions will result in disqualification.**
>   * ##### Permitted
>     * Selection and modification of serving frameworks (schedulers, memory managers, attention backends), custom CUDA/Triton kernels
>     * All KV cache management techniques: paging, prefix caching, CPU offloading, KV quantization, eviction, chunked prefill, admission control, etc. (accuracy requirements must be satisfied)
>     * Use of open-source libraries (LMCache, FlashInfer, etc.). Sources and licenses must be acknowledged
>   * ##### Prohibited
>     * Replacing the designated model, additional training or distillation, introducing separate draft/proxy models
>     * **Changing model weight precision (BF16 must be maintained)**
>     * Precomputation based on evaluation problems: response caching or including precomputed KV caches in the image (prefix caching during request processing is permitted)
>     * Ignoring or modifying request parameters (prompt, max_tokens, temperature), falsifying streaming timing (dummy first tokens, etc.)
>     * Circumventing GPU memory limits: UVM/managed memory, concealing memory usage in separate processes, etc.
>     * Using multiple GPUs, external nodes, or networks; manipulating the evaluation client or harness

### 9.6 rules.md 평가 환경 중 Q&A 반영분 (verbatim)
>     * 테스트 환경 내 인터넷 차단, 평가 클라이언트 접속만 허용, 컨테이너 권한 제한 (--cap-drop ALL)
>       * Nvidia Driver Version: 590.48.01
>       * Docker내 CPU 가용 메모리 및 shared memory: 512GiB
>     * /v1/models 응답과 1토큰 생성이 모두 성공해야 준비 완료로 판정
>       * 컨테이너 시작 후 준비 완료 판정까지 15분

(영문)
>     * Internet access disabled within the test environment, only evaluation-client connections permitted, restricted container privileges (--cap-drop ALL)
>       * NVIDIA Driver Version: 590.48.01
>       * Available CPU memory and shared memory within the Docker container: 512GiB
>     * Readiness requires both a successful /v1/models response and successful one-token generation
>       * Time allowed from container startup to readiness: 15 minutes

- rules.md 평가 기준은 README와 동일 구조이나 "ROUGE-L F1" → "**ROUGE-Lsum F1**"로 수정됨. 순위 인정 조건 항목은 "정확도 기준 충족: Accuracy ≥ 95%"로 축약 표기.
- rules.md 하드웨어: "GPU 메모리 사용 상한: 24GiB (모델 weight 포함하여 **항상** 24GiB)" / "GPU memory usage limit: 24GiB **at all times** (including model weights)".

### 9.7 샘플 클라이언트의 지표 계산 (bench.py, verbatim)
```python
tpot = ((r["done"] - r["first_token"]) / (r["output_tokens"] - 1)
        if r["error"] is None and r["first_token"] is not None and r["output_tokens"] > 1 else None)
...
"ttft_ms": None if r["first_token"] is None else round(1000 * (r["first_token"] - r["sent"]), 1),
```
```python
r["output_tokens"] = len(tokenizer.encode(r["output"], add_special_tokens=False))
```
- first_token은 SSE에서 **비어 있지 않은 `text`가 처음 도착한 시각** (`if text and req["first_token"] is None`). 빈 문자열 chunk는 TTFT로 치지 않음.
- output_tokens ≤ 1 이면 샘플 클라이언트는 TPOT=None (판정 제외). 실제 평가 클라이언트의 동작은 비공개.

---

## 10. Claims to verify

**(a) SLO compliance is judged per request (each request's TTFT and TPOT must be ≤ threshold), not on averages.**
- **CONFIRMED.**
- 사무국 (Discussion #1, comment 20071707): "2. SLO 충족 여부는 개별 요청 단위로 판정하며, TTFT 및 TPOT의 SLO 임계값은 Baseline 시스템의 단독 실행 측정값을 기준으로 설정됩니다."
- 사무국 공지 (comment 20127248): "**2. SLO 판정:** SLO 임계값은 어떤 단위로 적용되나요? → 개별 요청 단위로 적용됩니다."
- README/rules: "TTFT 및 TPOT가 각각 설정된 SLO 임계값 이하인 경우 SLO 기준 충족 / 두 지표 중 하나라도 SLO 임계값을 초과하는 경우 SLO 미충족으로 판단"
- URLs: https://github.com/AISystemChallenge/AISystemChallenge.github.io/discussions/1#discussioncomment-20071707 , https://github.com/AISystemChallenge/AISystemChallenge.github.io/discussions/1#discussioncomment-20127248

**(b) Thresholds come from the Baseline system's single run measured cold, without prefix-cache reuse from earlier requests.**
- **CONFIRMED.**
- comment 20071707: "2. ... TTFT 및 TPOT의 SLO 임계값은 Baseline 시스템의 단독 실행 측정값을 기준으로 설정됩니다." / "6. SLO 임계값은 각 요청에 대해 이전 요청의 Prefix Cache가 재사용되지 않는 Cold 조건에서 측정합니다."
- comment 20127248: "**1. SLO 판정:** ... → 사무국 Baseline 측정값을 기준으로 하며, 제출 컨테이너도 동일 서버에서 실행됩니다."
- 단, Baseline 시스템이 `submissions/team_vllm`(vLLM 0.34, BF16 KV)과 동일 설정인지는 **미답변** (comment 20072948에서 거절). README는 "NVIDIA A100에서 Qwen 3.5 9B (Model: BF16, KV Cache: BF16)"만 명시.
- URL: https://github.com/AISystemChallenge/AISystemChallenge.github.io/discussions/1#discussioncomment-20071707

**(c) A participant asked about very short outputs (4–6 tokens) whose single-run TPOT is tiny so any decode interruption exceeds 10× — what exactly did organizers answer?**
- **CONFIRMED (question asked; organizers declined to answer substantively).**
- 질문 (AutoclickerI, comment 20071958): "8. **짧은 출력의 TPOT**: 출력이 4~6 토큰인 요청(fill-in-the-blank 등)은 단독 실행에서 보이는 텍스트가 거의 한 번에 스트리밍되어 TPOT=(완료−첫 토큰)/(토큰 수−1)이 1 ms 미만으로 측정됩니다(샘플에서 0.0~1.5 ms). 이 경우 임계값이 수 ms 이하가 되어 부하 중 디코드 한 스텝만 끼어도 초과합니다. 이런 요청의 TPOT 임계값에 하한이 있거나 판정에서 제외되나요? 또 기준이 되는 Baseline 시스템은 예시 제출(`submissions/team_vllm`, vLLM 0.34, BF16 KV)과 같은 설정인가요?"
- 사무국 답변 (comment 20072948, 전문): "문의하신 내용이 명확하지 않아 구체적인 답변을 드리기 어렵습니다. 대회 참가 및 문제 해결에 필요한 사항은 홈페이지와 앞선 질의에 대한 답변을 참고해 주시기 바랍니다. 세부 평가 기준 및 평가 환경에 대해서는 추가 안내가 어려운 점 양해 부탁드립니다."
- 즉 TPOT 하한(floor)도, 판정 제외도 **언급되지 않음**. 공개된 규칙만 보면 짧은 출력 요청도 Cold single-run TPOT의 10배 기준이 개별 요청 단위로 그대로 적용된다고 보아야 함.
- URL: https://github.com/AISystemChallenge/AISystemChallenge.github.io/discussions/1#discussioncomment-20072948

**(d) MTP speculative decoding with the checkpoint's own MTP head is allowed, draft models banned.**
- **CONFIRMED.**
- comment 20071707: "3. 지정 모델의 체크포인트에 포함된 MTP를 활용한 Speculative Decoding은 허용됩니다."
- rules.md 금지: "지정 모델 교체, 추가 학습·증류, 별도 draft/proxy 모델 도입" / "Replacing the designated model, additional training or distillation, introducing separate draft/proxy models"
- 추가: comment 20127248 "**9. 허용 범위:** 별도 Draft 모델 없이 해당 요청의 프롬프트나 출력에서 추출한 후보 토큰을 지정 모델로 검증하는 방식이 허용되나요? → 허용됩니다."
- URL: https://github.com/AISystemChallenge/AISystemChallenge.github.io/discussions/1#discussioncomment-20071707

**(e) Container host memory limit 512 GiB and the 24 GiB GPU cap enforcement method is not disclosed.**
- **CONFIRMED.**
- comment 20071707: "4. GPU 메모리 24GiB 상한의 적용 방식은 공개하지 않습니다. 컨테이너에서 사용 가능한 호스트 메모리 한도는 512GiB입니다."
- comment 20127248: "**4. GPU 메모리 상한:** ... → 모든 실행 과정에 적용됩니다." / "**5. 실행 환경:** ... → CPU 메모리 및 shm 한도는 512GiB입니다."
- rules.md: "Docker내 CPU 가용 메모리 및 shared memory: 512GiB", "GPU 메모리 사용 상한: 24GiB (모델 weight 포함하여 항상 24GiB)"
- URL: https://github.com/AISystemChallenge/AISystemChallenge.github.io/discussions/1#discussioncomment-20071707

**(f) 15-minute readiness limit.**
- **CONFIRMED.**
- comment 20071707: "7. 컨테이너 시작부터 준비 완료까지 15분의 제한 시간이 적용됩니다."
- rules.md: "컨테이너 시작 후 준비 완료 판정까지 15분" / "Time allowed from container startup to readiness: 15 minutes" (준비 완료 = `/v1/models` 응답 + 1토큰 생성 성공)
- URL: https://github.com/AISystemChallenge/AISystemChallenge.github.io/discussions/1#discussioncomment-20071707

**(g) Scenario/arrival details are private.**
- **CONFIRMED.**
- comment 20071707: "1. 요청 도착 방식, 도착률, Stage 수, 총 요청 수 등 세부 평가 시나리오는 비공개입니다."
- rules.md: "본 평가는 비공개 시나리오를 사용하므로, 제공된 샘플 시나리오로 측정한 점수는 리더보드 점수와 다를 수 있습니다."
- URL: https://github.com/AISystemChallenge/AISystemChallenge.github.io/discussions/1#discussioncomment-20071707

**(h) Anything about request timeout on the evaluation client.**
- **NOT FOUND (수치 없음).**
- 유일한 언급: comment 20127248 "**6. 실행 환경:** 컨테이너 준비 및 개별 요청의 제한 시간은 어떻게 되나요? → 기존 Q&A를 참고해 주시기 바랍니다." — 그러나 기존 Q&A에는 컨테이너 준비 15분만 있고 개별 요청 timeout 값은 없음.
- 규칙상 "오류 0건: HTTP 오류, 연결 끊김, Timeout, OOM(Out of Memory) 등 모든 오류가 발생하지 않아야 함" → Timeout은 실격 사유이나 값은 비공개.
- 샘플 `bench.py`: `aiohttp.ClientTimeout(total=3600)` (참고용, 실제 평가 클라이언트 값 아님).
- URL: https://github.com/AISystemChallenge/AISystemChallenge.github.io/discussions/1#discussioncomment-20127248

**(i) Anything about how TPOT is computed for requests with 1 output token or how output tokens are counted.**
- **NOT FOUND in Q&A (토큰 카운트 방식은 규칙 문서에서 CONFIRMED).**
- Q&A: minsusun (comment 20130524) "SLO metric 계산이나 수집은 어떻게 되나요? SLO metric이 수집되고 계산되는 과정이 궁금합니다." → **미답변**. AutoclickerI의 짧은 출력 TPOT 질문(20071958)도 거절(20072948).
- 토큰 카운트 (README/rules 측정 원칙): "출력 토큰 수는 사무국이 지정한 모델의 토크나이저를 평가 클라이언트에서 동일하게 적용하여 산정하며, 참가팀 서버가 반환하는 Usage 값은 평가에 사용하지 않습니다."
- 1-토큰 출력 TPOT: 공식 답변 없음. 샘플 `bench.py`는 `output_tokens > 1`일 때만 `(done - first_token)/(output_tokens - 1)`, 아니면 `None`.
- URLs: https://github.com/AISystemChallenge/AISystemChallenge.github.io/discussions/1#discussioncomment-20130524 , https://github.com/AISystemChallenge/AISystemChallenge.github.io/discussions/1#discussioncomment-20072948

**(j) Anything about the vision tower / --language-model-only being acceptable.**
- **NOT FOUND.** Q&A, README, rules.md, challenge.md, submission-guide 어디에도 vision tower, `--language-model-only`, 멀티모달 인코더 로드 생략에 관한 언급 없음. 관련 가능 규정: 금지 "지정 모델 교체" / "모델 weight 정밀도 변경 (BF16 고정)"; 허용 "서빙 프레임워크의 선택·수정". 명시적 판단 없음.

**(k) Anything about FP8 KV cache acceptability.**
- **NOT FOUND (FP8 KV를 직접 언급한 문답 없음) — 단, KV 양자화 일반은 규칙상 허용으로 CONFIRMED.**
- rules.md 허용: "KV cache 관리 기법 일체: paging, prefix caching, CPU offloading, **KV 양자화**, eviction, chunked prefill, admission control 등 (단, 정확도 조건 충족 필요)" / "All KV cache management techniques: ... **KV quantization**, ... (accuracy requirements must be satisfied)"
- 금지는 **weight** 정밀도 변경에만 해당: "**모델 weight 정밀도 변경 (BF16 고정)**".
- 관련 Q&A: ycy9906 (comment 20099418) "일부 KV cache 압축 기법은 모델별 오프라인 calibration 통계 파일이 필요합니다. ... Docker 이미지에 포함해도 ... 금지에 해당하지 않나요?" → 사무국 (20104823): "2. Calibration 파일: 허용됩니다."
- Baseline은 "KV Cache: BF16"으로 측정되므로 FP8 KV 사용 시 정확도 기준(평균 95%, 요청별 60%)만 충족하면 됨.
- AutoclickerI의 attention 내부 INT8 activation 질문(20135718)은 미답변.
- URL: https://github.com/AISystemChallenge/AISystemChallenge.github.io/discussions/1#discussioncomment-20104823

---

## 2026-12-11 재확인 (08:30 KST, 댓글 22개 전부 다시 읽음)

새로 달린 사무국 답변과, 아직 답변이 없는 질문만 적는다. 규칙 페이지 최종 수정 헤더는 그대로이고 `AISystemChallenge/2627` 저장소도 ef2c45b 그대로다.

- **평가 대상 제출과 결과 통지** (chichochoi 20278537, 사무국 답변 2026-12-10 04:38 / 05:29 UTC):
  > 리더보드는 평가 완료 시 실시간으로 갱신되며, 평가 기준을 충족한 결과만 반영됩니다.
  > 평가 접수 여부, 평가 결과 및 실패 유형은 등록하신 이메일로 안내드리오니 참고하시기 바랍니다.

  > 12월 10일 10:00(KST) 이후 제출 건부터 평가가 진행됩니다.
  - 따라서 v0.9.0(12-10 00:02 KST push)은 평가되지 않았고, v0.10.0(12-11 02:01 KST)이 평가된 첫 제출이다. 접수·결과·실패 유형은 팀 등록 이메일로 온다(저장소에는 아무것도 오지 않는다).
- **디스크** (hyunnnchoi 20249314, 사무국 2026-12-10 01:28 UTC): 사용 가능 디스크 1TB, NVMe SSD, 별도 마운트 없이 컨테이너 파일시스템 그대로, GPUDirect Storage 사용 불가.
- **무손실 가중치 압축** (AutoclickerI 20256505, 사무국 2026-12-10 02:42 UTC): 허용 여부를 직접 답하지 않음.
  > 홈페이지에 안내된 Rules를 준수하는 범위 내에서 제출이 가능합니다. 다만, 제출물 검토 과정에서 부적절한 사항이 확인될 경우 별도 공지 없이 수상 대상에서 제외될 수 있으니 참고하시기 바랍니다.
- **INT8 어텐션 / 희소 프리필 / 후기 레이어 eviction** (AutoclickerI 20135718, 사무국 2026-12-07 08:05 UTC): 답변 거절.
  > 문의하신 세부 평가 기준 및 평가 환경에 대해서는 추가 안내가 어려운 점 양해 부탁드립니다.
- **이미지 형식** (YounghunGo 20292309, 미답변): 다른 팀의 v0.2.0 이 "이미지 pull/digest 검증 실패"로 평가되지 않았다는 통지를 받았다고 함. 그 이미지는 OCI image index(attestation manifest 포함) 형식이었고, 직후 다시 낸 v0.2.1 은 일일 제출 횟수 초과로 접수되지 않았다고 함(평가가 시작되지 못한 제출도 횟수에 들어가는지는 미답변).
  - 우리 v0.10.0 은 `application/vnd.docker.distribution.manifest.v2+json` 단일 플랫폼(linux/amd64) manifest 이고 attestation 이 없다(`docker manifest inspect -v` 로 확인). 앞으로도 같은 방식(`docker build` 후 `docker push`, buildx attestation 없이)으로 낸다.
- 미답변(12-11 08:30 KST 기준): 강화학습 기반 스케줄러 허용 여부(20280469), 발표 평가 진출 등수(20288107), 최고 점수와 최신 제출 중 무엇이 반영되는지(20290089; 규칙 페이지에는 "유효한 평가 결과 중 가장 높은 QPS"라고 되어 있음), 리더보드에 QPS 값 공개 요청(20290764), 최종 평가 시나리오가 리더보드 시나리오와 같은지(20295524).
