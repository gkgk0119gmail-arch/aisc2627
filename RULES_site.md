# Samsung AI System Challenge 26/27 — 공식 사이트 노트 (RULES_site.md)

- 수집일: 2026-12-05 (KST)
- 방법: `https://aisystemchallenge.github.io/rules/` 에서 시작, 사이트 내부 링크 전부 순회. WebFetch 는 원문 인용(verbatim)을 거부하므로 `curl` 로 HTML 을 내려받아 텍스트로 변환해 **원문 그대로** 인용함. 아래 인용문은 전부 사이트 원문(한/영 병기 페이지는 둘 다).
- 사이트는 Jekyll 정적 사이트. 한국어/영어가 **같은 페이지 안에 상·하로 병기**됨 (별도 `/ko/`, `/en/` 경로 없음 → 404 확인).
- Rules 페이지 표기: `최종 수정일: 2026년 12월 4일 14:00 KST (Last Updated: Dec. 4, 2026, 2pm KST)`

## 0. 페이지 목록 (크롤 결과)

| URL | 상태 | 내용 |
|---|---|---|
| https://aisystemchallenge.github.io/ | 200 | Home (대회 소개) |
| https://aisystemchallenge.github.io/challenge/ | 200 | 참가 등록·자격·대회 운영·성능 평가 가이드 |
| https://aisystemchallenge.github.io/rules/ | 200 | 평가 기준·평가 환경·벤치마크·제한 사항·대회 규칙 |
| https://aisystemchallenge.github.io/timeline/ | 200 | 대회 일정 |
| https://aisystemchallenge.github.io/prizes/ | 200 | 상금 |
| https://aisystemchallenge.github.io/leaderboard/ | 200 | 리더보드 (12/10 10:00 KST 오픈 예정, 현재 "준비 중"; 데이터 소스 `/rank/rank2026.csv` 는 헤더 `rank,team` 만 존재) |
| https://aisystemchallenge.github.io/qna/ | 200 | Q&A (연락처 + giscus 댓글 위젯 → GitHub Discussions `AISystemChallenge/AISystemChallenge.github.io` #1) |
| https://aisystemchallenge.github.io/submission/ | 200 | 제출 가이드 (GitHub release + GHCR) — Challenge 페이지의 "Submission-Guide" 링크 |
| https://aisystemchallenge.github.io/submission-guide/ | 200 | `/submission/` 과 본문 동일 (레이아웃만 다름) |
| https://aisystemchallenge.github.io/submission-guide/copy/ | 200 | 등록 화면용 "원클릭 복사" 보조 페이지 (값은 `#` fragment 로 전달; 직접 열면 비어 있음) |
| https://aisystemchallenge.github.io/submission/examples/aisc-submission.yml | 200 | 등록 시 저장소에 commit 되는 공통 workflow 템플릿 |
| https://aisystemchallenge.github.io/assets/files/한국 개인정보 처리방침 AI System Challenge_v0.1.pdf | 200 | 개인정보 처리방침 (Docker/평가와 무관; 고충처리부서 이메일 `aisys.info@samsung.com` 확인) |
| https://aisystemchallenge.github.io/feed.xml, /sitemap.xml, /robots.txt | 200 | Jekyll 기본 잔재 (cechallenge 템플릿 샘플 포스트), 대회 내용 없음 |
| /faq/, /news/, /notice/, /en/, /ko/, /evaluation/, /environment/, /registration/, /schedule/ | 404 | 존재하지 않음 |
| 외부: https://aisystemchallenge.app.n8n.cloud/form/register | — | 참가 등록 폼 (Challenge 페이지 "Submission" 링크). 폼 자체는 읽지 않음 |
| 외부: http://github.com/AISystemChallenge/2627 | 200 | Rules 페이지 "벤치마크" 링크. README 를 참고용으로 읽음 (§9) |
| 외부: https://github.com/AISystemChallenge/AISystemChallenge.github.io/discussions/1 | 200 | `/qna/` 에 임베드된 giscus 스레드 — 사무국 공식 답변 포함 (§8) |

Home 페이지 HTML 에는 주석 처리된 팝업 `<Samsung AI System Challenge 26/27> Opens December 1 (Tue) at 2:00 PM!` 가 있음 (현재 비표시). Challenge 페이지에는 주석 처리된 구(舊) 등록 링크 `https://flat-river-ab49.samsung-aisc.workers.dev/form/register` 가 있음 (현행 링크는 n8n 폼).

---

## 1. Home — https://aisystemchallenge.github.io/

Docker/제출 규정 없음. 대회 목표만 서술.

> 이번 AI System Challenge의 주요 목표는 제한된 GPU 메모리 용량에서도 Long Context를 안정적으로 지원하고, 정확도와 응답 지연시간에 대한 요구사항을 충족하면서 시스템 처리량(Throughput)을 극대화하는 것입니다. 참가자들은 KV Cache 관리, 메모리 계층 활용, 추론 연산 및 스케줄링 최적화 등 다양한 알고리즘을 설계하고 구현할 수 있습니다. 특히 이번 대회는 개별 기술의 성능 개선뿐 아니라, 여러 시스템 요소를 종합적으로 고려한 최적화에 중점을 두고 있습니다.

> The main goal of this year’s AI System Challenge is to maximize system throughput while reliably supporting long contexts under limited GPU memory capacity and meeting accuracy and response latency requirements. Participants can design and implement a variety of algorithms and techniques, including KV cache management, memory hierarchy utilization, and optimization of inference computation and scheduling.

---

## 2. Challenge — https://aisystemchallenge.github.io/challenge/

### 참가 등록
> Samsung AI System Challenge에 참가하시려면, Submission을 클릭하여 참가 신청서를 작성해 주시기 바랍니다.
> - Submission → https://aisystemchallenge.app.n8n.cloud/form/register
> - Submission-Guide → https://aisystemchallenge.github.io/submission/
> ※ 참가 접수는 운영 상황에 따라 조기 마감될 수 있습니다.

### 참가 자격
> ‘26년 12월 1일 기준 국내 대학에 재학 중인 대학생 및 대학원생(만 14세 이상)
> ※ 참가자는 아래 조건을 모두 충족해야 합니다. (‘26년 12월 1일 기준)
> - 국내 대학에 재학 중인 학생으로, 졸업유예 상태가 아니어야 합니다.
> - 산업체, 연구소 등에 재직(학술연수 중인 사람 및 산업체·정부출연연구소 소속 학생연구원 포함) 중이지 않아야 합니다.
> ※ 최종 수상 후보 팀은 참가 자격 확인을 위해 재학증명서 또는 대체 증빙서류를 제출해야 합니다.

> 개인 또는 팀으로 참가할 수 있으며, 팀은 최대 3명까지 구성할 수 있습니다.
> ※ 개인 또는 팀당 1개의 결과물만 제출할 수 있으며, 동일인이 개인 또는 복수 팀에 중복하여 참가할 수 없습니다.

### 대회 운영
> 본 대회는 각 팀이 제출한 AI Serving Framework 소스코드를 기반으로, 사무국에서 지정한 벤치마크 환경에서 추론 처리량(QPS)을 극대화하는 것을 목표로 합니다.

**1차 성능 평가**
> - 평가 기준: 사무국이 지정한 SLO를 충족하고, Baseline 대비 95% 이상의 정확도를 확보한 경우에 한하여 유효한 평가 결과로 인정
> - 순위 산정: 유효한 평가 결과를 대상으로 QPS가 높은 순서대로 리더보드 순위 산정
> - 리더보드 운영: 2026년 12월 10일부터 평가 결과 공개 및 주기적 업데이트(12월 20일 이후 비공개 전환)
> - 기록 반영: 동일한 팀이 소스코드를 여러 차례 제출한 경우, 유효한 평가 결과 중 가장 높은 QPS를 해당 팀의 기록으로 반영
> - 제출 제한: 팀당 1일 최대 1회 소스코드 제출 가능
> ※ 대회 평가규칙 및 제약사항에 대한 자세한 내용은 Rules를 참고해 주시기 바랍니다.

**2차 발표 평가**
> - 선정 기준: 1차 평가 결과를 바탕으로 사무국에서 평가 결과의 유효성 및 대회 규칙 준수 여부를 검증하고, 이상이 없는 팀 중 QPS가 높은 순서대로 선정
> - 선정 대상: 상위 8개 팀
> - 일자: 2027년 1월 17일(일)
> - 장소: 컴퓨터시스템 소사이어티 동계학술대회 (평창 모나용평)
> - 제출물: 최적화 기법 및 구현 내용, 성능 개선 결과 등을 포함한 발표 자료 (양식 자율)
> ※ 발표 일정 및 제출물에 대한 세부 사항은 선정된 팀에 별도 안내할 예정입니다.

**최종 순위 결정**
> - 1차 성능 평가(QPS)와 2차 발표 평가(기술적 우수성, 구현 완성도 등)의 점수를 종합하여 최종 순위 결정

### 성능 평가 가이드 (제출 한도·마감)
> - 모든 참가팀은 Submission에서 참가 등록을 해야 합니다. (최초 1회)
> - 성능 평가 제출은 팀당 1일 1회로 제한됩니다. 제출 횟수를 초과한 경우 성능 평가가 진행되지 않으며, 평가 과정에서 오류가 발생한 경우에도 제출 횟수에 포함됩니다.
> - 성능 평가 제출 횟수는 매일 00:00(KST)을 기준으로 초기화됩니다.
> - 1차 성능 평가 제출 마감은 2027년 1월 2일(토) 23:59:59이며, 마감 시각까지 제출된 결과 중 가장 높은 유효 QPS를 평가에 반영합니다.

English (same page):
> - Evaluation Criteria: Only results that meet the SLO requirements specified by the organizers and achieve an accuracy level of at least 95% relative to the Baseline will be considered valid.
> - Ranking: Valid evaluation results will be ranked on the Leaderboard in descending order of QPS.
> - Leaderboard Operation: Evaluation results will be published starting December 10, 2026, and updated periodically (results will become private after December 20).
> - Record Selection: If a team submits its source code multiple times, its highest QPS among valid evaluation results will be used as the team’s record.
> - Submission Limit: Each team may submit its source code at most once per day.
> - Selection Criteria: Based on the Stage 1 evaluation results, the organizers will verify the validity of the results and compliance with competition rules, then select teams in descending order of QPS from among those that pass verification.
> - Teams Selected: Top eight teams
> - Final rankings will be determined by combining the scores from the Stage 1 Performance Evaluation (QPS) and the Stage 2 Presentation Evaluation (technical excellence, implementation completeness, etc.).
> - Performance evaluation submissions are limited to once per day per team. Submissions exceeding this limit will not be evaluated, and errors occurring during evaluation also count toward the submission limit.
> - The performance evaluation submission count resets daily at 00:00 KST.
> - The Stage 1 performance evaluation submission deadline is January 2, 2027 (Sat), at 23:59:59 KST. The highest valid QPS among results submitted by the deadline will be used for evaluation.

---

## 3. Rules — https://aisystemchallenge.github.io/rules/

> 최종 수정일: 2026년 12월 4일 14:00 KST (Last Updated: Dec. 4, 2026, 2pm KST)

### 3.1 평가 기준
> 사무국 평가 클라이언트가 사전 정의된 시나리오에 따라 참가팀 서버에 요청을 전송하고, 처리량(QPS), 응답 지연시간(SLO), 정확도(Accuracy) 를 측정합니다.
> 최종 순위는 정확도와 응답 지연시간에 대한 최소 품질 기준을 모두 충족한 참가팀을 대상으로, 처리량(QPS)을 기준으로 결정합니다.

**최종 순위 산정 기준**
> - 핵심 평가 원칙: 정확도와 응답 지연시간에 대한 최소 품질 기준을 보장하면서, 해당 조건을 충족하는 시스템 중 비공개 LLM serving 시나리오에서 가장 높은 처리량(QPS)을 달성한 참가팀을 우선 평가함.

정확도 (Accuracy)
> - 각 요청에 대한 출력의 ROUGE-Lsum F1을 기준으로 정확도를 평가
> - NVIDIA A100에서 Qwen 3.5 9B (Model: BF16, KV Cache: BF16) 환경으로 측정한 값을 Baseline으로 정의
> - 다음 두 조건을 모두 충족하는 경우 정확도 기준을 만족한 것으로 판정
>   - 평균 정확도: 평균 ROUGE-Lsum F1이 해당 워크로드의 실측 Baseline 대비 95% 이상
>   - 개별 요청 정확도: 각 요청의 ROUGE-Lsum F1이 해당 Query의 실측 Baseline 대비 60% 이상

서비스 수준 목표 (SLO)
> - 응답 지연시간은 TTFT(Time To First Token)와 TPOT(Time Per Output Token)를 기준으로 평가
> - TTFT 및 TPOT의 SLO 임계값은 오프라인 단독 실행(Single Run) 환경에서 다른 워크로드의 간섭 없이 측정한 각 지표의 10배로 설정
> - TTFT 및 TPOT가 각각 설정된 SLO 임계값 이하인 경우 SLO 기준 충족
> - 두 지표 중 하나라도 SLO 임계값을 초과하는 경우 SLO 미충족으로 판단

처리량 (QPS) 기반 순위 산정
> - 정확도 (Accuracy) 및 응답 지연시간(SLO) 기준을 모두 충족한 참가팀을 대상으로 최종 순위 산정
> - QPS가 높은 순서대로 순위를 부여

순위 인정 조건 (모두 충족)
> - 오류 0건: HTTP 오류, 연결 끊김, Timeout, OOM(Out of Memory) 등 모든 오류가 발생하지 않아야 함.
> - 정확도 기준 충족: Accuracy ≥ 95%
> - SLO 기준 충족: TTFT 및 TPOT가 각각 설정된 임계값 이하

측정 원칙
> - 모든 시간 관련 지표는 사무국 평가 클라이언트에서 측정한 Wall-clock 시간을 기준으로 산정합니다.
> - 출력 토큰 수는 사무국이 지정한 모델의 토크나이저를 평가 클라이언트에서 동일하게 적용하여 산정하며, 참가팀 서버가 반환하는 Usage 값은 평가에 사용하지 않습니다.

English:
> - Core Evaluation Principle: Priority is given to participating teams that achieve the highest throughput (QPS) in undisclosed LLM serving scenarios while satisfying the minimum quality requirements for accuracy and response latency.
> - Accuracy is evaluated based on the ROUGE-Lsum F1 of the output for each request.
> - The Baseline is defined as the values measured on an NVIDIA A100 using Qwen 3.5 9B (Model: BF16, KV Cache: BF16).
> - Average Accuracy: The average ROUGE-Lsum F1 is at least 95% of the measured Baseline for the corresponding workload.
> - Per-Request Accuracy: The ROUGE-Lsum F1 of each request is at least 60% of the measured Baseline for the corresponding query.
> - Response latency is evaluated using TTFT (Time to First Token) and TPOT (Time per Output Token).
> - The SLO thresholds for TTFT and TPOT are set to ten times the respective values measured in an offline Single Run environment without interference from other workloads.
> - The SLO requirement is satisfied when both TTFT and TPOT are at or below their respective SLO thresholds.
> - If either metric exceeds its SLO threshold, the SLO requirement is not satisfied.
> - Final rankings are determined among participating teams that meet both the Accuracy and response latency (SLO) requirements.
> - Teams are ranked in descending order of QPS.
> - Zero errors: No errors of any kind, including HTTP errors, connection failures, timeouts, or OOM (Out of Memory), are permitted.
> - Accuracy requirement: Accuracy ≥ 95%.
> - SLO requirement: Both TTFT and TPOT must be at or below their respective predefined thresholds.
> - All time-related metrics are calculated based on wall-clock time measured by the organizing committee’s evaluation client.
> - Output token counts are calculated by applying the tokenizer of the model designated by the organizing committee in the evaluation client. Usage values returned by participating teams’ servers are not used for evaluation.

주의: Rules 페이지 자체에는 **QPS 의 수식 정의, SLO 판정 단위(요청별/평균/백분위), Single Run 의 cold/warm 조건, 동점 처리(tie-break), 요청별 timeout 값** 이 명시되어 있지 않음. 이 중 SLO 판정 단위·cold 조건은 Q&A 스레드(§8)에서 사무국이 답변.

### 3.2 평가 환경
> 참가팀은 서빙 서버를 Docker 이미지로 제출하고, 사무국 평가 서버가 아래 격리 조건에서 실행합니다. 서빙 프레임워크는 자유입니다 (vLLM, SGLang, 직접 구현 등).
> Base Docker 이미지로 아래 3개 중 하나를 활용하는 것을 추천합니다.
> - `lmsysorg/sglang:v0.5.23-cu130@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f`
> - `vllm/vllm-openai:v0.34.0@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1`
> - `nvidia/cuda:13.0.3-cudnn-devel-ubuntu24.04@sha256:0230b7f243483cb15969fa3cc724a9459599604427052fc2a0d4291c7c0647dd`

하드웨어 / 격리
> - GPU 1장: NVIDIA A100 40GB (PCIe 4.0 x16)
>   - GPU 메모리 사용 상한: 24GiB (모델 weight 포함하여 항상 24GiB)
>   - LLM 모델: Qwen3.5-9B (BF16). /model 에 읽기 전용으로 마운트 (모델은 도커 내 포함 금지. 평가 시스템에서 마운트)
> - CPU
>   - AMD EPYC 7543 32-Core Processor x 2 sockets
>   - 시스템 메모리 1,024GiB
> - 테스트 환경 내 인터넷 차단, 평가 클라이언트 접속만 허용, 컨테이너 권한 제한 (–cap-drop ALL)
>   - Nvidia Driver Version: 590.48.01
>   - Docker내 CPU 가용 메모리 및 shared memory: 512GiB
> - /v1/models 응답과 1토큰 생성이 모두 성공해야 준비 완료로 판정
>   - 컨테이너 시작 후 준비 완료 판정까지 15분

인터페이스 규약
> - 0.0.0.0:${PORT}에 GET /v1/models, POST /v1/completions (SSE 스트리밍)
> - POST /v1/completions : stream=true (SSE) 필수
> - GET /v1/models, 모델 이름 SERVED_MODEL_NAME
> - 환경변수
>   - MODEL_PATH=”/model”
>   - SERVED_MODEL_NAME=”submission”
>   - PORT=8000

English:
> - One GPU: NVIDIA A100 40GB (PCIe 4.0 x16)
> - GPU memory usage limit: 24GiB at all times (including model weights)
> - LLM model: Qwen3.5-9B (BF16), mounted read-only at /model (the model must not be included in the Docker image; it will be mounted by the evaluation system)
> - AMD EPYC 7543 32-Core Processor x 2 sockets / System memory: 1,024GiB
> - Internet access disabled within the test environment, only evaluation-client connections permitted, restricted container privileges (–cap-drop ALL)
> - NVIDIA Driver Version: 590.48.01
> - Available CPU memory and shared memory within the Docker container: 512GiB
> - Readiness requires both a successful /v1/models response and successful one-token generation
> - Time allowed from container startup to readiness: 15 minutes
> - GET /v1/models and POST /v1/completions (SSE streaming) at 0.0.0.0:${PORT}
> - POST /v1/completions : stream=true (SSE) required
> - GET /v1/models, model name SERVED_MODEL_NAME
> - Environment variables: MODEL_PATH=”/model” / SERVED_MODEL_NAME=”submission” / PORT=8000

주의: GPU 24GiB 상한의 **강제 방식**(cgroup/MIG/사전 점유/nvidia-smi 폴링 등), `--read-only`/`--user`/`--shm-size` 등 구체 docker 옵션, 개별 요청 timeout 값은 Rules 에 없음. Q&A 에서 사무국은 "GPU 메모리 24GiB 상한의 적용 방식은 공개하지 않습니다" (§8).

### 3.3 벤치마크
> 평가 클라이언트와 예제 시나리오는 GitHub repository(http://github.com/AISystemChallenge/2627)로 제공됩니다.
> ※ 본 평가는 비공개 시나리오를 사용하므로, 제공된 샘플 시나리오로 측정한 점수는 리더보드 점수와 다를 수 있습니다.
> 제공되는 샘플 시나리오는 InfiniteBench의 특정 태스크 일부로 ~수십만 토큰 길이의 요청을 만들어 서버로 보냅니다.

> This evaluation uses private scenarios, so scores measured using the provided sample scenarios may differ from leaderboard scores.
> The provided sample scenarios use a subset of tasks from InfiniteBench to generate and send requests of up to hundreds of thousands of tokens to the server.

### 3.4 제한 사항
> 아래의 제한 사항을 위반하면 실격처리 됩니다.

**허용**
> - 서빙 프레임워크의 선택·수정 (스케줄러, 메모리 관리자, attention 백엔드), 커스텀 CUDA/Triton 커널
> - KV cache 관리 기법 일체: paging, prefix caching, CPU offloading, KV 양자화, eviction, chunked prefill, admission control 등 (단, 정확도 조건 충족 필요)
> - 오픈소스 라이브러리 사용 (LMCache, FlashInfer 등). 출처와 라이선스 명기 필요

**금지**
> - 지정 모델 교체, 추가 학습·증류, 별도 draft/proxy 모델 도입
> - 모델 weight 정밀도 변경 (BF16 고정)
> - 평가 문제에 의존한 사전 계산: 응답 캐싱, 사전 계산한 KV를 이미지에 포함 (요청 처리 중의 prefix caching은 허용)
> - 요청 파라미터(prompt, max_tokens, temperature) 무시·변경, 스트리밍 타이밍 위조 (더미 첫 토큰 등)
> - GPU 메모리 상한 우회: UVM/managed memory, 별도 프로세스에 메모리 은닉 등
> - 다중 GPU·외부 노드·네트워크 사용, 평가 클라이언트·하네스 조작

English:
> Violations of the following restrictions will result in disqualification.
> Permitted
> - Selection and modification of serving frameworks (schedulers, memory managers, attention backends), custom CUDA/Triton kernels
> - All KV cache management techniques: paging, prefix caching, CPU offloading, KV quantization, eviction, chunked prefill, admission control, etc. (accuracy requirements must be satisfied)
> - Use of open-source libraries (LMCache, FlashInfer, etc.). Sources and licenses must be acknowledged
> Prohibited
> - Replacing the designated model, additional training or distillation, introducing separate draft/proxy models
> - Changing model weight precision (BF16 must be maintained)
> - Precomputation based on evaluation problems: response caching or including precomputed KV caches in the image (prefix caching during request processing is permitted)
> - Ignoring or modifying request parameters (prompt, max_tokens, temperature), falsifying streaming timing (dummy first tokens, etc.)
> - Circumventing GPU memory limits: UVM/managed memory, concealing memory usage in separate processes, etc.
> - Using multiple GPUs, external nodes, or networks; manipulating the evaluation client or harness

주의: Rules 의 "허용" 항목에서 CPU offloading 은 **KV cache 관리 기법** 맥락에 열거됨. **weight(가중치) CPU offload** 는 Rules 페이지에 명시가 없고, 벤치마크 저장소 README(§9)에만 "CPU offload(가중치 · KV cache를 호스트 메모리로) 허용" 으로 적혀 있음. "KV 양자화" 는 허용, "weight 정밀도 변경" 은 금지. speculative decoding / MTP 는 Rules 에 직접 언급 없음 (Q&A 에서 답변, §8).

### 3.5 대회 규칙 (11개 조항)
> 이번 대회에서는 공정한 평가 및 재현 가능한 결과를 보장하는 것을 목표로 합니다. 이를 위해 다음 사항을 준수해야 합니다.

> **1. 평가 환경 및 재현성** — 제출물은 주최 측이 지정한 하드웨어 및 소프트웨어 환경에서 정상적으로 실행되고 평가 결과가 재현 가능해야 합니다. 재현에 실패한 제출물의 평가 결과는 무효 처리됩니다.
> **2. 평가 자료 제출** — 참가팀은 평가 및 검증을 위해 주최 측이 요청하는 소스 코드, 실행 방법, 환경 설정 등 필요한 자료를 제출해야 합니다. 요청된 자료를 제출하지 않을 경우 해당 제출물의 평가 결과는 무효 처리됩니다.
> **3. 제출물 비공개 및 활용** — 주최 측은 참가팀의 제출물 및 소스 코드를 외부에 공개하지 않으며, 대회 평가, 결과 재현 및 부정행위 검증 목적으로만 활용합니다. 참가팀의 별도 동의 없이 상업적 목적으로 사용하지 않으며, 평가 및 검증이 완료된 후 삭제합니다.
> **4. 외부 오픈소스 및 지식재산권** — 공개된 오픈소스, 라이브러리 및 외부 구현은 관련 라이선스와 이용 조건을 준수하는 범위에서 사용할 수 있으며, 사용한 외부 구현의 출처를 명시해야 합니다. 참가팀은 제출물에 사용된 자료 및 기술에 대해 적법한 사용 권한을 확보해야 하며, 제출물로 인해 제3자의 지식재산권 침해가 발생하는 경우 이에 따른 모든 법적 책임은 해당 참가팀에 있으며, 주최 측은 이에 대한 책임을 지지 않습니다.
> **5. 참가팀 간 코드 및 구현 공유 금지** — 참가팀은 대회 기간 중 자신의 소스 코드, 구현 내용 및 제출물을 다른 참가팀에 공개하거나 공유할 수 없으며, 다른 참가팀의 구현을 무단 복제하는 행위도 금지됩니다. 단, 공개된 논문, 오픈소스 및 기술 자료의 활용은 허용됩니다.
> **6. 참가 자격 및 팀 구성** — 참가팀은 최대 3명으로 구성할 수 있으며, 참가자는 하나의 팀에만 소속될 수 있습니다. 동일인이 복수의 팀에 중복 참가하는 것은 허용되지 않습니다.
> **7. 대회 관계자 참가 제한** — 대회 운영 및 평가에 직접 관여하는 주최 측 관계자는 참가할 수 없습니다.
> **8. 평가 시스템 우회 및 부정행위 금지** — 평가 프로그램 또는 성능 측정 결과를 무단으로 변경하거나, 실제 추론을 대체하는 등 평가 결과를 부당하게 왜곡하는 행위를 금지합니다.
> ※ 특히 다음 행위는 허용되지 않습니다.
> o 평가 입력에 대한 출력값을 사전에 준비하거나 하드코딩하여 실제 추론을 대체하는 행위
> o 평가 시간, GPU 메모리 사용량 등 성능 측정값을 조작하는 행위
> o 평가 프로그램 또는 측정 로직을 무단으로 변경하거나 우회하는 행위
> o 허용되지 않은 외부 GPU, API 등 연산 자원을 사용하는 행위
> **9. 부정행위 및 실격** — 상기 규칙을 위반하거나, 명시된 규칙 외에도 평가 결과 조작, 부정한 이익 취득 등 대회의 공정성과 신뢰성을 훼손하는 행위가 확인된 경우 실격 처리될 수 있습니다.
> **10. 리더보드 및 최종 평가** — 리더보드에 표시된 점수와 순위는 잠정 결과이며, 최종 평가 결과는 제출물의 재현성 및 규정 준수 여부를 검증한 후 확정됩니다.
> **11. 대회 규칙 변경 및 공지** — 주최 측은 공정한 대회 운영을 위해 필요한 경우 규칙 및 평가 절차를 변경할 수 있으며, 변경 사항과 적용 시점은 대회 공식 홈페이지를 통해 공지합니다.

English (key items):
> 1. Submissions must run properly in the hardware and software environment specified by the organizer, and their evaluation results must be reproducible. Evaluation results that cannot be reproduced will be invalidated.
> 2. Participating teams must provide all materials requested by the organizer for evaluation and verification, including source code, execution instructions, and environment configurations. Failure to provide the requested materials will result in the invalidation of the corresponding submission’s evaluation results.
> 8. Unauthorized modification of evaluation programs or performance measurements, substitution of actual inference, or any other actions that improperly distort evaluation results are prohibited. ※ In particular, the following actions are not permitted. o Precomputing or hardcoding outputs for evaluation inputs to replace actual inference o Manipulating performance measurements, including evaluation time and GPU memory usage o Unauthorized modification or circumvention of evaluation programs or measurement logic o Using unauthorized computational resources, including external GPUs or APIs
> 9. Participants may be disqualified for violating the above rules or engaging in any other conduct that undermines the fairness and integrity of the competition, including manipulation of evaluation results or obtaining unfair advantages, even if such conduct is not explicitly covered by the stated rules.
> 10. Scores and rankings displayed on the leaderboard are provisional. Final evaluation results will be confirmed only after verifying the reproducibility of submissions and their compliance with competition rules.
> 11. The organizer reserves the right to modify competition rules and evaluation procedures when necessary to ensure fair competition. Any changes and their effective dates will be announced on the official competition website.

---

## 4. Timeline — https://aisystemchallenge.github.io/timeline/

> | 1차 온라인 | 2026년 12월 1일 (화) 14:00 ~ 2027년 1월 2일 (토) 23:59:59 |
> | 1차 제출 마감 | 2027년 1월 2일 (토) 23:59:59 |
> | 1차 결과 발표 | 2027년 1월 8일 (금) |
> | ※ 성능 평가 및 리더보드 운영 | 공개 : 2026년 12월 10일 (목) 10:00 ~ 2026년 12월 20일 (일) 23:59:59 / 비공개 : 2026년 12월 21일 (월) 00:00 ~ 2027년 1월 2일 (토) 23:59:59 |
> | 2차 오프라인 | 2027년 1월 17일 (일) * 평가 내용 : 최적화 기법 및 구현 내용 발표 평가 * 장소 : 컴퓨터시스템 소사이어티 동계학술대회 (평창 모나용평 그린피아콘도) |
> ※ 모든 일정은 한국 표준시(KST, UTC+9) 기준입니다.
> ※ 세부 일정은 대회 운영상황에 따라 변동될 수 있습니다.

> Stage 1 (Online): Dec. 1, 2026 (Tue) 14:00 ~ Jan. 2, 2027 (Sat) 23:59:59 / Stage 1 Submission Deadline: Jan. 2, 2027 (Sat) 23:59:59 / Stage 1 Results Announcement: Jan. 8, 2027 (Fri) / Leaderboard Public: Dec. 10, 2026 (Thu) 10:00 ~ Dec. 20, 2026 (Sun) 23:59:59, Private: Dec. 21, 2026 (Mon) 00:00 ~ Jan. 2, 2027 (Sat) 23:59:59 / Stage 2 (Offline): Jan. 17, 2027 (Sun)

---

## 5. Prizes — https://aisystemchallenge.github.io/prizes/

> 대회 시상은 상위 4개 팀을 대상으로 진행됩니다: 최우수상, 우수상, 장려상(2팀)
> 🥇 최우수상 상금: ₩10,000,000 / 🥈 우수상 상금: ₩5,000,000 / 🥉 장려상 상금: 각 ₩3,000,000
> ※ 상금에 대한 세금은 주최 측에서 부담합니다. 상금과 세금은 과세 대상 소득입니다.

---

## 6. Leaderboard — https://aisystemchallenge.github.io/leaderboard/

현재 상태: `🚧 준비 중입니다 … 2026-12-10 10:00 (KST) OPEN … Coming soon!` 컬럼은 `Rank`, `Team` 만. 데이터 소스 `/rank/rank2026.csv` 는 현재 헤더 `rank,team` 만 있음 (QPS 등 수치 컬럼 미정의).
> ※ Leaderboard에 표시된 결과는 참고용이며, 최종 순위는 내부 평가 기준을 통해 결정됩니다.

---

## 7. Q&A — https://aisystemchallenge.github.io/qna/

> Contact: aisys.info@samsung.com
> NOTE: 대회와 관련 없는 글은 관리자에 의해 예고 없이 임의 삭제될 수 있습니다.
> Questions that are irrelevant or not related to the contest content may be removed without prior notice.

페이지에는 giscus 댓글 위젯이 임베드되어 있음 (`data-repo="AISystemChallenge/AISystemChallenge.github.io"`, category `Q&A`, mapping `pathname`). 실제 Q&A 내용은 GitHub Discussions #1 (§8).

---

## 8. Q&A 스레드 (사이트 /qna/ 에 임베드) — https://github.com/AISystemChallenge/AISystemChallenge.github.io/discussions/1

사무국 계정 `AISystemChallenge` 의 답변만 공식 입장으로 취급. (조회 시점 2026-12-05, 댓글 9개)

### 8.1 사무국 공지 댓글 (2026-12-04 04:25 UTC) — 주요 문의 일괄 안내
> 안녕하세요. AI System Challenge 사무국 입니다.
> 대회 문제 및 평가 기준과 관련하여 접수된 주요 문의사항에 대해 다음과 같이 안내드립니다.
> **1. SLO 판정:** TTFT·TPOT 임계값 산정에 사용되는 단독 실행(Single Run) 측정 기준은 무엇인가요?
> → 사무국 Baseline 측정값을 기준으로 하며, 제출 컨테이너도 동일 서버에서 실행됩니다.
> **2. SLO 판정:** SLO 임계값은 어떤 단위로 적용되나요?
> → 개별 요청 단위로 적용됩니다.
> **3. 정확도 판정:** 동일한 모델과 실행 옵션에서 정확도 편차가 발생하는 경우, 어떻게 판정하나요?
> → 해당 특성을 고려하여 테스트셋을 구성합니다.
> **4. GPU 메모리 상한:** GPU 메모리 24GiB 상한은 어느 범위까지 적용되나요?
> → 모든 실행 과정에 적용됩니다.
> **5. 실행 환경:** Docker 실행 옵션 및 자원 사용 한도는 어떻게 되나요?
> → CPU 메모리 및 shm 한도는 512GiB입니다.
> **6. 실행 환경:** 컨테이너 준비 및 개별 요청의 제한 시간은 어떻게 되나요?
> → 기존 Q&A를 참고해 주시기 바랍니다.
> **7. 실행 환경:** 평가 서버의 NVIDIA 드라이버 버전은 무엇인가요?
> → 590.48.01입니다.
> **8. 평가 결과:** 개별 제출 결과 및 평가 오류 정보를 확인할 수 있나요?
> → 평가 오류 발생 시 오류 유형을 회신합니다.
> **9. 허용 범위:** 별도 Draft 모델 없이 해당 요청의 프롬프트나 출력에서 추출한 후보 토큰을 지정 모델로 검증하는 방식이 허용되나요?
> → 허용됩니다.
> **10. 허용 범위:** BF16 토큰 임베딩 테이블을 CPU 메모리에 저장하고 필요한 벡터만 GPU로 전송하는 방식이 허용되나요?
> → 허용됩니다.
> 상기 내용은 대회 규정 및 평가 기준을 보다 명확히 안내하기 위해 홈페이지의 Rules에도 반영하였습니다.

(※ 6번 "개별 요청의 제한 시간" 은 "기존 Q&A 참고" 로만 답변 — 기존 Q&A 에는 컨테이너 준비 15분만 있고 **개별 요청 timeout 값은 어디에도 없음**.)

### 8.2 사용자 AutoclickerI 질문 (12-02) 과 사무국 답변 (2026-12-02 05:15 UTC)
질문 요지 (원문):
> 1. **비공개 시나리오의 부하 형태**: 요청 도착 방식(샘플처럼 Poisson open-loop인지)과 도착률(req/s), stage 수, 총 요청 수를 알 수 있을까요? …
> 2. **SLO 판정 방식**: TTFT/TPOT 임계값은 요청마다 적용하나요, 아니면 평균이나 특정 백분위수(예: P99)에 적용하나요? 또 임계값의 기준인 "오프라인 단독 실행" 값은 Baseline 시스템에서 측정한 값인가요, 각 참가팀 서버에서 측정한 값인가요?
> 3. **MTP speculative decoding**: Qwen3.5-9B 체크포인트에 포함된 MTP head(`mtp_num_hidden_layers=1`)로 speculative decoding을 하는 것이 "별도 draft/proxy 모델 도입"에 해당하나요? …
> 4. **메모리 상한 적용과 호스트 메모리**: GPU 메모리 24GiB 상한은 어떻게 적용하고 측정하나요(나머지 메모리를 미리 점유, nvidia-smi 주기 측정 등)? 그리고 CPU offload에 쓸 수 있는 컨테이너의 호스트 메모리 한도는 얼마인가요?
> 5. **Baseline 점수**: 정확도 판정에 쓰는 Baseline ROUGE 점수는 쿼리별로 미리 측정해 고정한 값인가요?
> 6. **단독 실행(Single Run) 조건**: SLO 기준값을 재는 단독 실행은 요청을 시나리오 순서대로 하나씩 보내 prefix cache가 이어지는(warm) 조건인가요, 아니면 요청마다 빈 cache(cold)에서 재나요? …
> 7. **서버 기동 시간 제한**: 컨테이너 시작부터 준비 완료(`/v1/models`와 1-token 생성 성공)까지 허용 시간이 있나요?

사무국 답변 (원문):
> 1. 요청 도착 방식, 도착률, Stage 수, 총 요청 수 등 세부 평가 시나리오는 비공개입니다.
> 2. SLO 충족 여부는 개별 요청 단위로 판정하며, TTFT 및 TPOT의 SLO 임계값은 Baseline 시스템의 단독 실행 측정값을 기준으로 설정됩니다.
> 3. 지정 모델의 체크포인트에 포함된 MTP를 활용한 Speculative Decoding은 허용됩니다.
> 4. GPU 메모리 24GiB 상한의 적용 방식은 공개하지 않습니다. 컨테이너에서 사용 가능한 호스트 메모리 한도는 512GiB입니다.
> 5. 정확도(Accuracy)는 개별 요청 단위로 평가합니다.
> 6. SLO 임계값은 각 요청에 대해 이전 요청의 Prefix Cache가 재사용되지 않는 Cold 조건에서 측정합니다.
> 7. 컨테이너 시작부터 준비 완료까지 15분의 제한 시간이 적용됩니다.

후속 질문 8 (짧은 출력의 TPOT 임계값 하한 여부, Baseline 시스템이 `submissions/team_vllm` 과 동일 설정인지) 에 대한 사무국 답변:
> 문의하신 내용이 명확하지 않아 구체적인 답변을 드리기 어렵습니다. 대회 참가 및 문제 해결에 필요한 사항은 홈페이지와 앞선 질의에 대한 답변을 참고해 주시기 바랍니다. 세부 평가 기준 및 평가 환경에 대해서는 추가 안내가 어려운 점 양해 부탁드립니다.

### 8.3 사용자 ycy9906 질문 (12-03) / 사무국 답변 (2026-12-03 09:44 UTC)
> 1. 제출 방식: 등록 확인 메일에는 "main 브랜치에서 Release를 게시하면 제출"이라고 되어 있고, 공개 제출 안내(submission-guide)에는 "새 tag를 docker push하면 workflow가 release를 자동 생성"한다고 되어 있습니다. docker push 방식만 따르고 Release는 직접 만들지 않는 것이 맞나요?
> 2. Calibration 파일: 일부 KV cache 압축 기법은 모델별 오프라인 calibration 통계 파일이 필요합니다. 평가 데이터와 무관한 공개 일반 데이터로 만든 파일을 Docker 이미지에 포함해도 "평가 문제에 의존한 사전 계산" 금지에 해당하지 않나요?

> 1. 제출 방식: 직접 생성하지 않는 것이 맞습니다.
> 2. Calibration 파일: 허용됩니다.

### 8.4 사용자 yskim3271 질문 (12-03) / 사무국 답변 (2026-12-04 05:06 UTC)
> 1. **컨테이너 실행 제약 (`--read-only`, `--user`, `/dev/shm`, CPU)**: 공식 안내의 `--cap-drop ALL` 외에 컨테이너 실행 시 `--read-only` 파일시스템이나 비루트 `--user` 옵션이 적용되는지요? … 컨테이너에 적용되는 `/dev/shm` 크기 제한 및 할당 CPU 코어 수가 있다면 알려주실 수 있는지요?
> 2. **평가 서버 NVIDIA 드라이버 버전** …
> 3. **평가 실패 시 피드백 여부**: 제출 후 평가가 오류 또는 기준 미달(정확도·SLO 등)로 무효 처리된 경우, 팀이 실패 사유나 오류 로그를 확인할 수 있는지요?

> 1-1. 적용하지 않습니다.
> 3. 일부 확인이 가능합니다.
> 그 외 문의사항은 홈페이지의 대회 규정(Rules)을 참고해 주시기 바랍니다.

(→ `--read-only`, 비루트 `--user` 는 적용하지 않음. 할당 CPU 코어 수는 미답변.)

### 8.5 사용자 yskim3271 질문 (12-04, ROUGE-L vs ROUGE-Lsum) / 사무국 답변 (2026-12-04 05:26 UTC)
> 평가에는 ROUGE-Lsum F1이 적용됩니다. 해당 내용은 홈페이지의 대회 규정(Rules)에 반영하였습니다.

### 8.6 미답변 질문 (2026-12-05 시점)
- minsusun: 리더보드 점수가 어떤 제출본에 대한 것인지 알 수 있는지; SLO metric 수집·계산 과정.
- viokorea: 접수 이후 팀원 등록/변경 가능 여부.
- AutoclickerI (12-04 11:45 UTC): (1) attention 내부 런타임 activation(Q/K/P) INT8 양자화 허용 여부, (2) training-free 동적 block-sparse prefill / 후기 레이어 토큰·KV eviction 허용 여부, (3) 기동 시 `/model` 기반 무손실 패킹 및 `cudaHostAllocMapped`(pinned host memory, non-UVM) 허용 여부. **사무국 답변 없음.**
- minjaechoics (12-01): webhook 403 "IP is not allowed" → 사무국: n8n 등록 링크로 재등록 요청.

---

## 9. 외부 링크: 벤치마크 저장소 README — http://github.com/AISystemChallenge/2627 (Rules 페이지에서 링크)

파일: `client/bench.py`, `client/sample_workloads.py`, `client/requirements.txt`, `submissions/team_vllm/{Dockerfile,entrypoint.sh}`. 최근 push 2026-12-01.

Rules 와 다른/추가되는 문장만 인용:
> - 요청 수와 부하는 `bench.py`의 상수가 정합니다. 기본값은 60개 요청과 `RATE_RPS = 0.1`입니다.
> 채점은 `sample_workloads.py`의 `score()`가 합니다. 참가팀 서버의 출력과 정답의 **ROUGE-Lsum F1**(`rouge_score`의 `rougeLsum`)을 점수로 기록하고, 기준 판정은 평가 기준의 Baseline 대비 비율로 합니다).
> `summary.json` | 스테이지 집계 — 요청 수, 오류 수, `duration_s`, `req_throughput`, `output_tok_throughput`, `accuracy`(요청별 score의 평균)
> `tasks.log` | 요청별 표 — `in_tok`, `out_tok`, `TTFT s`, `E2E s`, `TPOT ms`, `Accuracy`
> data: {"choices":[{"text":" there", ...}]}   # 토큰마다 한 줄 — 첫 줄 도착 = TTFT … data: [DONE]  # 끝 = E2E latency

**참가팀 제출 규약 (README)**
> - **GPU 메모리는 24GiB만 사용 가능** (모델 weight 포함). vLLM의 `--gpu-memory-utilization`은 전체 메모리 대비 비율이라 그대로 두면 기동에 실패하므로, 시작 시점의 남은 메모리로 다시 계산해야 합니다.
> - CPU offload(가중치 · KV cache를 호스트 메모리로) 허용 — 컨테이너 메모리 한도 안에서
> - **제출**: 팀의 GitHub 저장소를 대회 사이트에서 한 번 등록한 뒤(저장소에 `AISystemChallenge`를 쓰기(Write) 권한 협업자로 초대하고 Releases webhook 설정), 직접 빌드한 이미지를 등록한 이름으로 `docker push ghcr.io/<owner>/<name>:<태그>` 하면 제출됩니다. `latest` 태그는 제출로 인정되지 않고, 새 태그를 push할 때마다 제출 1회로 처리됩니다. 팀당 하루 최대 1회(0시 KST 기준 초기화)입니다.

> - **Only 24GiB of GPU memory is usable** (including the model weights). vLLM's `--gpu-memory-utilization` is a ratio of the total memory, so leaving it as is makes startup fail; recompute it from the memory remaining at startup.
> - CPU offload (weights · KV cache to host memory) is allowed — within the container memory limit
> - The `latest` tag is not accepted as a submission, and each new tag you push counts as one submission. Each team may submit at most once per day (reset at 00:00 KST).

불일치 메모: README 의 "평가 기준" 절은 여전히 `ROUGE-L F1 Score` 라고 적혀 있으나, 같은 README 의 "워크로드" 절과 사이트 Rules(12/4 개정) 및 사무국 Q&A 답변은 `ROUGE-Lsum F1` 임. README 는 "Nvidia Driver 590.48.01", "512GiB", "15분" 항목이 없음(사이트 Rules 에만 추가됨). README 의 "vLLM `--gpu-memory-utilization` … 기동에 실패" 문장은 24GiB 상한이 **프로세스 시작 시점에 이미 GPU 가용 메모리를 제한하는 형태**임을 시사하지만, 사무국은 적용 방식 비공개라고 답변.

---

## 10. Submission Guide — https://aisystemchallenge.github.io/submission/ (= /submission-guide/)

### 10.1 핵심 요약 (원문)
> 참가 팀은 등록을 한 번 마치면, 그 뒤로는 직접 빌드한 이미지를 등록한 이름으로 `docker push`할 때마다 정식 release가 자동으로 만들어지고 제출 알림이 운영팀에 전달됩니다. 등록할 때는 이미지 이름의 마지막 부분만 적습니다.

> 그 뒤 제출마다 `docker push`: 이미지를 직접 빌드해 등록한 이름에 새 tag를 붙여 `docker push`합니다. 등록을 마친 뒤에 push하세요. 그러면 push → release 자동 생성 → 제출 메일(운영팀 알림) 순서로 진행되고, 보통 1분 안에 끝납니다. 시험용과 제출용의 구분은 없어서 `latest`와 `aisc-registration`이 아닌 새 tag는 모두 제출입니다

> Actions가 제출 이미지를 빌드하지 않고, 저장소 루트에 Dockerfile이 있을 필요도 없습니다. 이미지에 `LABEL`을 넣을 필요도 없습니다. 참가자는 로컬에서 빌드한 이미지를 `docker push`만 하고, 저장소의 workflow는 등록 때 패키지를 연결하는 일(link job)과 push된 tag의 release를 만드는 일(release job)만 합니다.

### 10.2 참가자 준비물 (표 원문)
> | GitHub 저장소 | commit이 하나 이상 있어야 합니다. 빈 저장소(commit 0)는 등록할 수 없습니다. 저장소의 Actions가 켜져 있어야 합니다. 이미지를 이 저장소에서 빌드할 필요는 없습니다. |
> | Collaborator | `AISystemChallenge`를 Write 이상 권한으로 초대합니다. 조직 저장소는 Collaborators and teams에서 초대합니다. 초대는 시스템이 자동으로 수락합니다. |
> | Webhook | 이벤트는 Releases만 선택합니다. Payload URL과 Secret은 등록 화면에서 복사합니다. |
> | GHCR 이미지 이름 | 마지막 부분만 입력합니다(예: `my-server`). 전체 이름은 시스템이 `ghcr.io/<저장소 소유 계정>/<입력한 이름>`으로 만들고, 계정은 등록 저장소를 소유한 계정입니다. tag는 붙이지 않습니다. 영문 소문자와 숫자로 쓰고, 구분 문자(`.`, `_`, `__`, `-`)는 글자 사이에만 쓸 수 있으며 100자 이하입니다(대문자는 소문자로 바뀝니다). `a/b/c` 같은 계층 이름이나 다른 계정의 이름은 쓸 수 없습니다. 권장은 저장소 이름과 같게 하는 것입니다. 등록할 때 이미지가 없어도 됩니다. |
> | GitHub PAT(classic) | 이미지를 push하는 데 `write:packages` 권한이 필요합니다. `docker login ghcr.io`에만 쓰고 저장소에 commit하지 마세요. |
> | Docker | 이미지를 직접 빌드하고 `docker push`할 수 있는 환경입니다. |

### 10.3 등록 절차 (요약 + 원문 발췌)
- 등록 Form(n8n) 에서 개인정보 동의 → 팀장 이메일 6자리 코드 인증(10분 내, 오입력 5회·메일 4통 한도) → 팀 정보, GitHub 저장소 주소, GHCR 이미지 이름(마지막 부분) 입력.
- 저장소 설정: Collaborator `AISystemChallenge` Write 초대; Webhook(Payload URL/Secret 복사, Content type `application/json`, SSL verification 활성, 이벤트 Releases 만, Pushes 해제, Active).
- 「설정 완료 · 자동 연결 테스트 시작」 → 시스템이 순서대로: 초대 수락 → 쓰기 권한 확인 → 이미지 이름 확인 → `.github/workflows/aisc-submission.yml` commit → 패키지 연결 확인(link job 이 `hello-world` 자리표시 이미지를 `aisc-registration` tag 로 push) → 임시 draft release 생성 → webhook 도착 확인 → 임시 draft release 삭제.
> Payload URL과 Secret은 저장소마다 고정입니다. 같은 저장소를 다시 등록해도 값이 같고, 이미 대회 webhook이 있다면 그대로 두면 됩니다. webhook은 하나면 충분합니다. 여러 개를 만들면 같은 알림이 그 수만큼 전달됩니다.

### 10.4 workflow (`.github/workflows/aisc-submission.yml`)
> 모든 팀에 같은 내용이고 `AISC_IMAGE` 값(등록한 이미지 이름)만 다릅니다.
> commit message는 `chore: add AI System Challenge submission workflow (image ghcr.io/…)`입니다.
> | link | 이 파일이 commit(push)될 때 … 와 Actions 탭에서 Run workflow를 누를 때. … 패키지 이벤트로는 실행되지 않습니다. | 자리표시 이미지 `aisc-registration`을 push해 이미지 패키지를 만들고 이 저장소에 연결합니다. 제출이 아닙니다. |
> | release | 패키지 이벤트(`registry_package`)가 올 때 | push된 tag 이름의 정식 release를 만듭니다. 이것이 제출입니다. |
> workflow에 주어진 권한은 `contents: write`(release를 만들 때)와 `packages: write`(link job이 자리표시 이미지를 push할 때)뿐이고, 둘 다 저장소의 `GITHUB_TOKEN`으로 씁니다.
> | `AISC_IMAGE` | 등록한 이름입니다. 바꾸면 제출 이미지를 찾지 못하니 바꾸지 마세요. |

release job 의 release 본문 형식:
> 그 밖의 모든 경우에 push된 tag 이름의 정식 release(pre-release도 draft도 아님)를 저장소 기본 branch에 만듭니다. 제목은 tag이고, 본문은 `제출 이미지 <AISC_IMAGE>:<tag> (<digest>) — GHCR push로 자동 생성`입니다.

템플릿 yml 핵심 (https://aisystemchallenge.github.io/submission/examples/aisc-submission.yml):
```yaml
on:
  registry_package:
    types: [published, updated]
  push:
    paths:
      - .github/workflows/aisc-submission.yml
  workflow_dispatch:
permissions:
  contents: write
  packages: write
env:
  AISC_IMAGE: ghcr.io/<owner>/<name>
```
release job 의 tag 검증 정규식: `^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$`; `latest`, `aisc-registration`, 이미 release 가 있는 tag, 등록 이름이 아닌 패키지, tag 없는 이벤트는 건너뜀.

### 10.5 제출하는 방법 / 제출 규칙 (원문)
> echo <PAT> | docker login ghcr.io -u <GitHub 사용자명> --password-stdin
> PAT는 비밀번호와 같습니다. 저장소, 이미지, 공개 문서에 넣거나 commit하지 마세요.
> 등록을 마친 뒤에, 등록한 이름에 새 tag를 붙여 빌드하고 push합니다. 이름은 모두 소문자여야 합니다.
> docker build -t ghcr.io/<owner>/<name>:v1.0.0 .
> docker push ghcr.io/<owner>/<name>:v1.0.0
> 직접 push해 만든 패키지(등록 전이나, 패키지를 지운 뒤)는 저장소에 연결되지 않아 `registry_package` 이벤트가 이 저장소에 오지 않고, release도 제출도 생기지 않습니다
> 잠시 뒤 저장소의 Releases에 tag와 같은 이름의 release가 생기고, 운영팀에 제출 알림이 전달됩니다. push부터 보통 1분 안에 끝납니다.

**제출 규칙**
> - 새 tag를 push하면 제출입니다. 시험용과 제출용의 구분은 없어서 `latest`와 `aisc-registration`이 아닌 새 tag는 모두 제출입니다. workflow는 pre-release나 draft를 만들지 않고 항상 정식 release를 만듭니다.
> - `latest` tag는 제출하지 않습니다. `docker push`에 tag를 붙이지 않으면 `latest`가 올라가는데, 그것이 실수로 제출이 되지 않게 하려는 규칙입니다. 항상 버전 tag(예: `v1.0.0`)를 붙이세요.
> - `aisc-registration` tag는 제출하지 않습니다. …
> - 같은 tag를 다시 push해도 다시 제출되지 않습니다. 그 tag의 release가 이미 있으면 workflow가 건너뜁니다. 다시 제출하려면 새 tag(예: `v1.0.1`)로 push하세요.
> - tag 규칙: tag는 영문, 숫자, `_`, `.`, `-`만 쓰고 128자 이하여야 하며, 첫 글자는 영문, 숫자, `_` 중 하나입니다(예: `v1.0.0`). 규칙에 맞지 않으면 workflow가 오류로 멈추고 release를 만들지 않습니다.

English:
> - Pushing a new tag constitutes a submission. There is no distinction between test and official submissions. Every new tag other than `latest` and `aisc-registration` is treated as a submission. The workflow always creates an official release, never a pre-release or draft.
> - The `latest` tag is not submitted. If `docker push` is used without an explicit tag, `latest` is pushed. This rule prevents accidental submissions. Always use a version tag (e.g., `v1.0.0`).
> - Pushing the same tag again does not create another submission. If a release with that tag already exists, the workflow skips it. To submit again, push a new tag (e.g., `v1.0.1`).
> - Tag naming rules: Tags may contain only letters, numbers, `_`, `.`, and `-`, must be no longer than 128 characters, and must begin with a letter, number, or `_` (e.g., `v1.0.0`).

주의: Submission Guide 페이지에는 **1일 1회 제한이 적혀 있지 않음** (Challenge 페이지와 2627 README 에만 있음). 즉 "push 하는 새 tag 하나 = 제출 1회" 이고, 하루 2번째 push 는 평가되지 않으며(Challenge 페이지), 평가 오류도 횟수에 포함됨.

### 10.6 push 때 일어나는 일 / 이미지 규칙 / 거부 조건 (원문)
> - 시스템이 release의 webhook을 받고, 서명과 저장소를 확인합니다.
> - 저장소에 연결된 GHCR 패키지 중 release tag와 같은 tag의 버전을 GitHub를 통해 조회합니다. release 직후에 찾고, 이미지가 아직 없으면 약 5분 뒤 한 번 더 찾습니다. release 본문에 이미지 주소를 적지 않아도 됩니다.
> - 운영팀에 알림을 보냅니다. 알림에는 pull 주소와 digest가 들어갑니다.
> 두 번째 확인 때도 패키지 목록에서 tag를 찾지 못하면 알림에서 이미지가 빠질 수 있습니다. 그런 경우에는 운영팀에 문의하세요.

이미지 규칙
> 같은 계정 + 저장소에 연결 + tag 존재, 세 가지를 모두 만족해야 합니다.
> - 같은 계정은 push한 개인이 아니라 저장소를 소유한 계정을 기준으로 합니다. 그래서 팀원 누구나 push할 수 있습니다.
> - 연결은 이미지가 그 저장소의 패키지로 묶여 있다는 뜻입니다. … 이미지의 `LABEL`은 연결에 쓰이지 않습니다.
> - tag는 release tag와 같아야 합니다.

digest
> digest는 이미지 manifest의 `sha256` 지문(content address)입니다. tag(`v1.0.0` 같은 이름)는 나중에 다른 빌드로 옮겨갈 수 있지만, digest는 그 빌드 하나에 고정됩니다. 그래서 알림에는 digest가 함께 들어가고 … `docker pull ghcr.io/<owner>/<image>@sha256:…` … multi-arch 이미지는 index의 digest를 씁니다.

거부되는 경우
> - 다른 계정의 이미지
> - 저장소에 연결되지 않은 패키지. 개인에게 직접 읽기 권한을 준 것만으로는 연결로 인정하지 않습니다.
> - tag가 없는 경우. 5분 뒤 재확인한 뒤에도 없을 때입니다.
> - 조회에 실패한 경우

FAQ 발췌
> 이미지를 public으로 해야 하나요? 아니요. public 여부보다 저장소에 연결돼 있는지가 중요합니다.
> release 본문에 pull 주소를 꼭 적어야 하나요? 아니요. release는 release job이 자동으로 만들고, 시스템이 저장소에 연결된 패키지에서 release tag와 같은 tag를 찾습니다.
> workflow 파일을 고쳐도 되나요? 고치지 않는 것을 권장합니다. `AISC_IMAGE`는 바꾸지 마세요.
> 제출 workflow만 직접 추가하면 되나요? 아니요. 등록 1회(Collaborator 초대, webhook, 자동 연결 테스트)는 따로 해야 합니다.
> 이전에 등록한 팀은 어떻게 하나요? 이전 안내(release를 발행하면 workflow가 이미지를 빌드하던 방식, 또는 이미지에 `LABEL`을 넣으면 패키지가 연결된다고 안내했던 방식)로 등록한 팀의 저장소에는 이전 workflow 파일이 남아 있습니다. 같은 저장소와 이미지 이름으로 다시 등록하면 자동 연결 테스트가 파일을 새 내용으로 갱신하고 …

---

## 11. 실무 체크리스트 (사이트 규정에서 도출)

- 이미지: 추천 베이스 3종 중 하나(digest 고정). 모델은 이미지에 포함 금지, `/model` 읽기 전용 마운트 사용. `MODEL_PATH=/model`, `SERVED_MODEL_NAME=submission`, `PORT=8000` 환경변수 준수.
- API: `0.0.0.0:${PORT}` 에 `GET /v1/models`(모델명 `submission`), `POST /v1/completions` `stream=true` SSE. 더미 첫 토큰 등 타이밍 위조 금지. `prompt/max_tokens/temperature` 변경 금지. 서버가 보내는 usage 는 무시됨(클라이언트가 지정 토크나이저로 재계산).
- 자원: GPU 24GiB(weight 포함, 전 실행 과정) — UVM/managed memory, 별도 프로세스 은닉 금지. 호스트 메모리·shm 512GiB. `--cap-drop ALL`, 인터넷 차단, `--read-only`/`--user` 미적용. 드라이버 590.48.01. 멀티 GPU·외부 노드·네트워크 금지.
- 준비: 컨테이너 시작 → `/v1/models` + 1토큰 생성 성공까지 15분 이내.
- 정확도: ROUGE-Lsum F1, 평균 ≥ Baseline 95%, 요청별 ≥ Baseline 60%. Baseline = A100, Qwen3.5-9B BF16, KV BF16.
- SLO: TTFT·TPOT 각각 ≤ 사무국 Baseline 단독실행(cold, prefix cache 미재사용) 값의 10배, **요청별** 판정. 오류(HTTP/연결끊김/Timeout/OOM) 0건.
- 허용: 프레임워크 선택·수정, 커스텀 커널, KV paging/prefix caching/CPU offloading/KV 양자화/eviction/chunked prefill/admission control, 오픈소스(출처·라이선스 명기), 체크포인트 내장 MTP speculative decoding, 프롬프트/출력에서 추출한 후보 토큰 검증(n-gram 류), 임베딩 테이블 CPU 상주, 공개 데이터 기반 calibration 파일 포함.
- 금지: 모델 교체·추가 학습·증류·별도 draft/proxy 모델, weight 정밀도 변경(BF16 고정), 응답 캐싱, 사전 계산 KV 이미지 포함, 평가 하네스 조작.
- 제출: `docker push ghcr.io/<owner>/<name>:<new-tag>` (소문자, `latest`/`aisc-registration` 제외, 같은 tag 재push 무효). 팀당 1일 1회, 00:00 KST 리셋, 오류 난 평가도 횟수 포함. 마감 2027-01-02 (토) 23:59:59 KST. 유효 결과 중 최고 QPS 반영.
- 사후: 재현 불가/자료 미제출 시 무효. 상위 8팀 2027-01-17 오프라인 발표. 최종 = 1차 QPS + 2차 발표 종합.
- 문의: aisys.info@samsung.com 또는 /qna/ giscus 스레드.

---

## 12. Claims to verify

(a) **KV cache CPU offloading is explicitly allowed** — **CONFIRMED**
- https://aisystemchallenge.github.io/rules/ (허용): "KV cache 관리 기법 일체: paging, prefix caching, CPU offloading, KV 양자화, eviction, chunked prefill, admission control 등 (단, 정확도 조건 충족 필요)" / "All KV cache management techniques: paging, prefix caching, CPU offloading, KV quantization, eviction, chunked prefill, admission control, etc. (accuracy requirements must be satisfied)"

(b) **Weight CPU offload is allowed** — **CONFIRMED (벤치마크 저장소 README 기준; 사이트 Rules 페이지 자체에는 NOT FOUND)**
- Rules 페이지의 허용 항목은 KV cache 맥락의 "CPU offloading" 만 명시하고, weight offload 는 언급 없음. 금지 항목 중 weight 관련은 "모델 weight 정밀도 변경 (BF16 고정)" 만.
- Rules 가 링크한 http://github.com/AISystemChallenge/2627 README "참가팀 제출 규약": "CPU offload(가중치 · KV cache를 호스트 메모리로) 허용 — 컨테이너 메모리 한도 안에서" / "CPU offload (weights · KV cache to host memory) is allowed — within the container memory limit"
- 보조: Q&A 사무국 공지 10번 "BF16 토큰 임베딩 테이블을 CPU 메모리에 저장하고 필요한 벡터만 GPU로 전송하는 방식이 허용되나요? → 허용됩니다." (https://github.com/AISystemChallenge/AISystemChallenge.github.io/discussions/1)
- 미결: `cudaHostAllocMapped`(pinned, non-UVM) 사용 허용 여부 질문(AutoclickerI 12-04)은 미답변.

(c) **UVM/managed memory to bypass the GPU cap is banned** — **CONFIRMED**
- https://aisystemchallenge.github.io/rules/ (금지): "GPU 메모리 상한 우회: UVM/managed memory, 별도 프로세스에 메모리 은닉 등" / "Circumventing GPU memory limits: UVM/managed memory, concealing memory usage in separate processes, etc." 위반 시 "아래의 제한 사항을 위반하면 실격처리 됩니다."
- 보조: Q&A 공지 4번 "GPU 메모리 24GiB 상한은 어느 범위까지 적용되나요? → 모든 실행 과정에 적용됩니다."

(d) **SLO (TTFT/TPOT ≤10× single run) is judged per request, not on averages** — **CONFIRMED (Q&A 사무국 답변; Rules 페이지 본문에는 판정 단위 미기재)**
- Rules: "TTFT 및 TPOT의 SLO 임계값은 오프라인 단독 실행(Single Run) 환경에서 다른 워크로드의 간섭 없이 측정한 각 지표의 10배로 설정" (단위 미명시)
- https://github.com/AISystemChallenge/AISystemChallenge.github.io/discussions/1 사무국(2026-12-02): "SLO 충족 여부는 개별 요청 단위로 판정하며, TTFT 및 TPOT의 SLO 임계값은 Baseline 시스템의 단독 실행 측정값을 기준으로 설정됩니다."
- 같은 스레드 사무국 공지(2026-12-04) 2번: "SLO 임계값은 어떤 단위로 적용되나요? → 개별 요청 단위로 적용됩니다." 1번: "사무국 Baseline 측정값을 기준으로 하며, 제출 컨테이너도 동일 서버에서 실행됩니다."

(e) **The single-run baseline is measured cold (no prefix cache reuse)** — **CONFIRMED (Q&A 사무국 답변; Rules 페이지에는 NOT FOUND)**
- https://github.com/AISystemChallenge/AISystemChallenge.github.io/discussions/1 사무국(2026-12-02) 6번: "SLO 임계값은 각 요청에 대해 이전 요청의 Prefix Cache가 재사용되지 않는 Cold 조건에서 측정합니다."

(f) **MTP speculative decoding using the checkpoint's own MTP head is allowed while draft models are banned** — **CONFIRMED (금지는 Rules, MTP 허용은 Q&A)**
- Rules (금지): "지정 모델 교체, 추가 학습·증류, 별도 draft/proxy 모델 도입" / "Replacing the designated model, additional training or distillation, introducing separate draft/proxy models"
- Q&A 사무국(2026-12-02) 3번: "지정 모델의 체크포인트에 포함된 MTP를 활용한 Speculative Decoding은 허용됩니다."
- Q&A 공지(2026-12-04) 9번: "별도 Draft 모델 없이 해당 요청의 프롬프트나 출력에서 추출한 후보 토큰을 지정 모델로 검증하는 방식이 허용되나요? → 허용됩니다."

(g) **Container host memory limit is 512 GiB** — **CONFIRMED**
- https://aisystemchallenge.github.io/rules/: "Docker내 CPU 가용 메모리 및 shared memory: 512GiB" / "Available CPU memory and shared memory within the Docker container: 512GiB" (호스트 전체는 "시스템 메모리 1,024GiB")
- Q&A 사무국(2026-12-02) 4번: "컨테이너에서 사용 가능한 호스트 메모리 한도는 512GiB입니다." / 공지 5번: "CPU 메모리 및 shm 한도는 512GiB입니다."

(h) **15-minute readiness limit** — **CONFIRMED**
- https://aisystemchallenge.github.io/rules/: "/v1/models 응답과 1토큰 생성이 모두 성공해야 준비 완료로 판정 — 컨테이너 시작 후 준비 완료 판정까지 15분" / "Readiness requires both a successful /v1/models response and successful one-token generation — Time allowed from container startup to readiness: 15 minutes"
- Q&A 사무국(2026-12-02) 7번: "컨테이너 시작부터 준비 완료까지 15분의 제한 시간이 적용됩니다."

(i) **Workload/arrival scenario details are not disclosed** — **CONFIRMED**
- https://aisystemchallenge.github.io/rules/: "※ 본 평가는 비공개 시나리오를 사용하므로, 제공된 샘플 시나리오로 측정한 점수는 리더보드 점수와 다를 수 있습니다." / "This evaluation uses private scenarios …"; 핵심 평가 원칙 "비공개 LLM serving 시나리오에서 가장 높은 처리량(QPS)" / "undisclosed LLM serving scenarios"
- Q&A 사무국(2026-12-02) 1번: "요청 도착 방식, 도착률, Stage 수, 총 요청 수 등 세부 평가 시나리오는 비공개입니다." 추가로 4번 "GPU 메모리 24GiB 상한의 적용 방식은 공개하지 않습니다."
- 공개된 힌트만: 샘플은 "InfiniteBench의 특정 태스크 일부로 ~수십만 토큰 길이의 요청"; 샘플 클라이언트 기본값 "60개 요청과 `RATE_RPS = 0.1`" (2627 README).

(j) **Daily submission limit and what resets it** — **CONFIRMED**
- https://aisystemchallenge.github.io/challenge/: "성능 평가 제출은 팀당 1일 1회로 제한됩니다. 제출 횟수를 초과한 경우 성능 평가가 진행되지 않으며, 평가 과정에서 오류가 발생한 경우에도 제출 횟수에 포함됩니다." / "성능 평가 제출 횟수는 매일 00:00(KST)을 기준으로 초기화됩니다." / "Performance evaluation submissions are limited to once per day per team. Submissions exceeding this limit will not be evaluated, and errors occurring during evaluation also count toward the submission limit." / "The performance evaluation submission count resets daily at 00:00 KST."
- 제출 1회의 정의 — https://aisystemchallenge.github.io/submission/: "새 tag를 push하면 제출입니다. 시험용과 제출용의 구분은 없어서 `latest`와 `aisc-registration`이 아닌 새 tag는 모두 제출입니다." / "같은 tag를 다시 push해도 다시 제출되지 않습니다."
- 2627 README: "`latest` 태그는 제출로 인정되지 않고, 새 태그를 push할 때마다 제출 1회로 처리됩니다. 팀당 하루 최대 1회(0시 KST 기준 초기화)입니다."

### 사이트 어디에도 없는 항목 (NOT FOUND)
- QPS 의 정확한 수식(총 요청 수 / wall-clock 인지, 스테이지별 집계인지). 샘플 클라이언트는 `req_throughput`, `output_tok_throughput`, `duration_s` 를 출력(README).
- 개별 요청 timeout 값 (오류 0건 조건에 "Timeout" 만 열거).
- GPU 24GiB 상한 강제 메커니즘 (사무국: 비공개).
- 동점(tie-break) 처리 규칙.
- 할당 CPU 코어 수, 구체 `docker run` 옵션(`--read-only`/`--user` 는 미적용이라고만 답변).
- 짧은 출력 요청의 TPOT 임계값 하한/예외 (사무국: 구체 답변 거절).
- attention 내부 activation INT8, block-sparse prefill, `cudaHostAllocMapped` 허용 여부 (질문 미답변).
