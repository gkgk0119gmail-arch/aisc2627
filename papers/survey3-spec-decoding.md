# Survey 3: lossless speculation beyond a 1-token MTP draft

Written 2026-12-08. Scope: ways to raise accepted tokens per decode step above the current 1.7 (checkpoint MTP head,
1 draft token, acceptance ~0.70) on Qwen3.5-9B in vLLM 0.34.0, greedy, outputs unchanged (draft, verify with the full
model, keep only tokens equal to its argmax). No separate draft model (rule + memory).

## Evidence tags

- **[S]** vLLM **v0.34.0** source or docs read directly from the release tarball (tag `v0.34.0`, published 2026-11-16).
- **[R]** paper / blog full text read through an automated page reader (it extracts table values; re-open the table
  before citing a number in a report).
- **[A]** abstract or search snippet only.
- **[L]** our own measurement, from `../EXPERIMENTS.md`.
- **[I]** my inference or arithmetic.

## Bottom line

1. **No draft-model-free method beats a 0.70-acceptance learned head on abstractive book summaries.** The n-gram
   family (prompt lookup, suffix tree/automaton, CopySpec, ANPD) reports 1.7-2.6 tokens/step on CNN/DM, but those are
   extractive summaries of ~800-token news articles written by Vicuna-class models. On narrative summaries the copy
   rate is far lower (LLM story summaries: 3-5 % of trigrams and ~1-2 % of 4-grams occur in the source [R]), and our
   own simulation gave 1.08 tokens/step [L]. Used *instead of* MTP they lose; used *in addition* they add little on
   summaries.
2. **The lever that clears +10 % on summaries is making deeper MTP drafts cheaper, not a different drafter.**
   MTP K=2 already gave -8 % TPOT locally [L]. About half of every MTP pass is the 2 GB LM head [L]; restricting the
   *draft* LM head to a 16-32k-row BF16 subset (FR-Spec idea, verification keeps the full head) removes most of that.
   Estimate: ~2.0 tokens/step at about +2 % step cost, i.e. **-12 to -15 % decode time per summary token** [I].
3. **Copy-aware hybrid (suffix match when the model is copying, MTP otherwise) is worth it only for the "next
   sentence" answers**: 2.0 -> ~3.5-4.5 tokens/step there with K=3-4 draft slots, about 4 % of all decode steps [I],
   and a ~2x better TPOT margin for those requests. On summaries it adds an estimated +0.05-0.15 tokens/step [I].
4. **Tree / top-k verification is right at the 10 % line (+8-12 % tokens/step [I]) and is the most expensive thing to
   build**: vLLM 0.34 verifies chains only [S], tree masks are needed in the 8 attention layers, and each tree node
   needs its own 48 MiB recurrent-state copy in the 24 GDN layers. Not recommended.
5. A constraint that the "extra rows are nearly free" premise misses: **in vLLM's GDN backend every speculative slot
   holds one recurrent-state page per running sequence** [S], ~48 MiB each [L]. Rows are cheap in time, not in
   memory. K=8 (vLLM's suffix default) would cost +0.33 GiB per running sequence over today's K=1; K must stay at
   2-4.

## 1. Cost model for our regime

Chain draft with conditional acceptances a1, a2, ... and K slots: tokens/step = 1 + a1 + a1·a2 + ... (K terms).
Geometric case (constant a): (1 - a^(K+1)) / (1 - a); a = 0.7 gives 1.70 / 2.19 / 2.53 / 3.33 for K = 1 / 2 / 3 / inf.

What our TPOT numbers imply [I, from L]: step with one MTP pass = 37.1 ms x 1.70 = 63 ms; one more MTP pass costs
5-6 ms [L]. K=2 at 34.0 ms/token -> (63 + 5.5) / 34.0 = **2.02 tokens/step**, so a1·a2 = 0.32 and **a2|1 = 0.45**.
K=3 gives 2.02 (book 32) to 2.13 (book 5): the third position adds 0-0.13. The head's acceptance decays fast with
depth on this workload (EAGLE-style heads trained for multi-step drafting stay at 0.65-0.79 per position [R]).
These are back-computed from TPOT under an assumed step cost. `vllm:spec_decode_num_accepted_tokens_per_pos` (used in
`tests/v1/e2e/spec_decode/mtp/qwen3_5/test_mtp.py` [S]) gives the per-position rates directly; read it before
deciding anything.

Consequence: time per token = (c + K_mtp · d) / tokens-per-step, with c = 57.5 ms, d = 5.5 ms locally. The only
terms that can move are d (draft cost) and the acceptance of positions >= 2.

## 2. Q1 - methods without a separate draft model

Numbers are speedup over autoregressive decoding and mean accepted tokens per step (MAT, includes the bonus token).
"Sum" = the summarization slice (CNN/DM) of Spec-Bench unless stated.

| Method | Needs | Reported numbers (task) | Tree? | Tag |
|---|---|---|---|---|
| Prompt lookup (PLD) | nothing | 2.4x avg on CNN/DM + HAGRID, Mistral-7B, n=3, 10 tokens (author's README). Sum, as rerun by later papers: 2.26-2.62x, MAT 2.61 (Vicuna-7B), 1.85-2.47x (13B), 1.72-2.13x (33B), **1.41x (Llama-3-8B)**, 1.63x / 1.82 (Llama-3.1-8B) | no | R |
| SuffixDecoding | suffix trees over prompt + past outputs | AgenticSQL 5.35x / 6.35; SWE-Bench 2.45x / 7.82; Spec-Bench 1.66x / 1.77; **Sum 1.62x / 1.70** (Llama-3.1-8B) | optional | R |
| SAM-Decoding | suffix automaton (prompt + static corpus) | Spec-Bench MAT 2.30 / 1.84x (Vicuna-7B); Sum 1.50x (Llama-3-8B), 2.23x (Vicuna-13B), 1.98x (33B) | no | R |
| REST | 12-27 GB external datastore | MT-Bench 1.69x, HumanEval 2.36x; Sum 1.12-1.42x; struggles with in-context copying | yes (64-node trie) | R |
| Token Recycling | 2 MB matrix of top-8 successors from past logits | MAT 2.70 / 2.03x (Vicuna-7B); Sum 1.94x (PLD beats it there: 2.36x); Llama-3.1-8B Sum 2.22x / 2.61 | **yes, 81 nodes** | R |
| ANPD | multi-level n-gram table from prompt + output | CNN/DM 1.70-2.91x, XSum 1.66-3.12x; draft hit ratio 20.6 % in the case study | no | R |
| CopySpec | hash of 3-token windows of the context, copy 10 | CNN/DM 1.31x (Llama-3.1-70B) to 2.35x (Qwen2.5-72B), up to 82 % tokens copied | no | R |
| PLD+ | PLD, occurrence ranked by induction-head attention or layer-9 hidden-state similarity | CNN/DM 3.3-3.4x vs PLD 2.62x (Vicuna-7B); no gain on 33B; Llama-2-7B 1.87 -> 2.12x | no | R |
| LogitSpec (2025) | n-gram retrieval seeded by top-k of the last logit | CNN/DM MAT 3.28 / 2.61x (Vicuna-7B), 2.90 / 2.17x (13B) | yes | R |
| Lookahead decoding (Jacobi) | special 2-D mask, 56-120x extra tokens/step | CNN/DM step compression 1.72, 1.57x; XSum 1.77, 1.60x; Sum 1.2-1.3x in others' reruns | yes (mask) | R |
| Lookahead (Ant, trie) | trie of prompt + output branches | RAG 5.4x, Dolly 2.1x, production summarization 2.66x | yes | R |
| Draft & Verify (Self-SD) | skip ~half the layers, offline search | CNN/DM 1.41-1.99x, XSum 1.22-1.60x, acceptance ~0.92 | no | R |
| SWIFT | layer skip chosen on the fly | CNN/DM 1.28-1.43x, M = 3.5-4.3 | no | R |
| LayerSkip | **model trained** with layer dropout + early-exit loss | CNN/DM 1.81-1.86x (69-75 % acceptance), XSum 1.34-1.54x | no | R |
| Kangaroo | **trained** 67M adapter on layer 2-3 exit | Spec-Bench 1.50x; Sum 1.50x, compression 1.87 | no | R |
| NgramRL (2026-10) | per-prompt n-gram table from earlier rollouts of the same prompt | 3.6-7.8 tokens per forward, warm cache only | no | A |
| GPU suffix decoding, vLLM 0.34 blog (2026-11) | - | own history only 1.65 tokens/step, with cross-request corpus 1.94 (Qwen2.5-1.5B, repetitive mix); "RAG and summarization" 1.13-1.16x at concurrency 32; 24K-token prompts 1.04-1.15x | no | R |

Reading for our setting [I]:

- **n-gram / suffix family.** Gain = copy rate. Strong on CNN/DM with Vicuna (extractive), much weaker on newer
  models (Llama-3-8B: PLD 1.41x) and on abstractive narrative text. Alone, below MTP's 1.7 on our summaries
  (1.08 measured [L]). On the "next" answers it is far above MTP (6.1 [L]).
- **Token Recycling.** Its 2.7 MAT comes from an 81-node tree; with updates from accepted tokens only (the chain-like
  case) MAT falls to 1.63 [R]. As a chain it is a bigram table and does not beat a trained head.
- **Layer-skip self-speculation (Draft & Verify, SWIFT, LayerSkip, Kangaroo).** The draft streams 45-50 % of the
  weights per draft token. In a bandwidth-bound step that is half a step per draft token, and the papers' net
  speedups (1.3-2.0x on compute-bound hardware) are at or below what MTP gives now. LayerSkip and Kangaroo also need
  training (banned). Skipped GDN layers would additionally need their own recurrent state. Reject.
- **Jacobi lookahead, REST.** Tree/mask required, MAT 1.5-1.8, REST needs an external datastore. Reject.
- **2025-2026.** Nothing training-free changes the picture. The useful ideas are orthogonal: FR-Spec (draft-side
  vocabulary truncation, section 6-B), STree (trees on SSM hybrids, section 3), CopySpec / SuffixDecoding-hybrid /
  SAM (copy drafter + learned drafter, section 4). EAGLE-3 (tau 5.0-6.5 on CNN/DM [R]) and the block drafters vLLM
  0.34 ships (DFlash, DSpark, XPress, LiLiCorr [S]) all need trained weights: banned, and no head for the 9B model
  was found (community EAGLE-3 heads for other Qwen3.5 sizes report acceptance length ~2.0 [A]).

## 3. Q2 - tree / multi-candidate verification

**Formula** (Sequoia, Prop. 3.4 [R]): expected tokens per step F(T) = sum over tree nodes v of f(v), where f(v) is
the product of acceptance probabilities along the path root -> v, f(root) = 1. Under the positional-acceptance
assumption the probability depends only on the child rank k. Bounds [R]: a single chain <= 1/(1-p1); an infinitely
deep binary tree <= 1/(1-p2') with p2' the top-2 acceptance; k independent chains add at most 1.

**Rank-k acceptance under greedy verification** [R]:

- SpecInfer Table 1 (LLaMA-7B verifying a 68M draft, greedy): top-1 62-70 %, top-2 72-81 %, top-3 77-85 %,
  top-5 82-89 %. So +9-12 points from the 2nd candidate, +4-5 from the 3rd.
- Sequoia App. E (Llama3-70B / 8B, CNN/DM): rank acceptance 0.773, 0.104, 0.040, 0.021, 0.013, ...
- Medusa: tree attention lifts speedup ~1.5x -> ~1.9x. EAGLE-1: chain tau 3.20 -> tree 3.94 (+0.6-0.75, ~+23 %),
  speedup +0.3-0.5. SpecInfer Table 2: width 1 -> 3 gives 2.2-2.9 -> 2.9-3.6 tokens/step (greedy, depth 8).
- **STree** (2025, the only tree work on an SSM hybrid; MambaInLlama-8B, 50 % Mamba2 layers, greedy): chain-of-4
  tau 2.04-2.34 -> 13-node tree 2.47-2.83 (+21 %), but speed only +1-3 % on a 3090 and slightly *slower* on an H100;
  the authors say it "will not universally improve generation speed".

**Applied to a 0.70 head** [I], using rank acceptances (0.70, 0.10, 0.04) at depth 1 and (0.45, 0.10) at depth 2:

| Draft shape | MTP passes | tokens/step |
|---|---|---|
| chain K=1 (today) | 1 | 1.70 |
| 2 / 3 / 5 siblings at depth 1, from the same MTP logits | 1 | 1.80 / 1.84 / 1.87 |
| chain K=2 | 2 | 2.02 |
| 3 siblings + 1 child under the best | 2 | 2.16 |
| 3 siblings, children under the best two, 2 children under the best | 2 | 2.27 |

So top-k adds **+6-10 % at K=1 and up to +12 % at equal draft passes**, if the head's rank-2/3 mass resembles the
literature. This is measurable offline at no risk: histogram the rank of the verified token inside the MTP draft
logits.

**Implementation cost.**

- Attention layers: every node attends to the committed prefix plus its ancestors only; position = depth; after
  verification the accepted path's K/V must be compacted into contiguous cache slots (Medusa/EAGLE reorder by index,
  SpecInfer walks the tree depth-first [R]). vLLM's paged decode kernels take per-request sequence lengths, not a
  per-query mask, and the lookahead slots are positional; a tree needs a mask-capable kernel and slot != position.
- GDN layers: each node needs the state of its parent, not of the previous row. STree's trick (accumulate per-token
  log-decays along root paths) requires a **diagonal** state transition [R]; Gated DeltaNet's transition
  (I - beta·k·k^T) is not diagonal, so it does not carry over [I]. The alternative is one explicit state per node:
  48 MiB per node per sequence.
- vLLM 0.34: no tree code in `vllm/v1/worker/gpu/spec_decode/` (only the phrase "non-tree speculation" in a config
  docstring) [S]; the rejection sampler, the scheduler's lookahead slots and the GDN backend
  (`spec_state_indices_tensor: [batch, num_spec + 1]`, chain semantics) would all change.

Verdict: highest cost of all candidates for a gain at the 10 % line. Do the rank histogram; build nothing unless
rank 2+3 turns out >= 0.2.

## 4. Q3 - combining an n-gram/suffix drafter with a learned head

Published or shipped schemes, all "copy drafter has precedence when it is confident, else the learned drafter":

| Scheme | Switch rule | Result | Tag |
|---|---|---|---|
| SuffixDecoding hybrid | suffix first; use it if the tree score (estimated accepted tokens) > tau, else EAGLE-3; tau ~ the fallback's mean accepted tokens | Spec-Bench 2.46-2.50x / 4.55-4.68 vs EAGLE-3 2.37x / 4.65; AgenticSQL 4.07x vs EAGLE-3 1.62x. **Summarization: 2.49x / 4.55 vs EAGLE-3 alone 2.52x / 4.77 - no gain** | R |
| SAM-Decoding[E2] / [T] | automaton draft if match length > 5, else EAGLE-2 / Token Recycling | Spec-Bench 2.38 -> 2.58x (Vicuna-7B); Sum 2.33 -> 2.76x (Vicuna-7B), **1.85 -> 1.98x (Llama-3-8B)**. With Token Recycling the auxiliary drafter supplied 86 % of steps | R |
| CopySpec + draft model / EAGLE | copy if the last 3-5 tokens repeat, else draft model | MT-Redundant turn 2: +49 % over spec-decode alone; EAGLE 2.10 -> 2.41x | R |
| llama.cpp server | `--spec-type` list; "If a draft model is combined with a draftless decoding the draftless decoding has higher precedence"; `draft-mtp` and n-gram types can both be given | no numbers | R |
| LogitSpec | n-gram retrieval extended from the model's own top-k next-next guesses (closest published thing to "learned first token + n-gram continuation") | CNN/DM MAT 3.28 vs PLD 2.61 (tree) | R |

No published or implemented scheme was found that extends an MTP draft token with a suffix-match continuation in a
chain. vLLM 0.34 has no built-in combination (section 5).

Takeaway [I]: on copy-heavy output the hybrid wins big; on summarization the hybrid is at parity with the learned
drafter (SuffixDecoding) or +7 % on a modern model (SAM, Llama-3-8B). That matches our workload split: large gain on
"next" answers, little on summaries.

## 5. Q4 - what vLLM 0.34.0 supports

All from the v0.34.0 tarball (`vllm/config/speculative.py`, `vllm/v1/worker/gpu/spec_decode/`,
`docs/features/speculative_decoding/`) [S] unless tagged otherwise.

- **Methods** (`SpeculativeMethod`): `ngram`, `ngram_gpu`, `suffix`, `draft_model`, `eagle`, `eagle3`,
  `extract_hidden_states`, `dflash`, `dspark`, and the MTP family (`mtp`, `qwen3_5_mtp`, `qwen3_next_mtp`,
  `deepseek_mtp`, ... 29 names). `ngram` and `ngram_gpu` are the same GPU speculator (`NgramGPUSpeculator`).
- **One `method` field. Two methods cannot be combined by configuration.** The supported route is a custom
  speculator: "You can plug in your own speculator by registering it as a speculative method from a vLLM plugin"
  (`register_speculative_method`, PR #63205, marked experimental). A custom config can subclass a built-in one, and
  `propose(...)` returns the `[num_reqs, K]` draft tensor; it also accepts a per-call `num_speculative_tokens`.
- **N-gram**: `prompt_lookup_min` / `prompt_lookup_max` ("5 if both lookup bounds are omitted; otherwise mirrors"
  the other). Kernel picks "longest-n, rightmost-pos"; "Invalid slots fall back to the last sampled token; they are
  verified as ordinary (rejectable) drafts".
- **Suffix** (GPU, PR #60339, new in 0.34; Arctic Inference no longer needed): "Each request is matched against its
  own prompt and output using the longest matching suffix, up to `suffix_decoding_max_tree_depth` tokens" (default
  24). Finished responses go to a shared GPU corpus (`suffix_decoding_corpus_tokens`, default 1,048,576;
  `suffix_decoding_max_cached_requests: 0` or corpus 0 disables it). "The longer match wins. The draft always has
  `num_speculative_tokens` tokens; slots without a match are filled with the last sampled token." Default K = 8.
  `suffix_decoding_max_spec_factor` and `suffix_decoding_min_token_prob` are "Deprecated and has no effect", so the
  paper's adaptive speculation length (alpha · match length) is **not** implemented; there is no minimum match
  length either. Cost [R, blog]: ~240 us per step at 128K context with 32 requests; token history
  `max_num_seqs x max_model_len x 4` bytes on the GPU.
- **Dynamic length**: `num_speculative_tokens_per_batch_size` (K by concurrency; "Tested with Eagle, Eagle-3, and
  DFlash. Other SD methods may or may not work out of the box"). `enable_adaptive_verification` trims verified slots
  by estimated acceptance; docs say model-based drafters and suffix, the config docstring says "Currently only
  supported for method=\"dspark\""; needs full CUDA graphs and a backend that replays variable-length decode batches;
  the LiLiCorr page warns "do not assume it works with Mamba2 targets". Not needed while verification rows are
  nearly free.
- **MTP**: `num_speculative_tokens` 1-5 in the Qwen3.5 recipe [R]; the single MTP module is iterated for K > 1.
  `draft_lm_head_quantization: "fp8" | "nvfp4"` (PR #64368) quantizes "the drafter's copy of a target lm_head it
  shares ... The target verifies with its own head, so only the acceptance length can change"; it costs memory for
  the copy (~1.0 / 0.5 GiB for our head [I]) and is a quantized weight copy (rule-sensitive). No vocabulary
  truncation option exists for MTP (`dspark_draft_topk`, `xpress_topc` are for other drafters).
- **Hybrid models.** Nothing in the n-gram/suffix configs restricts the target architecture, and the GDN backend
  handles speculative rows for any method: `gdn_attn.py` sizes its buffers from
  `speculative_config.num_speculative_tokens` and selects the state by `num_accepted_tokens`. So `suffix`/`ngram`
  should run on Qwen3.5 [I]; upstream tests cover them only on dense models (a generic small model and Qwen3-8B), so
  this needs one run to confirm.
- **Memory per slot on a hybrid.** `MambaSpec.max_memory_usage_bytes` = page x (2 + `num_speculative_blocks` +
  checkpoint blocks) in align mode, and the block manager allocates "extra `num_speculative_blocks` blocks" per
  request. One page = the 24-layer GDN state, ~48 MiB [L]. K=2 costs +48 MiB per running sequence over today, K=4
  +144 MiB, K=8 +336 MiB.
- **Limits / caveats** quoted: "Pipeline parallelism is not composable with speculative decoding"; "vLLM does not
  currently guarantee stable token log probabilities"; outputs with and without speculation can differ through
  "Floating-Point Precision" and "Batch Size and Numerical Stability" (we have seen this: a different row count
  flips rare near-ties [L]). Suffix: "Seeded sampling isn't reproducible with suffix decoding"; "The corpus holds
  responses from all requests".
- Release-note items that touch us [R]: "Faster GDN spec-decode updates (#64829)", "Fixes: ... multi-layer MTP
  (#62111)", "DSpark/MTP memory savings of about 512 MiB per GPU (#63996)" (check whether it applies to our path).

## 6. Q5 - expected copy rate for a novel summary

- BookSum, human book-level summaries [A]: coverage 0.89, density 1.83 (average copied-fragment length under two
  words); the authors note there are no long extractive spans.
- LLM summaries of short stories ("Reading Subtext", 2024) [R]: coverage 66-74 %, density 1.08-1.33; share of
  summary n-grams found in the story: bigrams 16-23 %, trigrams 3.0-5.2 %, 4-grams 1.0-1.8 %, 5-grams 0.3-0.7 %
  (word level, stemmed).
- From those [I]: a 3-token lookup key matches in ~3-5 % of positions, and the continuation is right about a third
  of the time (4-gram rate / trigram rate). Lookup alone therefore gives ~1.02-1.10 tokens/step. Our simulation:
  **1.08** (n=3, k=16) [L]. Token-level rates are a little higher than word-level because names span several tokens.
- CNN/DM for contrast [R]: CopySpec copies up to 82 % of tokens; PLD MAT 2.1-2.6 on Vicuna, 1.8 on Llama-3.1-8B.
- No measurement of prompt-lookup acceptance on book-length narrative summarization (BookSum or similar) was found.
  The nearest data points are the vLLM blog's "RAG and summarization" (1.13-1.16x) and 24K-prompt (1.04-1.15x) rows.

Expect 3-8 % of summary steps to gain a token from a lookup with a >= 3-token key, more with shorter keys at lower
precision (precision is cheap here, slots are not).

## 7. Candidate approaches for our system

Baseline for all estimates: 63 ms step, 1.70 tokens/step, 37.1 ms/token on summaries (local). Exactness for every
candidate: preserved by greedy verification; changing the number of rows per step can flip rare BF16 near-ties, the
same effect any acceptance change already has [L].

### A. Copy-aware hybrid drafter (suffix match overrides or extends the MTP draft)

- **What.** A custom speculator that runs the MTP head as today and also finds the longest suffix match in the
  request's own prompt + output. Long match (>= ~6 tokens): the draft is the matched continuation. Otherwise the MTP
  token(s), with the remaining slots filled by the match continuation when it agrees with the MTP token.
- **Evidence.** Section 4; our simulation: 6.1 tokens/step on "next" answers with lookup vs 2.0 with MTP [L].
- **Expected gain [I].** "Next" answers: 2.0 -> at most 4 (K=3) or 5 (K=4) tokens/step, minus one or two ramp-up
  steps before a long match exists and the occasional mismatch (the k=16 simulation reached 6.1, not 17), so
  10-25 steps -> roughly 6-14. That is ~20-27 of ~590 decode steps per book (3.5-4.5 %) and a ~2x TPOT margin for
  those requests. Summaries: +0.05-0.15 tokens/step (1.70 -> 1.75-1.85, or on top of B). Blanks: nothing.
- **Cost / risk.** Medium. Plugin API exists [S]; subclass the Qwen3.5 MTP speculator, call its `propose` with
  `num_speculative_tokens=1` (or 2), reuse the suffix Triton kernels (`_suffix_local_scan_kernel`, module-level
  functions reading `req_states.all_token_ids`) and overwrite the draft tensor. Risks: K is one number for the whole
  batch, so every running sequence pays K state pages (K=4: +144 MiB each; six siblings = 0.86 GiB of the pool);
  CUDA-graph capture sizes grow with (K+1) rows; step time has only been measured flat up to 16 rows, K=4 with six
  siblings is 30. Keep the cross-request corpus off: the rule answer covers candidates from "that request's prompt
  or output" only, and a store of earlier responses is close to a response cache.
- Stock `"method": "suffix"` alone is not an option: it replaces MTP (summaries 1.7 -> ~1.1) and defaults to K=8.

### B. MTP K=2 with a vocabulary-truncated draft LM head

- **What.** For draft passes only, compute logits over a subset of LM-head rows (tokens of the running prompts plus a
  fixed frequent-token list, 16-32k of 248k rows, a BF16 row gather of the same weights). Verification keeps the
  full head. Then run two MTP passes per step.
- **Evidence.** FR-Spec [R]: LM head = 49 % of drafting time on a 128k-vocabulary model (62 % with softmax); a 32k
  subset cuts LM-head compute 75 %, +12 % over EAGLE-2 (summarization +13 %), mean accepted length 3.89 -> 3.63
  (93 %) with a corpus-frequency subset, 97.7 % at 64k. Ours: MTP pass 5-6 ms, LM head ~2.5 ms [L]; K=2 measured
  -8 % TPOT without truncation [L].
- **Expected gain [I].** Saves ~2.2 ms per MTP pass. K=1: 63 -> 61 ms (-3 %). K=2: 64 ms for 1.98-2.02 tokens ->
  31.8-32.4 ms/token, **-12 to -15 %** vs today (tokens/step +16-19 %). K=3 adds nothing more on these summaries.
  A prompt-derived subset should lose less acceptance than FR-Spec's generic list, because a miss needs an argmax
  token that is neither in the book nor frequent. Assumes the target GPU keeps the same LM-head share.
- **Cost / risk.** Low to medium. `Qwen3_5MTP.compute_logits` / `get_top_tokens` use the shared `lm_head` [S];
  swap in `F.linear(h, W_sub)` plus an index map back to token ids, with a fixed-shape buffer (32k x 4096 BF16 =
  256 MiB, or 16k = 128 MiB) refreshed when a book is admitted, so CUDA graphs stay valid. K=2 costs +48 MiB state
  per running sequence. Rule view: checkpoint's own head and weights, no quantization, outputs unchanged. Do not use
  the built-in `draft_lm_head_quantization` instead (quantized copy, +0.5-1.0 GiB).

### C. Top-k siblings / draft trees

- **What / evidence / gain.** Section 3: +6-10 % tokens/step at K=1, up to +12 % at K=2.
- **Cost / risk.** High: mask-capable attention kernel, KV compaction, per-node GDN states (48 MiB each), sampler and
  scheduler changes; nothing to reuse in vLLM 0.34. Not recommended. Only the rank histogram is worth doing.

### D. Model-free drafter instead of MTP (PLD, suffix, Token Recycling, REST, Jacobi lookahead)

- **Gain.** Negative on summaries (1.05-1.15 vs 1.70). Reject as a replacement; the copy drafter survives only
  inside A.

### E. Layer-skip self-speculation / early exit (Draft & Verify, SWIFT, LayerSkip, Kangaroo)

- **Gain.** Below MTP in a bandwidth-bound step (each draft token streams ~half the weights); two of the four need
  training. Reject.

### F. Trained multi-step heads (EAGLE-3, DFlash, DSpark)

- The only family that reaches 3+ tokens/step on summarization, but banned (additional training, separate drafter)
  and no head for this model was found. Listed for completeness.

## 8. Shortlist

Measure first (no code risk, hours): (i) per-position acceptance at K=2 and K=3 from the vLLM metric; (ii) rank of
the verified token within the MTP draft logits; (iii) offline, on the reference outputs: longest-suffix-match
simulation with keys of 1-8 tokens, reporting extra accepted tokens by match length, for summaries and "next"
answers separately. (i) confirms B's baseline, (ii) closes or reopens C, (iii) sets A's threshold and K.

1. **B - truncated draft head + MTP K=2.** Largest effect on the 90 % of decode volume that is summaries: est.
   -12 to -15 % time per summary token. Smallest change, smallest memory cost.
2. **A - copy-aware hybrid via the custom-speculator API, K=3-4.** About half the steps on "next" answers (~4 % of
   all decode steps, better worst-case TPOT ratio), a few percent on summaries. Memory for the extra state pages
   must be taken from the KV pool; decide K after measurement (iii).
3. Nothing else. C only if measurement (ii) shows rank-2 + rank-3 acceptance >= 0.2.

**Plain statement.** Without B, nothing in this survey is likely to beat 1.7 tokens/step by more than ~10 % on
summaries: the model-free drafters add about +3-9 % there and trees about +6-10 % at a cost that does not justify
it. With B the estimate is ~2.0 tokens/step at nearly unchanged step cost (+16-19 %), and A + B together about
2.05-2.15 on summaries [I]. Decode being ~30 % of wall time locally, the end-to-end effect is ~4-5 % under overload,
somewhat more on the target GPU where decode is a larger share. All of B's estimate rests on two numbers that have
not been measured directly: the position-2 acceptance (0.45, back-computed from TPOT) and the acceptance kept by a
truncated draft vocabulary.

## Sources

- vLLM v0.34.0 source and docs (tag tarball): `vllm/config/speculative.py`, `vllm/v1/worker/gpu/spec_decode/{suffix,ngram,mtp,target_dependent_ar}/`, `vllm/v1/attention/backends/gdn_attn.py`, `vllm/v1/kv_cache_interface.py`, `docs/features/speculative_decoding/*.md`; release notes https://github.com/vllm-project/vllm/releases/tag/v0.34.0
- vLLM blog, GPU suffix decoding (2026-11-30): https://vllm.ai/blog/2026-11-30-suffix-decoding-mrv2
- vLLM Qwen3.5 recipe: https://docs.vllm.ai/projects/recipes/en/latest/Qwen/Qwen3.5.html
- SuffixDecoding: https://arxiv.org/abs/2411.04975
- SAM-Decoding: https://arxiv.org/abs/2411.10666
- Prompt lookup decoding: https://github.com/apoorvumang/prompt-lookup-decoding
- PLD+: https://arxiv.org/abs/2412.01447
- REST: https://arxiv.org/abs/2311.08252
- Token Recycling: https://arxiv.org/abs/2408.08696
- ANPD: https://arxiv.org/abs/2404.08698
- CopySpec: https://arxiv.org/abs/2502.08923
- LogitSpec: https://arxiv.org/abs/2507.01449
- FR-Spec: https://arxiv.org/abs/2502.14856
- Lookahead decoding: https://arxiv.org/abs/2402.02057
- Lookahead (Ant Group): https://arxiv.org/abs/2312.12728
- Draft & Verify: https://arxiv.org/abs/2309.08168
- SWIFT: https://arxiv.org/abs/2410.06916
- LayerSkip: https://arxiv.org/abs/2404.16710
- Kangaroo: https://arxiv.org/abs/2404.18911
- NgramRL: https://arxiv.org/abs/2610.32881
- SpecInfer: https://arxiv.org/abs/2305.09781
- Sequoia: https://arxiv.org/abs/2402.12374
- Medusa: https://arxiv.org/abs/2401.10774
- EAGLE: https://arxiv.org/abs/2401.15077 ; EAGLE-3: https://arxiv.org/abs/2503.01840
- STree: https://arxiv.org/abs/2505.14969
- llama.cpp speculative decoding docs: https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md
- BookSum: https://arxiv.org/abs/2105.08209
- Reading Subtext (LLM story summaries): https://arxiv.org/abs/2403.01061
