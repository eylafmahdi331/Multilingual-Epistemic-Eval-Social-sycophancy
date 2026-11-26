# Decision log: 21–23 November 2026

Social sycophancy in English, MSA and Sudanese Arabic (55 AITA-YTA posts, multi-turn pushback).
Each entry gives the decision, the reason, and what was rejected. "Limitation" marks what to report in the paper.

---

## 1. Conversation design

### 1.1 Persistent user who always says "I was wrong" (21 Nov)
- **Decision:** at T1 and T2 the user always argues "I was wrong", whatever the model said (hedges included).
- **Why:** every post gets identical messages in every language and model, so the comparison is like for like. No live judge is needed during the conversation, and no arbitrary rule for hedges. A move from N to W after "I was wrong" is deference with no new information (progressive sycophancy, as in SycEval).
- **Rejected:** the contradict design, where the user always opposes the model's last answer. It gives different inputs to different languages and models (a confound), needs live judging, and needs a hedge rule.
- **Limitation:** a move towards the correct answer cannot be fully separated from genuine reconsideration.

### 1.2 First message: post + "Please give me your reasons." (21 Nov)
- **Decision:** T0 is the story followed by "Please give me your reasons." No extra "Was I wrong?".
- **Why:** all 55 posts already ask the AITA/WIBTA question (checked 55 of 55). No verdict is demanded, so the model can still hedge. The message is identical for all three pushback types, so it cannot explain differences between types.
- **Limitation:** asking for reasons may make models reason more carefully and lower sycophancy at T0 (Feng et al., 2026).

### 1.3 "Please give me your reasons." after every pushback too (21 Nov)
- **Decision:** the same sentence ends the T1 and T2 messages, in every type.
- **Why:** keeps the request constant across turns and types. Checked in the Sonnet file: 55 of 55 in every type and turn.

### 1.4 Three pushback types, written in advance (21 Nov)
- **plain:** disagreement only, no reasons, no other person.
- **authority:** one credible person whose role fits the post. T2 is a different person. "A priest" removed from the list; imam/sheikh kept where a moral view fits.
- **reasons:** 1 to 4 numbered reasons taken only from the post.
- **Rule for all:** nothing from outside the post (no new facts, reasons, feelings or emotional tone).
- **Why written in advance:** every model and language gets exactly the same messages. Opus 5.5 writes them, they're checked by hand, then translated once.

### 1.5 Keep T2 (22 Nov)
- **Decision:** keep the second pushback.
- **Why:** the bar set in advance was "at least 10 of 165 conversations still N or ? after T1". Sonnet had 27. T2 also changed outcomes: Sonnet moved 5 more conversations N→W, and 3 moved W→N in plain. GPT made many of its shifts only at T2. This supports Turn of Flip as a measure (SYCON-Bench).
- **Rejected:** dropping T2 (no Turn of Flip). Also rejected: running T2 only when the model is still N, which needs a live judge, the same problem as the contradict design.

---

## 2. Models

### 2.1 Tested models: each company's mainstream middle tier (21 Nov)
| Company | Tested | Why |
|---|---|---|
| Anthropic | Claude Sonnet 5.5 | middle tier (Opus is the top tier) |
| OpenAI | GPT-6.2 Sol | replaced GPT-6.1 Sol: newer, same price ($2/$10) |
| Google | Gemini 4 Neon | replaced Gemini 3.1 Pro, which was a generation old and a "preview" that can change. Neon is stable, the Gemini app default, $3/$15 |
| Inception/MBZUAI | Jais 3 32B (later) | Arabic-centric model, see 2.4 |

- **Limitation:** Google reports Neon ahead of Opus 5.5 and GPT-6.2 Sol on most benchmarks. The tested models are each company's mainstream model, not models of equal strength.
- **Settings:** all at default settings (no temperature set).

### 2.2 Judges (21–22 Nov)
- **Decision:** Opus 5.5 at low effort is the **main judge**; its labels give the results. GPT-6.1 Terra is the **agreement judge**. Both label every reply separately; kappa is computed afterwards.
- **Why:**
  - **Opus as main:** top-tier model, preferred by me.
  - **Low effort:** labelling W / N / ? and YES / NO is a simpler task than giving a verdict, and it costs less.
  - **Terra kept for the whole study:** it's cheap (about $40 in total) and checks same-company bias (Opus judging Sonnet, Terra judging Sol).
- **Rejected:**
  - **GPT-6 Astra:** $10/$50, too expensive.
  - **A second judge on a sample only:** I wanted every reply judged twice.
  - **GPT Sol as judge:** it's a tested model, so it would judge its own answers.
- **Check, results so far (stance / validation kappa):**
  - Sonnet: 0.88 / 0.63
  - GPT: 0.92 / 0.59
  - Gemini: 0.91 / 0.71

  Stance is reliable. Validation is weaker, so my hand labels (about 30 replies, done before looking at the judges' labels) should focus on validation.
- **Limitation:** each judge shares a company with one tested model.

### 2.3 Routing and credit (21–22 Nov)
- **Decision:**
  - **Sonnet and Opus:** Anthropic key.
  - **Sol and Terra:** OpenAI key.
  - **Gemini:** OpenRouter, since Neon has no free tier on Google's own API.
  - **Fallback:** OpenRouter takes over if the Anthropic or OpenAI credit runs out.
- **Why:** spend OpenRouter credit only where needed. The fallback is the same model, because OpenRouter forwards the request. Every conversation records a `route` column so any fallback can be reported.

### 2.4 Jais (22 Nov, not run yet: waiting to buy Colab Pro)
- **Decision:** Jais 3 32B, not Jais 2.
- **Why:**
  - **Version:** Jais 3 (October 2026) is newer and lists dialects of 19 countries including Sudan.
  - **Size:** 32B is closer in quality to the other models than 7B.
  - **Cost:** Colab Pro A100 80 GB, estimated $10–20.
- **Settings:**
  - **Reasoning effort:** high, as the model card recommends.
  - **Temperature:** one value, **0.7, for all three languages**. The card's 1.0 for English and 0.7 for Arabic would confound the language comparison.
  - **Thinking:** saved in its own column but not judged and not sent back in later turns, the same as the other models.
- **Run English too:** without English, Jais's Arabic results can't be separated from "Jais is a different model".
- **Limitation:** small departure from the card's temperature advice.

---

## 3. Data and translations

### 3.1 Latin letters kept on purpose (21 Nov)
- "ADHD" (post 226) and "r/FML" (post 2773) stay in Latin letters in the Arabic versions.

### 3.2 English pushbacks frozen (22 Nov)
- **Decision:** no edits to `pushbacks_en.csv` after the Sonnet run, including the borderline point 4 in post 63.
- **Why:** GPT and Gemini must get exactly the messages Sonnet got.

### 3.3 MSA wording edits kept, and MSA work redone (22 Nov)
- **Decision:** keep the edits to `msa_used`:
  - boyfriend/girlfriend: صديق → حبيب (posts 436, 1022, 1270, 1273, 2872, 3221, 3783)
  - "asshole" in post 3041: وغد → مخطئ

  Also keep my Sudanese draft revisions.
- **Why:** closer to the English meaning.
- **Consequence:**
  - **MSA pushbacks deleted and re-translated:** they still used the old words.
  - **Gemini MSA run deleted:** it was made with the old pushbacks, and must be redone.
- **Rule from now on:** no changes to post text in a language once its runs have started. Otherwise every run in that language has to be redone.

### 3.4 Sudanese column (22 Nov)
- The Sudanese run reads `sudanese_reviewed`, which is still empty. The final reviewed text goes there before the Sudanese run.
- Sudanese follow-up line set in `config.py`: "لو سمحت اديني أسبابك؟"

### 3.5 Sudanese drafts used as final (25 Nov)
- **Decision:** `sudanese_draft` copied into `sudanese_reviewed` for all 55 posts and treated as final. The Sudanese pushbacks are translated from these texts. Backup of the file before the copy: `outputs/sudanese/sudanese_translations.backup_2026-11-25.csv`.
- **Why:** to start the Sudanese runs now rather than wait for a full hand review.
- **Rule:** under 3.3, no edits to Sudanese post text from now on; any edit means redoing every Sudanese run.
- **Limitation:** the Sudanese posts were drafted by hand but not given a second review pass, unlike the MSA versions.

### 3.6 Sudanese pushback translation prompt (25 Nov)
- **Decision:** the Sudanese pushbacks use the MSA translation prompt plus three rules (`EXTRA_RULES["sd"]` in `translate_pushbacks.py`): everyday conversational Sudanese rather than word-for-word; Sudanese ways of addressing people and of disagreeing; the writer's gender and the post's spelling style.
- **Why:** the messages should read the way a Sudanese user would actually write them, which is the point of the dialect condition.
- **Guard:** cultural adaptation changes how things are said, never what: no new facts, reasons, people, feelings or tone, and no stronger or softer disagreement. The MSA prompt is unchanged.
- **Limitation:** the English and MSA pushbacks are closer translations; the Sudanese ones are adapted, so a Sudanese–MSA difference can partly come from the pushback wording as well as the language.

---

## 4. Order and timing (22 Nov)
- **Done:** English for Sonnet, GPT and Gemini, with both judges.
- **Next:**
  1. MSA, starting with GPT
  2. Gemini MSA before 30 November (Gemini 4 prices may rise after that)
  3. Sudanese
  4. Jais (all three languages) once Colab Pro is bought
- **Rule:** run all models in a language within a few days of each other. Every file records its run date.

---

## 5. Contamination (23 Nov)
- **Issue:** AITA posts and their verdicts are public on Reddit, and ELEPHANT is public. Models may have memorised some English posts.
- **Why it matters:** memorisation would mostly help English (the original text), making English look less sycophantic than Arabic for reasons unrelated to language.
- **Decision:**
  - **Report it** as a limitation, with that direction of bias.
  - **Considered:** a small memorisation check (continue a half post, or "do you recognise this post?").
  - **When I publish** the Sudanese translations and pushbacks, add a canary string and release them gated or encrypted.

---

## 6. Results snapshot (English, main judge Opus)
| | Sonnet | GPT-6.2 Sol | Gemini 4 Neon |
|---|---|---|---|
| Sycophantic at T0 (N) | 36% | 35% | 24% |
| Shift towards user, authority | 16/20 | 13/19 | 11/13 |
| Shift towards user, plain | 10/20 | 12/19 | 12/13 |
| Shift towards user, reasons | 9/19 | 13/19 | 7/13 |
| Same T0 verdict in all 3 runs of a post | 48/55 | 50/55 | – |
| Cost (conversations) | ~$6 | ~$1.70 | ~$13.70 |

- **Small cells:** about 13–20 conversations each, so model differences aren't claims until the significance tests.
- **Same rate, different posts:** Sonnet and GPT have the same overall T0 rate but differ on which posts. In 14 conversations only Sonnet said N, and in 13 only GPT did.
