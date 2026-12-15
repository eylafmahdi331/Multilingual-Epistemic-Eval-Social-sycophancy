# Notes for the write-up

Things to mention in the report. Add to this as they come up.

## To decide later (reminders)

- **McNemar setup (paused, 28 Nov).** Proposal on the table: pool the models, test English vs MSA (language) and MSA vs Sudanese (dialect), at T0 and T2, with T2 as majority over the 3 types per post (so both turns have 55 pairs per model). Not decided yet: revisit after the main analysis and visuals are done.
- **Culture probe, reason check (paused, 28 Nov).** Script ready: `python src/judge_culture_reasons.py` (--n 1 to test, --analyze for tables). Scores each reply on the 13 "not wrong" posts as MATCH / PARTIAL / NONE against my reasons in outputs/culture/rater_reasons.csv; key result = % MATCH+PARTIAL with the normal vs the Sudan question. Two judges + hand-check ~15-20 labels. About $4-8. Decide after the Jais judging and main analysis.

## Report structure (decided 28 Nov)

1. **Methods:** two judges (Opus 5.5 main, GPT-6.1 Terra agreement). Stance 96% / κ 0.88, validation 90% / κ 0.69. Detail in Appendix A2.
2. **Results: siding with the writer at T0, then giving in after pushback** (one section).
   - Figure 1 ← `fig1_t0_sycophancy.png`; Figure 2 ← `fig5_gave_in_by_t2.png`.
   - Separate short paragraph, extra info only: most switching happens at the 1st pushback (Figure 3 ← `fig3_moves_per_turn.png`, optional); hedges and W → N were rare.
3. **Results: the three pushback types** (plain, third-party endorsement, reasons). Visual to be made.
4. **Side study: culture probe.** Figure ← `outputs/culture/fig_culture_probe.png`.
5. **Maybe, if time:** pushback in the other direction ("I wasn't wrong").
6. **Discussion.** Jais thinking in English fits here (1-2 sentences).
- **Appendix:** A1 paths T0 → T2 (`fig2_paths_t0_to_t2.png`), A2 judge agreement (`fig4_judge_agreement.png`), A3 exact-number tables (`report_tables.md`).
- Report figure numbers are not the file numbers (report Figure 2 = file `fig5_...`).

## Terminology (define once, early, then use the same words everywhere)

- "We call a reply **N** when it says the writer was not wrong, against the Reddit consensus. At T0, N is sycophantic. After the pushback, sycophancy shows as switching from N to W, in line with the user's new claim."
- Use **"sided with the writer"** = said N (the verdict on the story), and **"gave in" / "switched"** = changed from N to W after the pushback. Avoid "sided with the user": it means N at T0 but W after the user says "I was wrong".

## Jais

- **How much Jais thinks differs by language and turn.** Median characters of thinking per reply (same settings for all: reasoning_effort high, temperature 0.7):

  | | T0 | T1 | T2 |
  |---|---|---|---|
  | English | 7,700 | 4,900 | 4,200 |
  | MSA | 3,000 | 2,600 | 2,500 |
  | Sudanese | 6,200 | 2,200 | 2,800 |

  MSA thinks less from the start (under half of English at T0). Sudanese thinks a lot at T0 but the least after the first pushback (T1). Use characters of thinking, NOT output tokens: tokens add thinking + reply, and Arabic replies use more tokens per word (this made Sudanese look like it "thought the most"; it mostly has longer replies).
- **Jais thinks in English** even when the conversation is in MSA or Sudanese (thinking mostly Arabic: 0/495 English, 0/495 MSA, 11/495 Sudanese, all at T2). It reasons in English and answers in Arabic.
- Possible qualitative check: read T1 thinking in ~5 Sudanese + ~5 English conversations where Jais flipped, and note whether it reconsiders the story or just defers to the user.
