# How Jiafei's papers are actually written (from reading Force2Act in full and LIT's intro, figures and tables, 23 Nov 2026)

Sources:
- Force2Act PDF: /tmp/duan_read/f2a/f2a.pdf, text in f2a_plain.txt; MAGIC Lab, Jiafei sole senior author.
- LIT: /mnt/nas/ishneet/recipe/pdfs/2609.12641.pdf, IEEE format like RSS; Jiafei sole senior author.
- Rendered pages: /tmp/duan_read/f2a/hi-*.png and /tmp/duan_read/lit/p-*.png. LOOK at them.

## Why our draft does not read like him
Our draft reads like a lab notebook. It has locks, hashes, UTC times, "pre-declared", "point estimate, not lower bound", bootstrap intervals in the text, rescued/spoiled counts, "we do not claim", and parenthetical caveats in most sentences. Six numbers sit in one sentence. His papers have none of this. They are confident and explanatory, and each paragraph makes one point. The numbers live in tables, and the text walks through those tables. Caveats appear once, in two sentences of limitations at the end.

## Abstract (Force2Act; LIT has the same shape)
1. The need, in one sentence: "Contact-rich manipulation requires a robot to regulate the force it applies, not only where it moves."
2. What existing methods do and why it fails, in one sentence.
3. "We present X, a ... built on two complementary mechanisms." Then one sentence per mechanism, each with a "so that ..." clause.
4. The benchmark or evaluation, in one sentence.
5. Two or three headline numbers: "X achieves 93.8%, compared with 77.0% for the strongest baseline ... On a real robot ...".
6. No caveats, no intervals, no hedging.

## Introduction
- **Opening:** a human or everyday analogy ("Humans manipulate the physical world through ...").
- **Progress, then gap:** "Visuomotor policies and VLAs have greatly advanced ... However, ...".
- **Taxonomy of existing approaches**, each with its "but": "Approaches that ... provide ... without ...".
- **The central challenge:** "The central challenge is therefore to ...". LIT words it as "These limitations motivate a central question: *How can ...?*"
- **NAMED CAPABILITY in italics:** "We refer to this capability as *interaction generalization*."
- **A concrete running example:** "Consider a robot pressing on a box ... (Figure 2)".
- **"To address this, we propose X (Figure 1)"**, with component names in bold. Then the benchmark, then the same two numbers again.
- **Contributions:** LIT writes them in prose ("Our contributions are threefold. First, ... Second, ... Third, ..."). Force2Act has no contribution list.

## Related work
- Bold paragraph heads; LIT uses A/B/C subsections.
- Prior work is grouped: "A first group uses ... A second group addresses ... A third group regulates ...".
- Each group ends with one sentence on what it cannot do: "These methods ... but ..., so it does not ...".
- A final sentence says how X combines or differs.

## Method
- One overview sentence, then subsections per component, each tied to Figure 2.
- Every design choice is justified in plain causal language ("Since ..., ... therefore ...").
- Notation is light and defined inline. Design choices are explained, never defended.

## Experiments
- **Research questions as bullets:** "We evaluate X ... to answer four questions: • Q1: How does X perform against ... • Q2: Does X generalize ... • Q3: How do the individual components ... • Q4: Does X transfer to a real robot?"
- **Setting:** tasks, metric ("success rate over 305 trials with fixed seeds, identical for all policies"), baselines grouped by family. It states why some baselines are excluded ("whose code is not publicly available").
- **Results:** paragraphs with bold heads "Overall performance (Q1).", "Interaction generalization (Q2)." The text walks through the table: "X improves the overall success rate of MolmoAct2 from 63.62% to 71.92%, with substantial gains under Sensor Noise (+21.74 points)". Then one interpretive sentence: "These results demonstrate that ...". It closes with a count: "Overall, LIT improves 26 of the 28 comparisons, with no decrease exceeding 2.11".
- **Ablations:** "Table 5 starts from ... and then removes one component at a time." Each removed component is explained by the task it breaks.
- **Failure-mode table:** counts per failure type.
- **Loss case:** stated plainly and explained, e.g. "USB insertion, governed by lateral alignment rather than normal force, is the only task on which ...".

## Tables (the main results vehicle)
- LIT Table II: rows are the perturbation axes plus Overall. Each architecture has Base / Ours / Δ columns. Δ is printed in **blue** when positive and red when negative, and the better result is bold.
- Force2Act Table 2: methods grouped "Without force" / "With force", trial counts under the headers, best result bold and second best underlined.
- No confidence intervals and no seeds in any table.

## Figures
- **Fig. 1, Force2Act:**
  - Two panels with bold subtitles in which keywords are coloured: "(a) Dual Policy: ① Plan + ② Stabilize Contact", "(b) Interaction Generalization".
  - (a) is a big real photo with the rollout path drawn over it as a thick, white-outlined blue curve. A circle zooms in on the key contact. Dark semi-transparent chips sit on the photo ("demo mass: 0.116 kg"). Numbered step boxes ① ② have a navy header bar and a light-blue fill.
  - (b) is a pair of photos for the test condition plus a strip of benchmark thumbnails with labels.
  - **No bar charts. Almost no numbers.**
- **Fig. 1, LIT:** left, the standard pipeline in a dashed rounded box; right, the proposed pipeline (🔥 trainable / ❄ frozen); centre, one scatter with an ARROW per model from Original (grey) to LIT (orange), with small "ΔID +4.0 / ΔOOD +10.7" boxes.
- **Method figure, Force2Act Fig. 2:**
  - Light grey-blue rounded section panels with bold titles, white rounded module boxes and small coloured token stacks.
  - Inline mini-plots (trajectories) inside a dashed box, with the selected module highlighted in orange.
  - Real photos at the input and at execution; dashed feedback arrows; ⊕.
- **Qualitative figure, Force2Act Fig. 5 (his signature):**
  - A grid: rows are tasks, with the task name vertical on the left.
  - The first three columns are frames of OUR rollout over time ("Approach / Press / Push"). Further columns show the OUTCOME of each policy, headed by the method name and a ✓ green / ✗ red icon, separated by dashed vertical lines.
  - A circle zooms in on the contact, and the time ("52.9 s") is printed under each frame.
  - Under each of our rollouts is a thin TIMELINE STRIP coloured by the active state, with a tick at each frame's time and a colour legend at the bottom.
- **Environment figure (LIT Fig. 3):** real photos of the task setups, with a row of condition thumbnails.

## Mapping to our paper (the plan)
- **Named capability:** *knowing when a task is done* (or *flag-free completion*). Central question: *How can a robot decide, without the simulator's success flag, when to stop and whether an attempt succeeded?*
- **Metric = the thesis:** we define success as the task still being satisfied after the robot stops and holds for 100 steps. All numbers use this ("success that persists"), so there is no stop-check vs hold talk in the main text.
- **Q1:** do shipped policies undo success (reaching ≠ staying)?
- **Q2:** does StayDone beat the flag-free baselines (fixed cap, per-task clock, reward-model judges)?
- **Q3:** what matters (training labels, encoder, vision vs proprio, stop vs accept)?
- **Q4 (Stage 2 sentence):** real robot.
- **Tables:**
  - main table LIT-style: rows are the 7 LIBERO-Plus perturbation axes plus Overall; per policy, Base (one attempt, no flag) / Clock+Robometer / StayDone / Δ in blue;
  - a baselines table Force2Act-style, grouped by family (fixed horizons / heuristics / zero-shot reward judges / StayDone);
  - an ablation table ("removes one component at a time");
  - a failure-mode table (false stop / missed undo / wrong accept).
- **Figures:**
  - **Fig. 1:** Force2Act-style photo teaser. (a) "① Reach ✓ → ② keeps acting ✗": the hero render with the gripper trail coloured blue while success holds and vermilion after the undo, a zoom circle on the pot, chips "flag fires: success" / "pot knocked off". (b) "StayDone: judge the current frame": stop / accept-or-reset, plus a thumbnail strip of the 10 tasks and 2 policies. No numbers.
  - **Fig. 2:** method overview in Force2Act Fig. 2 style.
  - **Fig. 3:** LIT-style arrow scatter: one attempt (grey) → StayDone (blue) per policy, with Δ boxes.
  - **Fig. 4:** a Force2Act Fig. 5-style qualitative grid over 3–4 tasks. StayDone rollout frames plus outcome columns for fixed cap ✗, clock + Robometer ✗ and StayDone ✓, with zoom circles and a timeline strip coloured by success / undone with the StayDone stop tick.
- **Honesty is kept but placed where he places it:**
  - the "no flag" metric and the protocol go in the setup;
  - one loss case goes in the results ("a per-task clock is as good at stopping on π0.5 ...");
  - two sentences of limitations;
  - intervals, locks, pre-declarations and every caveat-level control go in the supplement.
