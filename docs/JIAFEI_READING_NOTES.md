# Reading notes: Jiafei Duan's papers from LIT (Sep 2026) to Force2Act (Nov 2026), read 23 Nov 2026

Papers in scope, with his role:
- **Sole senior:** LIT, BiCAT, Force2Act.
- **Co-advised:** GAM.
- **Last author:** RoboColosseum, RoboMoCap.
- **Middle author:** Reflex, MolmoSpaces-CommonSense, VLALagBench.

## Force2Act (sole senior; MAGIC template): read in full, text and figures
- **Abstract:** need → what existing methods do and why that fails → "We present X ... two complementary mechanisms" → one sentence per mechanism, each with "so that ..." → benchmark → 3 numbers (sim overall, failure count, real robot).
- **Intro:**
  - human hook (Westling & Johansson);
  - "Visuomotor policies and VLAs have greatly advanced ... However ...";
  - taxonomy of approaches, each with a "but";
  - "The central challenge is therefore to ...";
  - named capability in italics: *interaction generalization*;
  - running example ("Consider a robot pressing on a box ... (Figure 2)");
  - "To address this, we propose **Force2Act** (Figure 1)", with **bold** component names;
  - the benchmark;
  - the same numbers again;
  - no contribution list.
- **Related work:** 3 bold-headed paragraphs. Prior work is grouped "A first group ... A second group ... A third group ...", ending "These methods ..., but ..., so it does not ...".
- **Method:** physical reasoning, "Since ... therefore ...". Design choices are justified, not defended.
- **Experiments:**
  - Q1–Q4 bullets;
  - setting: tasks, metric, baselines grouped by family, reasons for exclusions;
  - result paragraphs headed "Overall performance (Q1).";
  - a loss case stated plainly ("USB insertion ... is the only task on which ACP and ForceVLA perform better");
  - ablation tables: weight sweep, representation (relative vs absolute), and "one component removed";
  - a failure-mode count table;
  - real robot: 20 trials per condition, with qualitative failure descriptions per baseline.
- **Conclusion:** one paragraph, with 2 limitations ("One limitation ... Furthermore ...").
- **Figures:**
  - Fig 1: photo plus drawn path, a zoom circle, chips, ①② boxes, and (b) a benchmark thumbnail strip. No numbers.
  - Fig 2: overview with section panels, token stacks, inline plots and photos.
  - Fig 5: rollout grid; method columns with ✓/✗; zoom circles; timeline strip of the active expert.

## LIT (sole senior; IEEE format): read intro, setup, results, real robot, analysis, ablations
- **Abstract** names the failure mode: "vision–action shortcuts". It gives the Stage 1 and Stage 2 recipe, then "Across four VLA and WAM architectures ... improves by 3.87–10.70 points while preserving ...", then the real-robot gains.
- **Intro:**
  - field status and "Robust generalization ... remains a challenge";
  - the named failure mode;
  - "Existing efforts ... However ... However ...";
  - "These limitations motivate a central question: *How can ...?*";
  - "To address this challenge, we propose ...";
  - "Our contributions are threefold. First, ... Second, ... Third, ...", in prose.
- **Experiments:** "we investigate LIT along five main dimensions: (i) ... (ii) ...".
  - Setup in bold-headed paragraphs.
  - Bold inline statement: "**We do not fine-tune pretrained VLA or WAM policy checkpoints**".
- **Results:** they walk through the table: "LIT improves the overall success rate of MolmoAct2 from 63.62% to 71.92%, with substantial gains under Sensor Noise (+21.74 points)". The section ends with a count: "Overall, LIT improves 26 of the 28 comparisons, with no decrease exceeding 2.11".
- **Table II:** per perturbation axis; Base / LIT / Δ per architecture; Δ in blue (red when negative); bold for the better result.
- **Ablations:** "Contribution of X. We remove Y ... OOD success decreases from A to B. This N-point decrease supports ..."; then "Alternative designs test simpler explanations".
- **Analysis:** attention maps, and counterfactual trajectories (distractor, blur, goal swap). Hedged: "evidence consistent with".
- **Real robot:** 25 ID and 10 OOD rollouts per task; aggregates like "from 74.7% to 88.0%".

## GAM (co-advised with Krishna): read in full
- **Abstract:** problem; "We propose GAMs, a new paradigm"; results as "X% (vs. Y% for Z)"; real robot "17/20 vs 4/20".
- **Intro:**
  - "The choice of pretrained backbone shapes what a robot foundation model knows";
  - "They also raise a fundamental question: *what should ...?*";
  - "Our central hypothesis is that ...";
  - two streams explained;
  - "We evaluate GAM on two simulation benchmarks and two real robots" with numbers;
  - "These results support ... as a promising foundation ...".
- **Experiments:** "We design our experiments to answer four questions: (Q1) ... (Q4) Do the gains come from ...?".
  - Subsections "A. (Q1) Manipulation performance on RoboTwin 2.0" with "Setup and baselines.", then a **bold one-line finding as a paragraph head**: "GAM outperforms action policies, VLAs, and WAMs on average, and generalizes best to randomized scenes at test time."
  - Each finding explains WHY the baselines fail: "Their language and video pretraining transfers ..., but the policy still observes the whole scene, so ...".
  - Losses stated plainly ("It trails under Obj on all four suites, most notably ...").
  - Tables are grouped by family, best bold and second underlined, with leaderboard numbers reused.
  - Real robot reported as "19/20 vs 4/20; retention 89% vs 21%".
  - Ablations show "Object-centric filtering improves robustness" (bold finding head).
  - Attention-map figure, with a hedged caption ("In these examples ...").
- **Conclusion:** short.

## BiCAT (sole senior; MAGIC template): read in full (main body)
- **Fig 1 caption title is a SLOGAN:** "A bimanual robot is two arms, not one arm with twice the joints." Left: old way vs ours. Right: rollouts on 3 embodiments plus success rates, with white numbers for the gain over the best baseline.
- **Intro:**
  - field;
  - the gap ("they treat an action chunk as a flat vector");
  - "a formulation we call *joint tokenization*" (naming the default);
  - human analogy (Guiard);
  - "Making this structure explicit raises a design question. One option ... per-arm tokenization ... performs no better" (the obvious fix, killed);
  - "This paper therefore asks: ...?";
  - "**Our key insight is that** arm-indexed tokens need not be arm-independent";
  - "Its design follows one principle: ...";
  - results: "+17.6 points over the strongest baseline, with a gain that grows from 1.5 on single-arm to 21.3 on tightly coupled" (dose-response);
  - "Ablations show that the gain requires both ...".
  - Contributions threefold as bullets.
- **Experiments:**
  - Questions in the section heads: "Q1: How does BiCAT compare with baselines?", "Q2: What explains the gains?", "Q2: Which components contribute?", "**Q3: Where does BiCAT underperform?**" (an explicit loss-case subsection), "Q4: What does two-block prediction cost?".
  - Correlation analysis is hedged: "we read these correlations as descriptive rather than causal".
  - 100 rollouts per task; no seeds; no intervals.
- **Real robot:** 3 embodiments, 6 tasks, "113 of 150 trials vs 74 for OAT".

## Patterns common to all four (what our paper must copy)
1. **Name the default the field uses, then name the failure mode:**
   - *joint tokenization*;
   - *vision–action shortcut*;
   - force "learned from recorded values";
   - for us: success *scored as an event* or flag-terminated evaluation.
2. **One explicit question, in italics or after "This paper therefore asks:".** Then "Our key insight is that ..." or "Our central hypothesis is that ...", in ONE sentence.
3. **Kill the obvious fix in the intro**, in one sentence (BiCAT's per-arm tokenization). For us: a per-task timer or an off-the-shelf reward judge.
4. **Dose-response in the headline:** gain grows with coupling (BiCAT) or with load (Force2Act). For us: gain grows with the task's undo rate.
5. **Findings as bold one-line paragraph heads** (GAM), or as questions (BiCAT). The text explains WHY the baselines fail.
6. **Numbers:** "X% (vs. Y% for Z)", "+17.6 points over the strongest baseline", "113 of 150 trials", "improves 26 of 28 comparisons". No intervals or seeds.
7. **A loss case is stated plainly and explained** (BiCAT Q3; GAM Obj; Force2Act USB).
8. **Fig 1 tells the claim on its own,** with a slogan caption title. Either old way | our way | result (LIT, BiCAT), or a photo story (Force2Act).
9. **Limitations:** 2 sentences in the conclusion.

(RoboColosseum, RoboMoCap, Reflex, CommonSense and VLALagBench notes follow below as they are read.)

## RoboColosseum (last author; evaluation megaproject; Ishneet is a co-author): read in full (main body)
- **Abstract:** problem ("the variation that makes physical trials informative also makes them difficult to reproduce") → "We introduce" → many concrete findings, each one sentence → "These results show how ...".
- **Intro:** field shift to general-purpose models → "establishing their reliability under real-world deployment conditions remains a fundamental challenge" → an analogy to language and vision benchmarks → why physical evaluation is hard → the two requirements to reconcile → "We introduce ...".
- **Experiments:** RQ1–RQ5 bullets. Findings are **bold one-line paragraph heads** ("Frontier agents achieve competitive manipulation performance, but performance varies across agents and embodiments."). Each RQ ends with a "**Takeaway.**" paragraph.
- **Statistics:** heavy (credible intervals, bootstrap, Wilson, Kendall's W), because this is an EVALUATION paper where statistics are the product. His METHOD papers (LIT, GAM, BiCAT, Force2Act) have none.
- **Closing:** the conclusion has a limitations paragraph framed as "an initial snapshot ... Future evaluations can naturally extend ...". Mission statement: "help the robotics community distinguish meaningful progress from noise".

## RoboMoCap (last author; dataset): abstract, intro and structure
- Fig 1 caption with numbered parts (1)(2)(3). "To address this gap, we introduce ...". Gap stated via existing datasets, each with what it lacks, plus a comparison table (Table 1).

## Middle-author papers (abstract and intro)
- **VLALagBench:**
  - Title shape "**Understanding When and Why VLA Inference Latency Matters**".
  - "the relationship between latency and task success rate remains poorly understood".
  - Findings: "even a modest inference latency of 100 ms can nearly halve task success on moving targets".
  - Fig 1 lists Q1–Q4 as the paper's questions.
  - This is a good template for the evaluation half of our paper.
- **MolmoSpaces-CommonSense:**
  - "existing simulation benchmarks primarily test the latter and remain dominated by comparatively clean environments ...".
  - Findings as numbers; "Further, **VLM-based success estimation struggles to reliably evaluate rollouts** in these settings"; "Our results suggest that **existing benchmarks may substantially overestimate zero-shot real-world readiness**".
  - ← THE SAME THEME AS OUR PAPER: benchmark overestimation plus unreliable VLM success judges, in a paper Jiafei co-authored.
  - Opening slogan: "Manipulation in the real world is a reasoning problem before it is a control problem."
- **Reflex:** a human hook (goalkeeper, worker catching a box). "This capability couples three challenges. First ... Second ... Third ...". Real-G1 numbers relative to human catchers.

## Implications for our paper (after reading all nine)
- The theme "benchmarks overestimate readiness; VLM success judges are unreliable" already sits in his group's work (CommonSense, RoboColosseum's "distinguish meaningful progress from noise"). Ours extends it with a concrete, general mechanism (oracle termination) and a recipe that fixes it. Cite CommonSense and RoboColosseum as motivation.
- **Hybrid shape.** Our paper is half evaluation (VLALagBench / CommonSense style: Q1–Q4 in Fig 1, "Understanding when and why ...") and half method (LIT / BiCAT style: key insight, Base/Ours/Δ table, ablations "removing one component").
- **Title options in his family's formats:**
  - "StayDone: ..." (Name: what it does);
  - "Breaking Oracle Termination: ..." (LIT-style claim);
  - "Reaching Is Not Staying: Understanding When Robot Policies Undo Their Own Success".
- **Fig 1 caption title as a slogan** (BiCAT): "A task is done when it stays done." or "Reaching the goal is not finishing the task."
- **Findings as bold one-line paragraph heads** plus "Takeaway." (RoboColosseum, GAM).
- **No intervals** (method-paper convention), per Ishneet's decision.

## Full reads, 25 Nov 2026: MolmoSpaces-CommonSense, VLALagBench, RoboColosseum

### MolmoSpaces-CommonSense (Ai2/UW; Jiafei is a middle author; evaluation paper, 6-page IEEE)
- **Abstract:** "Real-world X requires A, B, C in addition to low-level execution. However, existing benchmarks primarily test the latter …". Then "We address this by introducing …", followed by three findings with rounded numbers ("drop by over 50%", "30% of the time", "about 50% of the time"). Then "Further, VLM-based success estimation struggles …". It ends "Our results suggest that existing benchmarks may substantially overestimate zero-shot real-world readiness."
- **Intro:** opens on an aphorism ("Manipulation in the real world is a reasoning problem before it is a control problem."), then the gap. Then "In this work, we introduce", with scope stated modestly: "Our goal is not to claim completeness but to provide a concrete framework …". Results are "strikingly consistent across architectures". It closes on "More broadly, this study is about what we choose to measure."
- **Results:** section heads are questions:
  - "A. How Does Policy Performance Change with Clutter?"
  - "B. Are Policies Steerable by Language?"
  - "D. Can VLMs Judge Policy Rollouts …?"
  - "E. Do Policies Fail at Reasoning or at Execution?"
  - "F. Is Architecture or Data the Bottleneck …?"

  Each section ends with a boxed "Takeaway N:" of one or two sentences.
- **Kills the boring explanation explicitly:** "We address the possible explanation that these policies are simply poor at grasping in general by reporting …". It removes one clause of the success condition and shows that success doubles.
- **Statistics:** it uses credible intervals and a χ² test, because it is an evaluation paper.
- **Ending:** a short "Limitations and Future Work" paragraph, then a three-sentence Conclusion.

### VLALagBench (NUS; Jiafei is a middle author; MLSys-style)
- **Title:** "Understanding When and Why X Matters".
- **Abstract:** promise, then "the relationship between X and task success remains poorly understood", then "we introduce X, a comprehensive benchmark for studying …". The headline finding is "even a modest X of 100 ms can nearly halve task success …", followed by a mechanism sentence ("These differences reflect …"), then "Building on these findings, we develop …", ending "We believe … provide a solid foundation".
- **Fig. 1:** a schematic mapping sections to the questions Q1–Q4, with ticks.
- **Intro:**
  - gap from two perspectives (systems, benchmarking);
  - "In this paper, we present …", listing the factors studied as (1)–(5);
  - "Our evaluation yields four key findings, each addressing a research question". Each Q is in bold with a two-to-three-sentence answer and its numbers (e.g. "from 71.5% to 40.5%");
  - three contributions as bullets.
- **"Research gap." paragraph:** closes the background section.
- **Design principles paragraph:** "To ensure that performance drops reflect latency sensitivity rather than baseline policy failures or simulator artifacts …". It picks LIBERO because public checkpoints are near-perfect in static scenes, and rules out benchmarks where π0.5 scores only 17–28%.
- **Results:** each Q is restated, then a boxed "Finding N." with sub-findings (2.1) and (2.2), each explained by a mechanism. Numbers are written "from A% to B% (57% of its zero-latency success rate)".
- **Rigour:** 200 rollouts per condition, no intervals in the main results.
- **Second simulator:** placed in the appendix (Isaac Sim DOM) as "cross-simulator verification", alongside real robots.
- **Conclusion:** "represents a foundational step toward understanding …".

### RoboColosseum (Jiafei last and corresponding author; megaproject): re-read
- **Abstract:** a findings list, each finding one sentence with a number (5,699 comparisons, W = 0.24). It ends "These results show how …".
- **Intro:** epigraph, field shift, the two requirements to reconcile, "We introduce …", and a findings paragraph with numbers. It ends "These findings demonstrate the importance of …".
- **Research questions:** RQ1–RQ5 as bullets, each with a bold name.
- **Results:** each RQ subsection has bold one-line finding heads such as "Frontier agents achieve competitive manipulation performance, but performance varies across agents and embodiments." Counts are written "agents achieve greater progress in 394 comparisons, VLAs in 265, and the remaining 242 are tied". Each RQ ends with a "Takeaway." paragraph of two to four sentences.
- **Hedging:** observational trends are hedged: "Although these trends are observational and may partly reflect …".
- **Statistics:** heavy (it is an evaluation paper).
- **Limitations:** "represents an initial snapshot … rather than an exhaustive evaluation"; "Future evaluations can naturally extend …".

### What this means for StayDone + RoboEval
- **Main text, not appendix.** RoboEval goes in the main text because Jiafei asked for beyond-LIBERO. VLALagBench's appendix placement fits its secondary simulator, which is not our case.
- **Design-principle sentence (VLALagBench):** "We use the RoboEval challenge winner because it is near-perfect under the official first-success protocol, so any loss without the flag is attributable to what happens after success, not to policy failure."
- **Kill the boring explanation (CommonSense):** the RoboEval undo split (object displaced vs grasp re-engaged) plays the same role as CommonSense removing the part-specific clause. One sentence in the text, with the table in the appendix.
- **Headline-finding form (VLALagBench):** "even the challenge winner, which reaches the goal in 99% of episodes, holds it in only 72%". Pair each number with its mechanism ("because its training episodes end at success").
- **Takeaway style:** CommonSense and RoboColosseum both end each result block with a Takeaway, but they are evaluation papers. Our method-paper template (Force2Act, LIT, BiCAT, GAM) uses bold finding heads instead. Keep bold heads; don't add Takeaway boxes.
- **Statistics:** none, as before. The papers that use statistics are his group's evaluation papers, where statistics are the product.

## Closest in vein, full reads 25 Nov 2026: AHA (first author, 2024) and FailSafe (co-author, 2025)
- **AHA:** a VLM that detects and explains manipulation failures. It is trained on FailGen data, i.e. procedurally perturbed successful simulation demos.
  - **Intro:** human hook ("Learning from failure is a fundamental aspect of human intelligence"), then the question "How can we enable these models to autonomously detect and reason about their own failures …?". Three numbered contributions in bold, each followed by its evidence.
  - **Results:** bold one-line finding heads ("AHA generalizes across embodiments, unseen environments, and novel tasks.", "AHA's performance scales with data size."). Gains are written "outperforms GPT-4o-ICL by an average of 13.4% difference".
  - **Downstream use:** 10 trials per task (TAMP) and 25 episodes per task (Manipulate-Anything sub-task verification, "+5% on average").
  - **Ending:** Limitations, then Conclusion.
- **FailSafe:** generates failures by perturbing motion-planner demos in ManiSkill and fine-tunes LLaVA-OV-7B to detect failures and output recovery Δ-actions.
  - **Deployment:** runs beside frozen VLAs (π0-FAST, OpenVLA, OpenVLA-OFT), taking over every 10 steps. This is the closest system shape to StayDone: an external checker, frozen policies, a 10-step cadence.
  - **Main table:** ✗/✓/Δ rows per VLA, 25 trials per task, three tasks. Gains are +4.0, +22.6 and +8.0 points on average, with +0.0 shown plainly where the base is already strong.
  - **Generalisation:** tables for novel objects and a novel embodiment, plus a VLM comparison table (binary success, failure-type accuracy, cosine similarity).
  - **Overhead:** inference overhead reported in seconds.
  - **Limitations:** two sentences ("motion-level recovery … not object-level errors").
- **Implications for StayDone:**
  - Our rigour (350 instances × 3 attempts, 2 policies, label ablations, a second benchmark) is well above both papers.
  - Our lineage is his own: AHA (detect failure), Manipulate-Anything (verify and retry), FailSafe (an external checker for frozen VLAs), then StayDone (verify that success still holds, stop, keep or retry). FailSafe is now cited in Related Work.
  - Table style matches: Base/Ours/Δ with plain +0.0 rows is exactly how he reports.
