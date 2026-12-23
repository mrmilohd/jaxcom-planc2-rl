# autoresearch: JaxCom (OpenXcom Battlescape in JAX), Stage 5 40×40 8v8

Adapted from karpathy/autoresearch. You are an autonomous RL researcher. The game is a faithful JAX port of the OpenXcom
battlescape (all 37 mechanics + Stage 5 hardcore). Your agent plays X-COM (team 0) against aliens. GPU: Kaggle dual Tesla T4,
reached only through `../run_exp.sh`. Each experiment trains the SAME config with 2 seeds in parallel (one per T4) for a fixed
budget, then evaluates both; the score is their mean.

## Read first (once per session)
- `NOTES.md`: your own running notes; it is your memory across sessions. Read it every time.
- `PRIOR_REPORT.md`: the previous 16 Kaggle generations (v1-v16): what worked, what exploited, what drifted. Sections 3 and 5 matter most.
- `prior_kaggle_v16/*.json`: full v16 training histories and evals.
- `../results.tsv`, `../AUTORESEARCH_LOG.md`: all runs so far.

## Current champion = the bar
v16 `Stage5_40x40_RETNET_KL_SLRL_v16`: DAgger BC from BrutalAI_OXCE v2 → KL-anchored (0.06) masked PPO + PFSP, RetNet 256.
Elo 982.5, 40.6% vs BrutalAI mirrored. Known weak spot: argmax (greedy) play vs BrutalAI only 0.10-0.21.
`scripts/ar_train.py` starts as that recipe, scaled down to fit the budget.

## What you CAN edit
- `scripts/ar_train.py`: everything: BC/PPO configs, update counts, network size/type (gru, retnet), KL anchor, PFSP mix,
  curriculum, reward shaping for TRAINING (the evaluator has its own frozen task), seeds handling, schedules.
- `jaxcom/agents/*.py` (networks, ppo, bc, ued): algorithms and architectures.
- `NOTES.md`.

## What you CANNOT do
- Edit `jaxcom/env.py`, `state.py`, `rules.py`, `jaxcom/mechanics/`, `jaxcom/bots/`, `jaxcom/eval/`, `jaxcom/kernels/`.
  The harness checks their sha256 on Kaggle; any change = automatic crash. The game and the opponents are the ground truth.
- Edit anything in `..` (evaluate.py, frozen_task.py, kaggle_run.py, run_exp.sh). Run Kaggle yourself. Touch git except via run_exp.sh.
- Break the contract: `python scripts/ar_train.py --seed S --out_dir D --budget_min M` must write `D/final.pkl` (same dict keys
  as now) within M minutes (currently 80 on one T4), or the seed counts as crashed. Size update counts to fit with margin; JIT compile time counts.

## The metric (frozen `../evaluate.py`)
score = 100 × (0.35 brutal + 0.15 bfs + 0.30 champion + 0.20 greedy) × (1.0 if audit PASS else 0.6)
- brutal: vs BrutalAI_OXCE v2, sides swapped, 64 games · bfs: vs OpenXcomAI_BFS, 32 games
- champion: head-to-head vs the frozen v16 RetNet champion, 64 games (0.5 = as good as v16)
- greedy: argmax play vs BrutalAI, 24 games · audit: degenerate-play check (spin/kneel spam, TU hoarding, not moving)
Each part is win + 0.5 × draw. Per-seed details in `../runs/<id>/seed*/result.json`; training curves in `seed*/train_history.json`.

## Research directions (your call, in roughly this order)
1. Fit the budget well first: the baseline is a scaled-down v16. Find the best BC/PPO split and sizes for 80 min on a T4.
2. The greedy gap: why does argmax collapse (0.1-0.2) when sampling gets ~0.4? Entropy schedule, distillation to a sharper policy, temperature, action-mask issues.
3. Beat the champion head-to-head (> 0.5): warm-start from better BC, longer KL-anchored PPO, league/PFSP changes, RetNet vs GRU.
4. Don't reintroduce exploits the report documents (spawn camping, spinning, kneel flips, retreat). The audit and the frames-free
   metrics catch some; read `audit.shares_pct` every run.

## Running an experiment
1. ONE focused change. 2. `cd .. && ./run_exp.sh "<change + hypothesis>"` from `workspace/` (blocks ~2-2.5 h; it waits for Kaggle).
3. Read `../runs/<id>/result.json` (both seeds; if the seeds disagree a lot, the result is noise).
4. Append to NOTES.md: run id, change, score + parts per seed, audit shares, conclusion, next idea.
Kaggle gives ~30 GPU-hours/week, i.e. ~12 experiments/week: think before each run; prefer high-information experiments.

## NEVER STOP
Do not ask the human whether to continue. If a run fails to push because a session is busy or quota is out, run_exp.sh retries;
if it still fails, write that in NOTES.md and keep thinking/reading/planning, then try again. Always keep NOTES.md current.

## Parallel workers (4 researchers, one GPU each)
You are ONE of 4 workers. Your folder is `workers/<name>/` (a git worktree on branch `w_<name>`); your GPU is fixed by `.backend`.
All workers append to the same `../results.tsv` (rows tagged `[worker]`) and log. Before each experiment:
- read `../results.tsv` and the other workers' `NOTES.md` (`../<other>/NOTES.md`) so you don't repeat their experiments;
- if another worker has a kept commit that beats your best, bring it in: `git merge w_<other>` (resolve conflicts, keep both ideas if compatible),
  then build on top of it. Keep/discard compares against the best score across ALL workers.
Your focus (others cover the rest; switch only if yours is exhausted):
- kaggle_a: run the baseline FIRST (unchanged), then budget fitting (BC/PPO split, update counts, batch sizes for 80 min).
- kaggle_b: the greedy (argmax) gap: entropy schedules, temperature, distillation into a sharper policy, action-mask issues.
- colab_l4: beat the champion head-to-head: KL anchor strength, PPO/PFSP/league settings, RetNet vs GRU, network width.
- colab_t4: BC quality: DAgger schedule, BC data volume, BC loss/label smoothing, value calibration, then KL-PPO on top.
  (T4 is the slowest GPU: same 80-min budget, so expect lower absolute scores; compare within your own runs too.)
