# reinforcement-learning-tabular-methods

Tabular reinforcement learning on FrozenLake and Taxi — Monte Carlo, TD(0) SARSA, n-step TD, and SARSA(λ) — comparing convergence behavior across slippery / non-slippery and 4×4 / 8×8 variants.

## Context

Coursework for **Reinforcement Learning** at IE School of Science & Technology (MCSBT, Spring 2026), under Dr. Jaume Manero. This is not a Kaggle competition; the deliverable is a set of notebooks that implement each method from scratch (no `stable-baselines3`, no `tianshou`) and a written analysis comparing them.

Environments come from [Gymnasium](https://gymnasium.farama.org/) (formerly OpenAI Gym):

- **FrozenLake-v1** — 4×4 and 8×8 grids, both `is_slippery=True` (stochastic transitions, 1/3 chance of moving in the intended direction) and `is_slippery=False` (deterministic).
- **Taxi-v3** — 500-state discrete environment, deterministic transitions, dense reward structure.

## Notebooks

| Notebook | Topic |
|---|---|
| `Activity1.ipynb` | Environment exploration, random-policy baselines, reward / observation space inspection. |
| `Activity2.ipynb` | Monte Carlo control with ε-greedy exploration on FrozenLake. |
| `Activity3.ipynb` | Monte Carlo on Taxi-v3, including first-visit vs every-visit comparisons. |
| `Activity4.ipynb` | Value iteration / model-based baselines for sanity-check optimal policies. |
| `Activity5.ipynb` | TD(0) SARSA, n-step TD (sweep over `n`), and SARSA(λ) with replacing vs accumulating traces. |
| `Summary.ipynb` | Cross-activity consolidation: comparative table, answers to the five PDF questions and the three lecture questions, headline takeaways. |

Rendered policy rollouts are committed as MP4s (`frozenlake_*.mp4`, `td_frozenlake_*.mp4`, `taxi_policy.mp4`, `volcano_policy_*.mp4`) so they can be viewed without re-running training.

## Headline findings

From `Summary.ipynb`:

- **TD(0) beats Monte Carlo unambiguously on FrozenLake.** 5×–20× faster to converge on every variant; on the hardest variant (8×8 slippery) TD(0) reaches 66% eval success while MC stalls at 24% with the same budget.
- **Best n for TD(n) on 4×4 slippery is n=3** (75% eval success), beating MC (68%), TD(0) (69%), and SARSA(λ) (69%).
- **SARSA(λ) is marginal here.** Best λ ≈ 0.3–0.7 buys 1 pp over TD(0). Trace type matters: accumulating traces collapse at high λ; replacing traces are stable.
- **Slipperiness is the dominant difficulty axis**, not map size. Going from 4×4 NS to 4×4 slippery costs more episodes than going from 4×4 NS to 8×8 NS.

Full numbers, methodology notes, and the textbook-comparison discussion live in `Summary.ipynb`.

## Stack

`gymnasium`, `numpy`, `matplotlib`, `tqdm`, `jupyter`. No deep learning framework — everything is tabular Q / V arrays.

## Reproducing

Each Activity notebook is self-contained: open it, run all cells. Random seeds are set inside each notebook. Training videos are regenerated from the learned policies in the final cells of Activities 2–5.
