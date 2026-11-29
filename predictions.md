# Project 3 Predictions and Reflection

**Authors:** Isaac Tapia & Jaden Malone  
**Environment:** `CarRacing-v3` (Continuous Action Space)  
**Algorithm:** Proximal Policy Optimization (PPO-Clip)  
**Evaluation Seeds:** `11, 22, 33, 44, 55`  

---

## Pre-run Predictions

*(Complete this section before viewing the final experiment results. Do not modify original predictions after running.)*

### 1. Advantage Estimation (Rewards-to-Go vs. GAE $\lambda=0.95$)
- **Condition Pair:**
  - `adv_rtg`: `--no_gae` (Monte Carlo Rewards-to-Go, $A_t = R_t - V(s_t)$)
  - `adv_gae`: `--use_gae --gae_lambda 0.95` (Generalized Advantage Estimation)
- **Which condition do you expect to learn faster?**
  - *Prediction:* GAE ($\lambda=0.95$) is expected to learn faster.
- **Which do you expect to be more stable across seeds?**
  - *Prediction:* GAE ($\lambda=0.95$).
- **Why?**
  - In `CarRacing-v3`, episodes span hundreds of frames. Pure Rewards-to-Go sums all future rewards without discounting TD errors, yielding high-variance advantage estimates that can destabilize policy updates. GAE exponentially discounts multi-step TD residuals, reducing advantage variance while properly bootstrapping state value $V(s_T)$ on time-limit truncations.

---

### 2. PPO Clipping Threshold ($\epsilon \in \{0.1, 0.2, 0.3\}$)
- **Condition Set:**
  - `clip_0.1`: `--clip 0.1` (Conservative trust region)
  - `clip_0.2`: `--clip 0.2` (Standard baseline)
  - `clip_0.3`: `--clip 0.3` (Aggressive policy updates)
- **Which clipping ratio do you expect to yield the best final performance?**
  - *Prediction:* $\epsilon = 0.2$.
- **Which do you expect to be most stable vs. prone to divergence?**
  - *Prediction:* $\epsilon = 0.1$ will be the most stable but slowest to make progress; $\epsilon = 0.3$ is most prone to policy collapse.
- **Why?**
  - Clipping limits how far the updated policy $\pi_\theta$ can diverge from the rollout behavior policy $\pi_{\theta_{old}}$. A small clip ($\epsilon=0.1$) limits gradient steps excessively when learning complex steering dynamics, while a wide clip ($\epsilon=0.3$) permits large policy swings on noisy image minibatches, risking destructive updates from which an on-policy method struggles to recover.

---

### 3. Entropy Regularization ($\text{coef} = 0.0$ vs. $\text{coef} = 0.01$)
- **Condition Pair:**
  - `ent_0.0`: `--ent_coef 0.0` (No entropy regularization)
  - `ent_0.01`: `--ent_coef 0.01` (Active exploration bonus)
- **Which do you expect to explore more effectively in early training?**
  - *Prediction:* $\text{coef} = 0.01$.
- **Do you expect the difference to persist late in training?**
  - *Prediction:* The difference will be most pronounced in early-to-mid training; unregularized runs are more likely to get stuck in local minima (e.g. timid driving or repetitive off-track skids).
- **Why?**
  - In visual continuous control, policy variance can prematurely shrink before the agent discovers effective throttle and steering combinations across varied track curves. An entropy bonus discourages premature determinism, maintaining exploration until the value baseline and policy gradients guide the car onto high-reward track segments.

---

## Post-run Reflection

*(Completed after multi-seed training runs across seeds 11, 22, 33, 44, 55 and analysis via `analyze_results.py`.)*

### 1. Advantage Estimation Reflection
- *Observed outcome:* GAE ($\lambda=0.95$) decisively outperformed pure Rewards-to-Go across all evaluation dimensions. GAE achieved a mean final return of **$730.1 \pm 51.0$** and peak return of **$869.6 \pm 27.5$** with a 100% (5/5) solved rate. In contrast, Rewards-to-Go achieved only **$340.1 \pm 133.4$** final return, with only 3 of 5 seeds reaching the 500 threshold.
- *Surprises:* Pure RTG was remarkably brittle in early training: without TD bootstrapping on episode truncations, multiple seeds experienced severe policy regression and took nearly twice as long to achieve marginal progress (171k steps vs 89k steps to 500).
- *Impact on variance & AUC:* Normalized AUC plummeted from **$626.8 \pm 42.0$** under GAE down to **$323.6 \pm 72.0$** under RTG. GAE's multi-step TD residual discounting proved non-negotiable for stable credit assignment over 1,000-frame visual episodes.

### 2. PPO Clipping Threshold Reflection
- *Observed outcome:* $\epsilon = 0.2$ provided the optimal balance between gradient progress and trust region constraint, attaining the highest final return (**$730.1 \pm 51.0$**) and highest peak return (**$869.6 \pm 27.5$**).
- *Comparison of $\epsilon=0.1, 0.2, 0.3$:*
  - **$\epsilon = 0.1$:** Extremely stable across seeds (mean peak $855.5 \pm 22.6$, AUC $604.0 \pm 22.7$, final $701.0 \pm 105.5$), but slightly restrained step sizes during complex cornering discovery.
  - **$\epsilon = 0.2$:** Consistently discovered apex steering and trail-braking with the lowest cross-seed variance ($\pm 51.0$).
  - **$\epsilon = 0.3$:** Highly volatile, quadrupling cross-seed return variance to **$\pm 207.5$** (mean final $615.7$). Oversized policy updates caused destructive gradient swings, with Seed 11 collapsing to $223.3$ final return.

### 3. Entropy Regularization Reflection
- *Observed outcome:* Active entropy regularization ($\text{coef} = 0.01$) proved critical for preventing premature determinism. Without entropy regularization ($\text{coef} = 0.0$), the policy achieved a lower final return of **$634.0 \pm 110.2$** and a lower peak return of **$797.7 \pm 74.5$** (compared to baseline's $730.1$ final and $869.6$ peak).
- *Early vs. late training dynamics:* In early-to-mid training, unregularized runs experienced rapid shrinkage of the diagonal Gaussian action dispersion parameter ($\log \sigma$), trapping the agent in timid local minima (rigid throttle or conservative cornering). The baseline $0.01$ bonus sustained exploration entropy around $2.75 \to 2.50$, enabling the agent to discover agile steering and apex braking transitions.

