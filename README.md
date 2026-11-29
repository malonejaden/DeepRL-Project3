# CS 491 / CS 591 Deep Reinforcement Learning: Final Project (Project 3)

**Team:** Christian Maestas, Jaden Malone, Isaac Tapia  
**Algorithm:** Proximal Policy Optimization (PPO-Clip) with GAE  
**Environment:** `CarRacing-v3` (Continuous Action Space)  
**Primary Study:** Multi-Seed Empirical Ablation Study  
**Evaluation Seeds:** `11, 22, 33, 44, 55` (500,000 steps per run)  

---

## 1. Installation

### Local / Teammate Environment
Using `uv` (recommended):
```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

Or using standard `pip`:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 2. Quick Verification (Smoke Test)

Run a short 5,000-timestep smoke test to verify CNN shapes, GPU detection, and logging:

```bash
python main.py \
  --mode train \
  --env CarRacing-v3 \
  --continuous \
  --total_timesteps 5000 \
  --timesteps_per_batch 1024 \
  --condition smoke_test \
  --seed 11
```

---

## 3. Running Experiments

Target evaluation seeds: `11, 22, 33, 44, 55` (500,000 agent timesteps per run).

### 1. Baseline vs. Off-Road Termination Wrapper

In standard `CarRacing-v3`, episodes run until the full 1,000-frame limit or until all track tiles are visited. The custom `CarRacingOffRoadWrapper` (`off_road_wrapper.py`) hooks into Box2D's wheel contact listener to detect when the car drives completely off the asphalt track and terminates the episode immediately, preventing unproductive wandering in grass and accelerating training wall-clock time.

- **Baseline (Standard Termination):**
  ```bash
  python main.py --mode train --env CarRacing-v3 --continuous --total_timesteps 500000 --condition baseline --seed 11
  ```
  *(Automated: `powershell -File scripts/trainingWallSeeds.ps1` or `bash scripts/trainingWallSeeds.sh`)*

- **Off-Road Termination Wrapper (`off_road_term`):**
  ```bash
  python main.py --mode train --env CarRacing-v3 --continuous --total_timesteps 500000 --condition off_road_term --terminate_on_off_road --seed 11
  ```
  *(Automated: `powershell -File scripts/trainingWallSeeds-off_road_term.ps1`)*

---

### 2. Advantage Estimation (Rewards-To-Go vs. GAE)
- **Rewards-To-Go (No GAE):**
  ```bash
  python main.py --mode train --env CarRacing-v3 --continuous --condition adv_rtg --no_gae --seed 11
  ```
- **GAE ($\lambda = 0.95$, Baseline):**
  ```bash
  python main.py --mode train --env CarRacing-v3 --continuous --condition baseline --use_gae --gae_lambda 0.95 --seed 11
  ```

---

### 3. PPO Clipping Threshold ($\epsilon \in \{0.1, 0.2, 0.3\}$)
- **$\epsilon = 0.1$:**
  ```bash
  python main.py --mode train --env CarRacing-v3 --continuous --condition clip_0.1 --clip 0.1 --seed 11
  ```
- **$\epsilon = 0.2$ (Baseline):**
  ```bash
  python main.py --mode train --env CarRacing-v3 --continuous --condition baseline --clip 0.2 --seed 11
  ```
- **$\epsilon = 0.3$:**
  ```bash
  python main.py --mode train --env CarRacing-v3 --continuous --condition clip_0.3 --clip 0.3 --seed 11
  ```

---

### 4. Entropy Regularization ($\text{coef} \in \{0.0, 0.01\}$)
- **$\text{coef} = 0.0$ (No Entropy Bonus):**
  ```bash
  python main.py --mode train --env CarRacing-v3 --continuous --condition ent_0.0 --ent_coef 0.0 --seed 11
  ```
- **$\text{coef} = 0.01$ (Baseline):**
  ```bash
  python main.py --mode train --env CarRacing-v3 --continuous --condition baseline --ent_coef 0.01 --seed 11
  ```

---

## 4. Submitting on UNM CARC (Slurm)

To run seeds in parallel across CARC GPU compute nodes:
```bash
sbatch --export=CONDITION=baseline scripts/run_carc.slurm
sbatch --export=CONDITION=off_road_term,EXTRA_ARGS="--terminate_on_off_road" scripts/run_carc.slurm
```

---

## 5. Aggregating Results & Generating Plots

To compute multi-seed metrics, generate comparison figures, and export summary tables:
```bash
python analyze_results.py
```

### Generated Artifacts
- **Standalone Vector Figures (SVG):**
  - `results/fig_baseline_vs_off_road.svg`: Baseline vs. Off-Road Termination learning curves.
  - `results/fig1_advantage_estimation.svg`: GAE ($\lambda=0.95$) vs. Rewards-To-Go curves.
  - `results/fig2_ppo_clipping.svg`: PPO Clipping Sensitivity ($\epsilon \in \{0.1, 0.2, 0.3\}$).
  - `results/fig3_entropy_regularization.svg`: Entropy Regularization ($\text{coef} \in \{0.0, 0.01\}$).
- **Summary Files:**
  - `results/summary_metrics.csv`: Machine-readable CSV with all aggregate condition metrics.
  - `results/summary_metrics.md`: Formatted Markdown table.
- **Interactive Presentation:**
  - `slideshow.html`: Complete standalone browser slideshow with speaker notes and charts.

---

### Multi-Seed Aggregate Results Master Table (Seeds 11, 22, 33, 44, 55)

| Condition | Seeds | Final Return (Mean ± Std) | Peak Return (Mean ± Std) | Normalized AUC (Mean ± Std) | Steps to 500 (Avg) | Solved (≥500) | Wall-Clock Time (hrs) | Final Ep Length |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`baseline`** ($\epsilon=0.2$, GAE, $c_2=0.01$) | 5 | **730.1 ± 51.0** | **869.6 ± 27.5** | **626.8 ± 42.0** | 89,902 | **5/5 (100%)** | 4.80h ± 0.79h | 246.4 |
| **`off_road_term`** (Off-Road Wrapper) | 5 | 568.9 ± 113.2 | 806.3 ± 41.9 | 506.1 ± 34.7 | 101,979 | **5/5 (100%)** | **4.06h ± 0.05h** | 155.4 |
| **`clip_0.1`** (Conservative $\epsilon=0.1$) | 5 | 701.0 ± 105.5 | 855.5 ± 22.6 | 604.0 ± 22.7 | 85,342 | **5/5 (100%)** | 4.02h ± 0.02h | 242.3 |
| **`clip_0.3`** (Aggressive $\epsilon=0.3$) | 5 | 615.7 ± 207.5 | 826.7 ± 32.1 | 592.4 ± 44.4 | **71,761** | **5/5 (100%)** | 4.02h ± 0.02h | 244.1 |
| **`ent_0.0`** (No Entropy Bonus) | 5 | 634.0 ± 110.2 | 797.7 ± 74.5 | 578.2 ± 54.7 | 76,491 | **5/5 (100%)** | 3.50h ± 1.12h | 246.8 |
| **`adv_rtg`** (Rewards-To-Go / No GAE) | 5 | 340.1 ± 133.4 | 547.8 ± 142.2 | 323.6 ± 72.0 | 171,606 | 3/5 (60%) | 4.36h ± 0.42h | 232.9 |

---

### Detailed Per-Seed Breakdown Across All Conditions

| Condition | Seed 11 | Seed 22 | Seed 33 | Seed 44 | Seed 55 | Final Return (Mean ± Std) | Peak Return (Mean ± Std) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`baseline`** | 822.6 (893.8) | 744.9 (847.7) | 686.6 (878.1) | 685.5 (828.3) | 710.9 (900.0) | **730.1 ± 51.0** | **869.6 ± 27.5** |
| **`off_road_term`** | 764.4 (792.6) | 487.3 (792.5) | 592.1 (757.8) | 432.5 (884.0) | 568.1 (804.8) | 568.9 ± 113.2 | 806.3 ± 41.9 |
| **`clip_0.1`** | 751.3 (854.6) | 803.5 (879.5) | 789.6 (879.8) | 527.0 (843.2) | 633.8 (820.3) | 701.0 ± 105.5 | 855.5 ± 22.6 |
| **`clip_0.3`** | 223.3 (768.0) | 732.5 (857.1) | 596.9 (820.0) | 718.1 (851.2) | 807.5 (837.3) | 615.7 ± 207.5 | 826.7 ± 32.1 |
| **`ent_0.0`** | 579.1 (868.1) | 604.5 (802.2) | 795.6 (849.0) | 713.0 (812.5) | 477.6 (656.5) | 634.0 ± 110.2 | 797.7 ± 74.5 |
| **`adv_rtg`** | 327.4 (574.8) | 150.6 (474.5) | 378.0 (575.4) | 284.5 (340.4) | 560.2 (774.0) | 340.1 ± 133.4 | 547.8 ± 142.2 |

*(Values reported as `Final Return (Peak Return)`)*

---

### Key Empirical Findings & Discussion

#### 1. Baseline vs. Off-Road Termination Wrapper
- **Training Wall-Clock Speedup:** Off-road termination achieved a mean training time of **4.06 hours** vs. **4.80 hours** for the baseline (**~15.4% faster wall-clock time**), saving approximately 3.7 GPU hours across 5 seeds.
- **Episode Length:** Mean final evaluation episode length dropped from 246.4 to 155.4 frames, confirming effective early cutoff of off-track wandering.
- **Trade-off:** The baseline attained higher final returns ($730.1 \pm 51.0$ vs. $568.9 \pm 113.2$). Immediate termination deprives the agent of the opportunity to learn recovery maneuvers (e.g. counter-steering out of grass), resulting in a "brittle boundary" policy.

#### 2. Advantage Estimation (GAE vs. Rewards-To-Go)
- **Catastrophic Variance in RTG:** Rewards-To-Go failed to reliably solve the environment, achieving only $340.1 \pm 133.4$ return with only 3 out of 5 seeds reaching the 500 threshold, compared to **$730.1 \pm 51.0$** and 100% solved rate for GAE ($\lambda=0.95$).
- **Mechanism:** On long horizons (up to 1,000 frames), summing undiscounted future rewards generates massive advantage variance. GAE's exponential TD-residual discounting and value bootstrapping are critical for visual RL.

#### 3. PPO Clipping Sensitivity ($\epsilon \in \{0.1, 0.2, 0.3\}$)
- **Optimal Balance at $\epsilon = 0.2$:** $\epsilon=0.2$ yielded the highest final return ($730.1$) and the lowest variance across seeds ($\pm 51.0$).
- **Conservative $\epsilon = 0.1$:** Produced stable policies ($701.0 \pm 105.5$) with consistent peak returns ($855.5$), but slightly restricted step size during early cornering discovery.
- **Destructive Updates at $\epsilon = 0.3$:** Allowing larger policy swings resulted in quadruple the return variance ($\pm 207.5$). In Seed 11, policy updates became excessively aggressive, regressing to a final return of only $223.3$.

#### 4. Entropy Regularization ($\text{coef} = 0.0$ vs. $0.01$)
- **Premature Variance Collapse:** In continuous Gaussian policies, without an entropy bonus ($c_2 = 0.0$), the learned $\log \sigma$ shrinks too quickly. The agent adopts deterministic, timid driving behaviors before discovering high-speed cornering dynamics.
- **Performance Impact:** `ent_0.0` reached a final mean return of $634.0 \pm 110.2$ and peak return of $797.7 \pm 74.5$—both notably lower than the baseline ($730.1$ final, $869.6$ peak). An entropy coefficient of $0.01$ maintains necessary exploration during early-to-mid training.

---

## 6. Testing / Visual Evaluation of Checkpoints

To visually render and evaluate a trained checkpoint:

### Evaluating Baseline Agent:
```bash
python main.py \
  --mode test \
  --env CarRacing-v3 \
  --continuous \
  --actor_model results/baseline/seed_11/checkpoints/actor_best.pth \
  --eval_episodes 5 \
  --render
```

### Evaluating Off-Road Termination Agent:
```bash
python main.py \
  --mode test \
  --env CarRacing-v3 \
  --continuous \
  --actor_model results/off_road_term/seed_11/checkpoints/actor_best.pth \
  --terminate_on_off_road \
  --eval_episodes 5 \
  --render
```
