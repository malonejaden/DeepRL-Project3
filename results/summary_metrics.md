# Experiment Summary Metrics: CarRacing-v3

| Condition | Seeds | Final Return (Mean ± Std) | Peak Return (Mean ± Std) | Normalized AUC (Mean ± Std) | Steps to 500 (Avg) | 500 Reached | Wall-Clock Time (hrs) | Final Ep Length |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **baseline** (`Baseline (Standard Termination)`) | 5 | 730.1 ± 51.0 | 869.6 ± 27.5 | 626.8 ± 42.0 | 89,902 | 5/5 | 4.80h ± 0.79h | 246.4 |
| **off_road_term** (`Off-Road Termination Wrapper`) | 5 | 568.9 ± 113.2 | 806.3 ± 41.9 | 506.1 ± 34.7 | 101,979 | 5/5 | 4.06h ± 0.05h | 155.4 |
| **adv_rtg** (`Rewards-To-Go (No GAE)`) | 5 | 340.1 ± 133.4 | 547.8 ± 142.2 | 323.6 ± 72.0 | 171,606 | 3/5 | 4.36h ± 0.42h | 232.9 |
| **clip_0.1** (`Clip epsilon = 0.1`) | 5 | 701.0 ± 105.5 | 855.5 ± 22.6 | 604.0 ± 22.7 | 85,342 | 5/5 | 4.02h ± 0.02h | 242.3 |
| **clip_0.3** (`Clip epsilon = 0.3`) | 5 | 615.7 ± 207.5 | 826.7 ± 32.1 | 592.4 ± 44.4 | 71,761 | 5/5 | 4.02h ± 0.02h | 244.1 |
| **ent_0.0** (`Entropy coef = 0.0`) | 5 | 633.0 ± 111.5 | 813.8 ± 45.2 | 594.7 ± 22.5 | 76,491 | 5/5 | 4.07h ± 0.04h | 246.8 |
