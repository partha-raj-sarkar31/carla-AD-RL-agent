# CARLA Autonomous Driving: Bangladesh-Inspired Traffic Evaluation

## Project Overview

This repository is a research extension of the original [CARLA Driving RL Agent](https://github.com/Luca96/carla-driving-rl-agent), which implements Proximal Policy Optimization (PPO) with Curriculum Learning for autonomous driving in the CARLA simulator.

Building upon the original research, this project focuses on extending the evaluation framework towards a **Bangladesh-inspired traffic environment** and conducting supplementary experiments to investigate autonomous driving performance under different traffic conditions.

The work retains the original reinforcement learning framework while introducing additional environment configurations, evaluation procedures, and quantitative analysis.

## Research Contributions

The contributions of this extension include:

- Development of a Bangladesh-inspired traffic environment.
- Additional traffic configuration through `bd_traffic_config.yaml`.
- Supplementary evaluation using `run_eval.py`.
- Automated experiment execution using `run_all.bat`.
- Quantitative analysis using `analyze.py`.
- Evaluation of driving performance and safety-related metrics.
- Generation of CSV tables, LaTeX results, and publication-quality figures.

## Original Research

This project builds upon:

**Reinforced Curriculum Learning for Autonomous Driving in CARLA**

Luca Anzalone, Silvio Barra, and Michele Nappi.

Published at IEEE International Conference on Image Processing (ICIP 2021).

[Original research paper](https://ieeexplore.ieee.org/abstract/document/9506673/)

**Original repository:**  
https://github.com/Luca96/carla-driving-rl-agent

## Project Scope

The supplementary experiments investigate autonomous driving performance in a Bangladesh-inspired traffic setting using the CARLA simulation environment.

The evaluation framework includes seven experimental conditions:

`E1`, `E2`, `A1`, `A2`, `A3`, `A4`, and `A5`.

The experimental results are analyzed using quantitative metrics and visualization tools.


<img width="1460" height="426" alt="image" src="https://github.com/user-attachments/assets/e0260661-0116-4210-8521-bf73d7b10a4b" />


@inproceedings{anzalone2021reinforced,
  title={Reinforced Curriculum Learning For Autonomous Driving In Carla},
  author={Anzalone, Luca and Barra, Silvio and Nappi, Michele},
  booktitle={2021 IEEE International Conference on Image Processing (ICIP)},
  pages={3318--3322},
  year={2021},
  organization={IEEE}
}
```
Citation for the Journal version:
```bibtex
@article{anzalone2022end,
  title={An End-to-End Curriculum Learning Approach for Autonomous Driving Scenarios},
  author={Anzalone, Luca and Barra, Paola and Barra, Silvio and Castiglione, Aniello and Nappi, Michele},
  journal={IEEE Transactions on Intelligent Transportation Systems},
  year={2022},
  pages={1-10},
  publisher={IEEE},
  doi={10.1109/TITS.2022.3160673}
}
```

