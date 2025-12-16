# Phantom-consistent: Cross Clip Consistent Video Generation via Ingredients as priors

## Task
Procedural Video Generation for Instructional Videos

### Motivation
1. How-to cooking videos require action and context consistency across ingredients and utensils.
2. Learning from text alone is insufficient; cooking is inherently procedural and visual.
3. Existing video generation models produce short clips, struggling with long, consistent video generation.
4. Current approaches often retrieve clips or generate individual images, lacking temporal and procedural consistency. (Stitch-a-recipe/Stitch-a-demo, Illustrated Instructions).
5. Need for consistent long-form video generation for recipe instructions.

### Methodology
1. We want to develop a cross clip consistency metric to quantify the amount of discountinuity between them.
2. Develop Step-consistency and Goal-consistency metrics to quantify the clips.
3. Identity-GRPO is trained for generating consistent videos and they take human feedback for RL. Doing this manually is not possible, we want to develop a new automated metric that can percieve the stiched video clips as human and decide if they are good or not.   

### Plans of Execution
1. Supervised Fine-tuning of Phantom-WAN using Diffusion Pipe.
2. Develop a database of ingredients and kitchen tools to define the inputs for phantom-wan. 
4. Using a curated metric as a reward function for an RL based model to gain feedback on the generated video (motivated from Identity-GRPO)

## Object State Consistency Metric
In cooking, consistency is maintaining the state of an ingredient across cooking steps. Each ingredient / tool that we take say carrot. We understand these as irreversible task graphs which cannot be modified directly. Our metric essentially checks if the state transitions are expected and they happen as and when needed by the steps.  
State 1: Carrot | Full  
State 2: Carrot | Cut  
State 3: Carrot | boiled  
<img width="874" height="445" alt="image" src="https://github.com/user-attachments/assets/3337ba15-2765-4127-a2c6-29e5d70e9c30" />




## Acknowledgements
We would like to express our gratitude to Kristen Graumann for teaching the course Visual recognition. Special thanks to Joungbin An, Ashutosh for their guidance and the refined HowTo100M dataset.

## ⭐ Citation
1. If you learned anything from this repository, please  ⭐️ this repository.
2. If you find this project useful for your research, please consider citing Phantom [paper](https://arxiv.org/abs/2502.11079).

### BibTeX
```bibtex
@article{liu2025phantom,
  title={Phantom: Subject-consistent video generation via cross-modal alignment},
  author={Liu, Lijie and Ma, Tianxiang and Li, Bingchuan and Chen, Zhuowei and Liu, Jiawei and Li, Gen and Zhou, Siyu and He, Qian and Wu, Xinglong},
  journal={arXiv preprint arXiv:2502.11079},
  year={2025}
}
```

## 📧 Contact
If you have any comments or questions regarding this open-source project, please open a new issue or contact ([Krishanu Saini](https://usualitylabs.com/#/contact)).
