# Grokking Dynamics: A Replication and Exploration

This repository contains a PyTorch replication of the "grokking" phenomenon from the paper **"Provable Scaling Laws of Feature Emergence from Learning Dynamics of Grokking"** (arXiv:2509.21519). We explore how optimizers, activation functions, and normalization layers affect the model's ability to transition from memorization to generalization on a modular addition task.

### Core Replication: Success with Adam
Following the paper's setup (`Adam`, `lr=1e-3`, `wd=2e-4`, Quadratic activation), we successfully reproduced the grokking phenomenon. The model first memorizes the training data before suddenly generalizing.

![Successful Grokking](pic/ordinary.png)
*Fig 1. **Default Config (Adam, Quadratic, No Norm)**: Perfect grokking is achieved. The model first memorizes, then validation accuracy sharply rises to 100%.*

---
> **Disclaimer**
>
> This is an independent replication of the paper's experiments conducted by an enthusiast. While every effort has been made to align with the original work, there may be subtle discrepancies. This project is intended for exploratory purposes. Feedback, corrections, and suggestions are highly welcome! Please open an issue if you find any.
---

### How to Run
The script `main.py` contains the full implementation. Modify the parameters and model definition inside the script to run different experiments.

```bash
# Run the default experiment
python main.py
```

---

## Key Findings & Experiments

Our key finding is that the choice of optimizer is the most critical factor. The following experiments highlight the unique role of the standard Adam optimizer.

### Experiment 1: The Role of Weight Decay in Adam
With Adam, weight decay (`wd`) controls the speed of grokking. A smaller `wd` delays generalization significantly, confirming its role as the driving force out of the memorization phase.

![Small Weight Decay](pic/small_wd.png)
*Fig 2. **Adam with small `wd` (e.g., 2e-5)**: Grokking is dramatically delayed, showing `wd`'s role as the "push" towards generalization.*

### Experiment 2: The Failure of Other Optimizers
Modern optimizers like `AdamW` and `SGD` failed to achieve full grokking, even with extensive tuning. Without normalization, they suffer from severe numerical instability.

![AdamW Instability](pic/adamw_relu.png)
*Fig 3. **AdamW (No Norm)**: The model is highly unstable, periodically forgetting all learned knowledge. Validation accuracy remains near zero.*

### Experiment 3: The Stabilizing Effect of LayerNorm
Adding `LayerNorm` stabilizes training for all optimizers, allowing `AdamW` and `SGD` to achieve **partial generalization** for the first time.

![LayerNorm with Adam](pic/layernorm.png)
*Fig 4. **Adam with LayerNorm**: Grokking is still successful, though it converges to a robust but slightly suboptimal solution (~90% validation accuracy).*

![LayerNorm with AdamW](pic/adamw_layernorm.png)
*Fig 5. **AdamW with LayerNorm**: The model is stabilized but still exhibits oscillatory behavior, peaking at around 40% validation accuracy.*

### Experiment 4: The Impact of ReLU Activation
We substituted the paper's `Quadratic (x²)` activation with `ReLU`.

- With **Adam**, `ReLU` still achieves perfect grokking, showcasing Adam's robustness.
- With **AdamW**, even combining `ReLU` and `LayerNorm` fails to produce a stable, general solution.

![ReLU with Adam](pic/relu.png)
*Fig 6. **Adam with ReLU**: Grokking is successful. A notable side-effect is that the validation loss curve becomes much smoother post-generalization.*

![ReLU with AdamW and LayerNorm](pic/adamw_relu_layernorm.png)
*Fig 7. **AdamW with ReLU and LayerNorm**: Even with a standard setup, the model fails to grok, settling into an unstable state with partial generalization.*

---

## Conclusion and Hypothesis

Based on these experiments, we draw the following conclusions:

1.  **The Adam optimizer is uniquely effective for grokking in this task.** We found that only the standard **Adam** optimizer, with its specific coupled weight decay mechanism, could consistently achieve full (100%) generalization. Its success is remarkably robust, holding true even with significant changes to hyperparameters and when swapping the activation function to ReLU.

2.  **Other optimizers like AdamW and SGD fail to grok.** Even after extensive searching over learning rates and weight decay values, neither `AdamW` nor `SGD` (with momentum and weight decay) could replicate the phenomenon. They either failed due to instability or converged to suboptimal solutions.

3.  **LayerNorm provides a critical inductive bias for non-Adam optimizers.** The only scenario where `AdamW` or `SGD` achieved any meaningful generalization was when a `LayerNorm` layer was added. This led to partial grokking (30-80% validation accuracy). We **hypothesize** this is because `LayerNorm`, by projecting hidden features onto a hypersphere, introduces a structural bias that aligns with the cyclic group nature of the modular addition task, thus simplifying the problem for these optimizers.

4.  **Activation functions affect the training dynamics.** An interesting minor observation is that with the Adam optimizer, using `ReLU` resulted in a much smoother validation loss curve after generalization compared to the non-truncated `Quadratic (x²)` activation, which showed more variance.

In summary, the grokking phenomenon, as presented in the paper, appears to be an emergent property of a very specific set of conditions, with the unique learning dynamics of the **standard Adam optimizer** being the most indispensable component.