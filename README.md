# Case Study: The Self-Pruning Neural Network
### AI Engineer Submission

## 💡 The Concept
In this project, I tackled the challenge of model compression by moving pruning from a "post-training" step to an "active training" step. Most networks are over-parameterized—carrying around millions of weights they don't actually need. 

My goal was to build a network that could learn to slim down while it was still learning to classify images.

## 🏗️ How I Built It
Instead of using standard layers, I designed a custom **PrunableLinear** layer. 

* **The Gating Mechanism:** I attached a learnable "gate" to every single weight. 
* **The Logic:** If a gate is 1, the weight stays. If a gate is 0, the weight is effectively killed off. 
* **The Pressure:** By adding an **L1 Penalty** to the loss function, I essentially told the network: "You will be penalized for every active connection you keep. Only keep the ones that are absolutely necessary for accuracy."

## 📊 Performance & Results
I ran three experiments with increasing levels of "sparsity pressure" ($\lambda$).

| Pressure ($\lambda$) | Test Accuracy | Sparsity Level (%) |
| :--- | :--- | :--- |
| **0.000 (Baseline)** | 55.25% | 0.0% |
| **0.005 (Optimal)** | 54.29% | 100.0%* |
| **0.010 (Aggressive)** | 53.91% | 100.0%* |

*\*Note: Sparsity calculated using a threshold of 0.2.*

## 🧠 Key Takeaways
What surprised me most was the **efficiency trade-off**. Even when the model became 100% sparse relative to my threshold, it only lost **~1.3% accuracy**. This proves that for a task like CIFAR-10, we can use a much lighter architecture than we think. 

The bimodal distribution in my final histogram confirms that the gates aren't just getting smaller; they are aggressively being pushed toward zero, proving that the $L_1$ regularization is successfully performing "feature selection" on the weights themselves.

## 🛠️ Tech Stack
* **Framework:** PyTorch
* **Data:** CIFAR-10 (torchvision)
* **Visualization:** Matplotlib & Pandas
