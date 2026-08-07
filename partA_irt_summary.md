# Part A.2 (Item Response Theory)

## (a) Log-likelihood Derivation

Given the one-parameter IRT model:

$$p(c_{ij}=1 \mid \theta_i, \beta_j) = \sigma(\theta_i - \beta_j) = \frac{e^{\theta_i - \beta_j}}{1 + e^{\theta_i - \beta_j}}$$

The log-likelihood over all observed entries $\Omega$ is:

$$\log p(C \mid \theta, \beta) = \sum_{(i,j) \in \Omega} \left[ c_{ij}(\theta_i - \beta_j) - \log\!\left(1 + e^{\theta_i - \beta_j}\right) \right]$$

**Gradient with respect to $\theta_i$:**

$$\frac{\partial \ell}{\partial \theta_i} = \sum_{j:(i,j)\in\Omega} \left[ c_{ij} - \sigma(\theta_i - \beta_j) \right]$$

**Gradient with respect to $\beta_j$:**

$$\frac{\partial \ell}{\partial \beta_j} = \sum_{i:(i,j)\in\Omega} \left[ \sigma(\theta_i - \beta_j) - c_{ij} \right]$$

Both follow from the standard logistic derivative: $\frac{d}{dx}\log\sigma(x) = 1 - \sigma(x)$ and $\frac{d}{dx}\log(1-\sigma(x)) = -\sigma(x)$.

---

## (b) Training Curve

**Hyperparameters:** learning rate = 0.01, iterations = 50, θ and β initialized to 0.

Both log-likelihoods increase rapidly in the first ~10 iterations. The training log-likelihood continues to rise monotonically. The validation log-likelihood peaks near iteration 30 (−3934.7) and then slowly decreases, indicating mild overfitting at later iterations.

Plot saved to: `irt_training_curve.png`

| Iteration | Train log-lik | Val log-lik | Val Acc |
|-----------|--------------|-------------|---------|
| 0         | −39293       | −4912       | 0.6008  |
| 9         | −31233       | −4016       | 0.7060  |
| 19        | −30185       | −3945       | 0.7060  |
| 29        | −29815       | **−3935**   | 0.7067  |
| 39        | −29653       | −3937       | 0.7056  |
| 49        | −29573       | −3942       | 0.7059  |

---

## (c) Final Validation and Test Accuracy

| Split          | Accuracy   |
|----------------|------------|
| **Validation** | **0.7060** |
| **Test**       | **0.7067** |

---

## (d) Probability Curves for Three Questions

Three questions were selected: j = 0, 100, and 500, with trained difficulty parameters:

| Question | β (difficulty) |
|----------|---------------|
| j = 0    | 0.1638        |
| j = 100  | −0.2786       |
| j = 500  | 0.2659        |

Plot saved to: `irt_probability_curves.png`

Each curve shows $p(c_{ij}=1) = \sigma(\theta_i - \beta_j)$ as a function of student ability $\theta_i$.

**Shape:** All three curves are sigmoid (S-shaped), monotonically increasing from 0 to 1. This reflects that a student with very low ability ($\theta \to -\infty$) has near-zero probability of answering correctly, while a very able student ($\theta \to +\infty$) is nearly certain to be correct.

**Horizontal shift:** The curves are identical in shape but shifted along the $\theta$ axis by $\beta_j$. A question with higher $\beta_j$ (e.g., j=500, β=0.27) shifts the curve rightward — a student needs greater ability to achieve the same probability of success. Conversely, question j=100 (β=−0.28) is easier: the curve sits to the left, meaning even lower-ability students have a reasonable chance of answering correctly.

**Interpretation:** Each curve is an Item Characteristic Curve (ICC). The $\beta_j$ value marks the point at which a student has exactly 50% probability of a correct response — the question's "difficulty threshold" on the ability scale.
