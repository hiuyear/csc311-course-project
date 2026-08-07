### question (ensemble)

***rough draft write-up, final answer goes in the LaTeX report.***

# process

We use bagging with 3 different base models: User-based KNN, IRT, and ALS
(matrix factorization trained with SGD). Implementation is in `ensemble.py`.

**Base-model selection.** We selected User-based KNN, IRT, and ALS because
they make predictions using substantially different modeling assumptions.
User-KNN is a local similarity-based method that predicts responses from
students with similar answer patterns. IRT is a global parametric model
that represents each student by an ability parameter and each question by
a difficulty parameter. ALS instead learns multidimensional latent
representations for both students and questions. We therefore expected the
three models to capture complementary structures in the response matrix
and potentially make less correlated errors, which makes them suitable
candidates for an ensemble.

1. **Bootstrap.** For each base model we draw an independent bootstrap
   resample of the training set: sample `len(train_data)` (user, question,
   is_correct) triples with replacement from `train_data`. Each of the 3
   models therefore sees its own resampled version of the training set, not
   the original one, and not each other's.
   - For IRT and ALS, which train directly off the triple list, a triple
     that got resampled twice literally shows up twice, so it correctly
     pulls double weight in the gradient - a faithful bootstrap.
   - For User-KNN, which needs a dense `users x questions` matrix rather
     than a triple list, a repeated triple just overwrites the same cell
     with the same value, so in practice it behaves like training on a
     random ~63% subset of the observed entries (the classic fraction of
     unique items kept by an n-out-of-n bootstrap). This still gives the
     KNN model a different view of the data than the other two, which is
     the point.
2. **Train each base model** on its own bootstrap sample with the
   hyperparameters already tuned in parts A: User-KNN with k*=11, IRT with
   lr=0.01 and 50 iterations, ALS with k=50, lr=0.01, 200000 SGD updates.
3. **Predict.** Each model outputs a probability of correctness (not yet
   thresholded) for every (user, question) pair in validation/test:
   User-KNN reads it off the imputed matrix, IRT computes
   sigmoid(theta_u - beta_q), ALS computes the clipped dot product
   u_i . z_j.
4. **Aggregate.** Average the 3 probabilities elementwise, then threshold
   at 0.5 to get the final correct/incorrect prediction, same as
   `utils.evaluate` does for any single model.

# results (seed = 311)

| model     | val acc | test acc |
|-----------|---------|----------|
| User-KNN  | 0.6504  | 0.6607   |
| IRT       | 0.6998  | 0.6960   |
| ALS       | 0.6662  | 0.6771   |
| **Ensemble** | **0.6962** | **0.7011** |

# does the ensemble help?

Yes, on test accuracy: 0.7011 beats every individual base model, including
the strongest one (IRT at 0.6960). On the validation set, the ensemble
achieved 0.6962, slightly below the best individual model, IRT (0.6998).

Why this pattern shows up:
- User-KNN and ALS are both meaningfully weaker than IRT on their own
  (65-68% vs. 70%). When the models make different errors, averaging their
  predicted probabilities can partially compensate for an incorrect or
  overly confident prediction from one model. This behavior is consistent
  with the variance-reduction motivation of ensemble methods: if the base
  learners make imperfectly correlated errors, averaging their predictions
  may produce more stable predictions.
- Because KNN and ALS are individually less accurate than IRT, their
  predictions can also move the ensemble away from a correct IRT
  prediction on some examples. This may limit the benefit obtained from
  model diversity, which is consistent with the modest test-set gain
  (+0.51 percentage points over IRT) and the near-tie on validation.
- The small difference between the validation and test results may be due
  to sampling or training variability. Since we report one bootstrap run,
  we cannot determine whether the improvement is systematic.

Overall: the ensemble achieved a small improvement in test accuracy,
increasing from 0.6960 for the strongest individual model (IRT) to 0.7011.
However, it did not outperform IRT on the validation set. Therefore, the
results suggest a potential benefit from combining diverse learners, but a
single bootstrap run is insufficient to establish that the improvement is
robust. A useful follow-up would be to rerun the full pipeline over several
random seeds and compare mean +/- std test accuracy for IRT alone versus
the ensemble, to check whether the gain persists across bootstrap samples.
