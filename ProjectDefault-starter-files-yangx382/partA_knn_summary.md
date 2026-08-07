# Part A.1 — k-Nearest Neighbors

## (a) Validation Accuracy vs k

| k  | User-based | Item-based |
|----|------------|------------|
|  1 | 0.6260     | 0.6121     |
|  6 | 0.6778     | 0.6606     |
| 11 | **0.6895** | 0.6798     |
| 16 | 0.6751     | 0.6873     |
| 21 | 0.6681     | **0.6919** |
| 26 | 0.6507     | 0.6909     |

See `knn_validation_accuracy.png` for the plotted curves.

## (b) User-based: Best k* and Test Accuracy

- **k\* = 11** (highest validation accuracy: 0.6895)
- **Test accuracy = 0.6828**

## (c) Item-based Collaborative Filtering

`knn_impute_by_item` transposes the student–question matrix so that questions become rows, runs KNNImputer over question-space, then transposes back.

**Underlying assumption:** Questions that have been answered similarly across students share latent topic structure. If question A and question B have highly correlated response patterns, a student's predicted correctness on A can be inferred from their response to B.

**Best k\* = 21** (highest validation accuracy: 0.6919)  
**Test accuracy = 0.6794**

## (d) Comparison

User-based CF achieves a higher **test** accuracy (0.6828 vs. 0.6794), so **user-based collaborative filtering performs better** on the held-out test set.  
Item-based CF marginally outperforms on validation (0.6919 vs. 0.6895), indicating slight overfitting of the item-based k* selection to the validation distribution.

## (e) Limitations of kNN for This Task

1. **Sparsity sensitivity.** The student–question matrix is highly sparse (most entries are NaN). Euclidean distance between rows or columns with few overlapping observed entries is unreliable, making nearest-neighbour similarity noisy and potentially misleading.

2. **Cold-start problem.** A new student who has answered very few questions, or a newly added diagnostic question with few responses, has almost no basis for reliable similarity computation. kNN degrades significantly in these cases.

3. **Scalability.** As the number of students and questions grows, the O(n²) pairwise distance computation and storage of the dense imputed matrix become prohibitively expensive in both time and memory.

4. **No latent structure.** kNN exploits local similarity but does not model global latent factors such as student ability or question difficulty. Methods like IRT or matrix factorization can capture these factors directly and often generalise better.
