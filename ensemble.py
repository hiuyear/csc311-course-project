import numpy as np
from sklearn.impute import KNNImputer

from utils import (
    load_train_csv,
    load_valid_csv,
    load_public_test_csv,
    load_train_sparse,
    evaluate,
)


def bootstrap_data(data):
    """Return a bootstrap resample of data: sample len(data) triples
    with replacement from the original training set.

    Duplicated (user, question) triples are what make this a proper
    bootstrap for IRT/ALS, since both train on the raw triple list and a
    triple sampled twice contributes twice to the gradient. For User-KNN
    (which trains on a dense matrix instead of a triple list) a repeat just
    overwrites the same cell, so the effect there is closer to "train on a
    random ~63% subset of the observed entries" - still a valid source of
    diversity between the 3 bagged models, just not weighted repetition.

    :param data: A dictionary {user_id: list, question_id: list, is_correct: list}
    :return: A dictionary in the same format, resampled with replacement.
    """
    n = len(data["user_id"])
    idx = np.random.choice(n, size=n, replace=True)
    return {
        "user_id": [data["user_id"][i] for i in idx],
        "question_id": [data["question_id"][i] for i in idx],
        "is_correct": [data["is_correct"][i] for i in idx],
    }


# ---------------------------------------------------------------------------
# Base model 1: User-based KNN
# ---------------------------------------------------------------------------
def build_matrix(data, num_users, num_questions):
    """Turn a {user_id, question_id, is_correct} dict into a dense
    num_users x num_questions matrix, NaN where unobserved.
    """
    mat = np.full((num_users, num_questions), np.nan)
    for u, q, c in zip(data["user_id"], data["question_id"], data["is_correct"]):
        mat[u, q] = c
    return mat


def train_user_knn(data, num_users, num_questions, k):
    """Fit user-based KNN imputation on a bootstrapped training set.

    :return: num_users x num_questions matrix of predicted probabilities.
    """
    mat = build_matrix(data, num_users, num_questions)
    return KNNImputer(n_neighbors=k).fit_transform(mat)


def predict_from_matrix(matrix, data):
    """Look up predicted probabilities for each (user, question) pair."""
    return np.array(
        [matrix[u, q] for u, q in zip(data["user_id"], data["question_id"])]
    )


# ---------------------------------------------------------------------------
# Base model 2: IRT (1-parameter logistic item response theory)
# ---------------------------------------------------------------------------
def sigmoid(x):
    """Apply sigmoid function."""
    return np.exp(x) / (1 + np.exp(x))


def train_irt(data, num_users, num_questions, lr, iterations):
    """Train theta (student ability) and beta (question difficulty) with
    full-batch gradient ascent on the log-likelihood.
    """
    theta = np.zeros(num_users)
    beta = np.zeros(num_questions)
    users = np.array(data["user_id"])
    questions = np.array(data["question_id"])
    correct = np.array(data["is_correct"], dtype=float)

    for _ in range(iterations):
        p = sigmoid(theta[users] - beta[questions])
        # np.add.at accumulates repeated (user, question) indices correctly,
        # which is what makes bootstrapped duplicates count multiple times.
        d_theta = np.zeros(num_users)
        d_beta = np.zeros(num_questions)
        np.add.at(d_theta, users, correct - p)
        np.add.at(d_beta, questions, p - correct)
        theta = theta + lr * d_theta
        beta = beta + lr * d_beta

    return theta, beta


def predict_irt(theta, beta, data):
    users = np.array(data["user_id"])
    questions = np.array(data["question_id"])
    return sigmoid(theta[users] - beta[questions])


# ---------------------------------------------------------------------------
# Base model 3: ALS matrix factorization (trained with SGD)
# ---------------------------------------------------------------------------
def train_als(data, num_users, num_questions, k, lr, num_iteration):
    """Learn a num_users x k student matrix u and a num_questions x k
    question matrix z such that u @ z.T approximates is_correct.
    """
    u = np.random.uniform(low=0, high=1 / np.sqrt(k), size=(num_users, k))
    z = np.random.uniform(low=0, high=1 / np.sqrt(k), size=(num_questions, k))

    users = data["user_id"]
    questions = data["question_id"]
    correct = data["is_correct"]
    n = len(users)

    for _ in range(num_iteration):
        i = np.random.randint(n)
        user, q, c = users[i], questions[i], correct[i]
        error = c - u[user] @ z[q]
        u_user = u[user].copy()
        u[user] += lr * error * z[q]
        z[q] += lr * error * u_user

    return u, z


def predict_als(u, z, data):
    users = np.array(data["user_id"])
    questions = np.array(data["question_id"])
    preds = np.sum(u[users] * z[questions], axis=1)
    # u @ z.T isn't bounded to [0, 1] like a probability should be, so clip
    # before it gets thresholded / averaged with the other two models.
    return np.clip(preds, 0.0, 1.0)


def main():
    np.random.seed(311)

    train_data = load_train_csv("./data")
    val_data = load_valid_csv("./data")
    test_data = load_public_test_csv("./data")
    num_users, num_questions = load_train_sparse("./data").shape

    # Bootstrap 3 independent resamples of the training set, one per base
    # model, so each model sees a slightly different training distribution.
    boot_knn = bootstrap_data(train_data)
    boot_irt = bootstrap_data(train_data)
    boot_als = bootstrap_data(train_data)

    # ---- base model 1: User-based KNN ----
    # k* = 11 was the best-performing k from the User-KNN sweep in knn.py.
    knn_matrix = train_user_knn(boot_knn, num_users, num_questions, k=11)
    knn_val_pred = predict_from_matrix(knn_matrix, val_data)
    knn_test_pred = predict_from_matrix(knn_matrix, test_data)
    print(
        "User-KNN  val acc: {:.4f}  test acc: {:.4f}".format(
            evaluate(val_data, knn_val_pred), evaluate(test_data, knn_test_pred)
        )
    )

    # ---- base model 2: IRT ----
    theta, beta = train_irt(boot_irt, num_users, num_questions, lr=0.01, iterations=50)
    irt_val_pred = predict_irt(theta, beta, val_data)
    irt_test_pred = predict_irt(theta, beta, test_data)
    print(
        "IRT       val acc: {:.4f}  test acc: {:.4f}".format(
            evaluate(val_data, irt_val_pred), evaluate(test_data, irt_test_pred)
        )
    )

    # ---- base model 3: ALS ----
    u, z = train_als(
        boot_als, num_users, num_questions, k=50, lr=0.01, num_iteration=200000
    )
    als_val_pred = predict_als(u, z, val_data)
    als_test_pred = predict_als(u, z, test_data)
    print(
        "ALS       val acc: {:.4f}  test acc: {:.4f}".format(
            evaluate(val_data, als_val_pred), evaluate(test_data, als_test_pred)
        )
    )

    # ---- bagging ensemble: average the 3 predicted probabilities ----
    ens_val_pred = (knn_val_pred + irt_val_pred + als_val_pred) / 3.0
    ens_test_pred = (knn_test_pred + irt_test_pred + als_test_pred) / 3.0

    print(
        "\nEnsemble  val acc: {:.4f}  test acc: {:.4f}".format(
            evaluate(val_data, ens_val_pred), evaluate(test_data, ens_test_pred)
        )
    )


if __name__ == "__main__":
    main()
