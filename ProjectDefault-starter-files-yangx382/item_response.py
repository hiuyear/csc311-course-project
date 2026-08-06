from utils import (
    load_train_csv,
    load_valid_csv,
    load_public_test_csv,
    load_train_sparse,
)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def sigmoid(x):
    """Apply sigmoid function."""
    return np.exp(x) / (1 + np.exp(x))


def neg_log_likelihood(data, theta, beta):
    """Compute the negative log-likelihood.

    You may optionally replace the function arguments to receive a matrix.

    :param data: A dictionary {user_id: list, question_id: list,
    is_correct: list}
    :param theta: Vector
    :param beta: Vector
    :return: float
    """
    #####################################################################
    # TODO:                                                             #
    # Implement the function as described in the docstring.             #
    #####################################################################
    log_lklihood = 0.0
    for i, q in enumerate(data["question_id"]):
        u = data["user_id"][i]
        c = data["is_correct"][i]
        x = theta[u] - beta[q]
        log_lklihood += c * x - np.log(1 + np.exp(x))
    #####################################################################
    #                       END OF YOUR CODE                            #
    #####################################################################
    return -log_lklihood


def update_theta_beta(data, lr, theta, beta):
    """Update theta and beta using gradient descent.

    You are using alternating gradient descent. Your update should look:
    for i in iterations ...
        theta <- new_theta
        beta <- new_beta

    You may optionally replace the function arguments to receive a matrix.

    :param data: A dictionary {user_id: list, question_id: list,
    is_correct: list}
    :param lr: float
    :param theta: Vector
    :param beta: Vector
    :return: tuple of vectors
    """
    #####################################################################
    # Gradient of log-likelihood: d/dtheta_i = sum_j [c_ij - sigma(theta_i - beta_j)]
    # d/dbeta_j = sum_i [sigma(theta_i - beta_j) - c_ij]
    d_theta = np.zeros_like(theta)
    d_beta = np.zeros_like(beta)
    for i, q in enumerate(data["question_id"]):
        u = data["user_id"][i]
        c = data["is_correct"][i]
        sig = sigmoid(theta[u] - beta[q])
        d_theta[u] += c - sig
        d_beta[q]  += sig - c
    theta += lr * d_theta
    beta  += lr * d_beta
    #####################################################################
    return theta, beta


def irt(data, val_data, lr, iterations):
    """Train IRT model.

    You may optionally replace the function arguments to receive a matrix.

    :param data: A dictionary {user_id: list, question_id: list,
    is_correct: list}
    :param val_data: A dictionary {user_id: list, question_id: list,
    is_correct: list}
    :param lr: float
    :param iterations: int
    :return: (theta, beta, val_acc_lst)
    """
    # TODO: Initialize theta and beta.
    num_users     = max(data["user_id"]) + 1
    num_questions = max(data["question_id"]) + 1
    theta = np.zeros(num_users)
    beta  = np.zeros(num_questions)

    val_acc_lst  = []
    train_nll_lst = []
    val_nll_lst   = []

    for i in range(iterations):
        neg_lld     = neg_log_likelihood(data, theta=theta, beta=beta)
        val_neg_lld = neg_log_likelihood(val_data, theta=theta, beta=beta)
        score = evaluate(data=val_data, theta=theta, beta=beta)
        val_acc_lst.append(score)
        train_nll_lst.append(-neg_lld)
        val_nll_lst.append(-val_neg_lld)
        print("Iter: {}\tTrain NLL: {:.4f}\tVal NLL: {:.4f}\tVal Acc: {:.4f}".format(
            i, neg_lld, val_neg_lld, score))
        theta, beta = update_theta_beta(data, lr, theta, beta)

    return theta, beta, val_acc_lst, train_nll_lst, val_nll_lst


def evaluate(data, theta, beta):
    """Evaluate the model given data and return the accuracy.
    :param data: A dictionary {user_id: list, question_id: list,
    is_correct: list}

    :param theta: Vector
    :param beta: Vector
    :return: float
    """
    pred = []
    for i, q in enumerate(data["question_id"]):
        u = data["user_id"][i]
        x = (theta[u] - beta[q]).sum()
        p_a = sigmoid(x)
        pred.append(p_a >= 0.5)
    return np.sum((data["is_correct"] == np.array(pred))) / len(data["is_correct"])


def main():
    train_data = load_train_csv("./data")
    # You may optionally use the sparse matrix.
    # sparse_matrix = load_train_sparse("./data")
    val_data = load_valid_csv("./data")
    test_data = load_public_test_csv("./data")

    #####################################################################
    # (b)/(c) Train and evaluate
    lr         = 0.01
    iterations = 50

    theta, beta, val_acc_lst, train_nll_lst, val_nll_lst = irt(
        train_data, val_data, lr, iterations
    )

    val_acc  = evaluate(val_data,  theta, beta)
    test_acc = evaluate(test_data, theta, beta)
    print("\nFinal Val  Acc: {:.4f}".format(val_acc))
    print("Final Test Acc: {:.4f}".format(test_acc))

    # Training curve: log-likelihood vs iteration
    iters = list(range(1, iterations + 1))
    plt.figure(figsize=(7, 4))
    plt.plot(iters, train_nll_lst, label="Train log-likelihood")
    plt.plot(iters, val_nll_lst,   label="Validation log-likelihood")
    plt.xlabel("Iteration")
    plt.ylabel("Log-likelihood")
    plt.title("IRT Training Curve (lr={}, iterations={})".format(lr, iterations))
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("irt_training_curve.png", dpi=200)
    plt.close()
    print("Saved irt_training_curve.png")
    #####################################################################

    #####################################################################
    # (d) Probability curves for three selected questions
    j1, j2, j3 = 0, 100, 500   # questions with spread-out difficulties
    theta_range = np.linspace(-5, 5, 300)

    plt.figure(figsize=(7, 4))
    for j, label in [(j1, "j={} (β={:.2f})".format(j1, beta[j1])),
                     (j2, "j={} (β={:.2f})".format(j2, beta[j2])),
                     (j3, "j={} (β={:.2f})".format(j3, beta[j3]))]:
        plt.plot(theta_range, sigmoid(theta_range - beta[j]), label=label)
    plt.xlabel("Student ability θ")
    plt.ylabel("P(correct)")
    plt.title("IRT: P(correct) vs θ for three questions")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("irt_probability_curves.png", dpi=200)
    plt.close()
    print("Saved irt_probability_curves.png")
    #####################################################################


if __name__ == "__main__":
    main()
