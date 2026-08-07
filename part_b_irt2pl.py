"""Part B: extend the 1-parameter IRT model from Part A (item_response.py)
into a 2-parameter logistic (2PL) model by giving each question its own
discrimination parameter a_j, in addition to its difficulty beta_j.

1PL:  p(c_ij = 1) = sigmoid(theta_i - beta_j)
2PL:  p(c_ij = 1) = sigmoid(a_j * (theta_i - beta_j))

Motivation (see answers/partB_report.md for the full write-up): 1PL forces
every question to separate high- and low-ability students equally sharply
(every item characteristic curve has the same slope). That's an
underfitting assumption - real diagnostic questions differ in how
discriminating they are. a_j lets the curve's slope vary per question,
while nesting 1PL exactly at a_j = 1 for all j.

This file trains: the 1PL baseline (reusing item_response.py), an
unregularized 2PL, and a 2PL with L2 shrinkage of a_j toward 1. gamma is
selected on the VALIDATION set only; test accuracy is reported only for
the 1PL baseline and the final selected 2PL model, never used to pick
gamma. A bootstrap-resampling experiment then checks whether a_j estimates
for sparsely-observed questions are actually less stable, which is a
different (and correct) test of the "few observations -> unreliable a_j"
hypothesis than just correlating a_j's point estimate with count.
"""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utils import load_train_csv, load_valid_csv, load_public_test_csv
from item_response import irt as irt_1pl, evaluate as evaluate_1pl, sigmoid
from ensemble import bootstrap_data


def neg_log_likelihood_2pl(data, theta, beta, a):
    users = np.array(data["user_id"])
    questions = np.array(data["question_id"])
    correct = np.array(data["is_correct"], dtype=float)
    x = a[questions] * (theta[users] - beta[questions])
    log_lik = np.sum(correct * x - np.log(1 + np.exp(x)))
    return -log_lik


def update_2pl(data, lr, theta, beta, a, reg_lambda):
    """One full-batch gradient-ascent step on the (optionally shrunk)
    2PL log-likelihood.

    Gradients (derived from the standard logistic score function
    d/dx log sigmoid(x) = 1 - sigmoid(x)), with x_ij = a_j (theta_i - beta_j):
        d/dtheta_i = sum_j  a_j * (c_ij - p_ij)
        d/dbeta_j  = sum_i -a_j * (c_ij - p_ij)
        d/da_j     = sum_i  (theta_i - beta_j) * (c_ij - p_ij)  - reg_lambda * (a_j - 1)

    The reg_lambda term is a Gaussian-prior-style shrinkage of a_j toward
    1 (i.e. toward the 1PL model), not a shrinkage of theta/beta.
    """
    users = np.array(data["user_id"])
    questions = np.array(data["question_id"])
    correct = np.array(data["is_correct"], dtype=float)

    x = a[questions] * (theta[users] - beta[questions])
    p = sigmoid(x)
    err = correct - p  # c_ij - p_ij

    d_theta = np.zeros_like(theta)
    d_beta = np.zeros_like(beta)
    d_a = np.zeros_like(a)

    np.add.at(d_theta, users, a[questions] * err)
    np.add.at(d_beta, questions, -a[questions] * err)
    np.add.at(d_a, questions, (theta[users] - beta[questions]) * err)
    d_a -= reg_lambda * (a - 1.0)

    theta = theta + lr * d_theta
    beta = beta + lr * d_beta
    a = a + lr * d_a
    return theta, beta, a


def train_2pl(data, val_data, num_users, num_questions, lr, iterations, reg_lambda=0.0):
    theta = np.zeros(num_users)
    beta = np.zeros(num_questions)
    a = np.ones(num_questions)  # a_j = 1 for all j reproduces 1PL at init

    train_nll_lst, val_nll_lst, val_acc_lst = [], [], []
    for _ in range(iterations):
        train_nll_lst.append(-neg_log_likelihood_2pl(data, theta, beta, a))
        val_nll_lst.append(-neg_log_likelihood_2pl(val_data, theta, beta, a))
        val_acc_lst.append(evaluate_2pl(val_data, theta, beta, a))
        theta, beta, a = update_2pl(data, lr, theta, beta, a, reg_lambda)

    return theta, beta, a, val_acc_lst, train_nll_lst, val_nll_lst


def evaluate_2pl(data, theta, beta, a):
    users = np.array(data["user_id"])
    questions = np.array(data["question_id"])
    p = sigmoid(a[questions] * (theta[users] - beta[questions]))
    pred = p >= 0.5
    return np.sum(np.array(data["is_correct"]) == pred) / len(data["is_correct"])


def main():
    np.random.seed(311)

    train_data = load_train_csv("./data")
    val_data = load_valid_csv("./data")
    test_data = load_public_test_csv("./data")

    num_users = max(train_data["user_id"]) + 1
    num_questions = max(train_data["question_id"]) + 1

    lr, iterations = 0.01, 50  # same lr/iteration budget as the Part A 1PL baseline

    # ---- baseline: 1PL (Part A) ----
    theta1, beta1, val_acc_1pl, train_nll_1pl, val_nll_1pl = irt_1pl(
        train_data, val_data, lr, iterations
    )
    val_1pl = evaluate_1pl(val_data, theta1, beta1)
    test_1pl = evaluate_1pl(test_data, theta1, beta1)
    print("1PL        val acc: {:.4f}  test acc: {:.4f}".format(val_1pl, test_1pl))

    # ---- unregularized 2PL (used for the disentangling diagnostics below; ----
    # ---- test accuracy is NOT evaluated here, only val + train/val NLL.    ----
    theta2, beta2, a2, val_acc_2pl, train_nll_2pl, val_nll_2pl = train_2pl(
        train_data, val_data, num_users, num_questions, lr, iterations, reg_lambda=0.0
    )
    val_2pl = evaluate_2pl(val_data, theta2, beta2, a2)
    print("2PL (γ=0)  val acc: {:.4f}  (test intentionally not checked here)".format(val_2pl))

    # ---- 2PL with a_j shrinkage toward 1: sweep regularization strength ----
    # Selection is validation-only. Test accuracy is withheld until after
    # gamma* is chosen, so the sweep itself can't leak test information.
    gammas = [0.01, 0.1, 1.0, 10.0, 100.0]
    reg_results = {}
    for gamma in gammas:
        th, be, aj, _, _, _ = train_2pl(
            train_data, val_data, num_users, num_questions, lr, iterations, reg_lambda=gamma
        )
        v = evaluate_2pl(val_data, th, be, aj)
        reg_results[gamma] = {"val": v, "theta": th, "beta": be, "a": aj}
        print("2PL (γ={:<6}) val acc: {:.4f}".format(gamma, v))

    best_gamma = max(reg_results, key=lambda g: reg_results[g]["val"])
    best = reg_results[best_gamma]
    best["test"] = evaluate_2pl(test_data, best["theta"], best["beta"], best["a"])
    print(
        "\nSelected γ*={} on validation ({:.4f}); test acc: {:.4f}".format(
            best_gamma, best["val"], best["test"]
        )
    )

    print("\n=== summary (test accuracy reported only for 1PL and selected 2PL) ===")
    print("1PL              val={:.4f} test={:.4f}".format(val_1pl, test_1pl))
    print("2PL (γ=0)        val={:.4f} test=(not evaluated)".format(val_2pl))
    print("2PL (γ*={})    val={:.4f} test={:.4f}".format(best_gamma, best["val"], best["test"]))

    # ---- disentangling: training log-likelihood vs validation log-likelihood ----
    # If the extra a_j parameters mainly fit training-set noise rather than
    # reproducible per-question structure, we'd expect a visibly larger gap
    # between 2PL and 1PL on TRAIN log-likelihood than on VAL log-likelihood.
    print("\ntrain NLL  1PL: {:.1f} -> {:.1f}   2PL(γ=0): {:.1f} -> {:.1f}".format(
        -train_nll_1pl[0], -train_nll_1pl[-1], -train_nll_2pl[0], -train_nll_2pl[-1]))
    print("val   NLL  1PL: {:.1f} -> {:.1f}   2PL(γ=0): {:.1f} -> {:.1f}".format(
        -val_nll_1pl[0], -val_nll_1pl[-1], -val_nll_2pl[0], -val_nll_2pl[-1]))
    train_gap = train_nll_2pl[-1] - train_nll_1pl[-1]  # stored as -NLL i.e. log-lik; smaller (more negative) diff = 2PL better
    val_gap = val_nll_2pl[-1] - val_nll_1pl[-1]
    print("Final train log-lik gap (2PL - 1PL): {:.1f}".format(train_gap))
    print("Final val   log-lik gap (2PL - 1PL): {:.1f}".format(val_gap))

    # ---- diagram: item characteristic curves, 1PL vs 2PL ----
    j1, j2, j3 = 0, 100, 500
    theta_range = np.linspace(-5, 5, 300)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for j in (j1, j2, j3):
        axes[0].plot(theta_range, sigmoid(theta_range - beta1[j]), label="j={} (β={:.2f})".format(j, beta1[j]))
    axes[0].set_title("1PL: identical slope for every question")
    axes[0].set_xlabel(r"Student ability $\theta$")
    axes[0].set_ylabel("P(correct)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    for j in (j1, j2, j3):
        axes[1].plot(
            theta_range,
            sigmoid(best["a"][j] * (theta_range - best["beta"][j])),
            label="j={} (β={:.2f}, a={:.2f})".format(j, best["beta"][j], best["a"][j]),
        )
    axes[1].set_title("2PL (γ={}): slope varies per question".format(best_gamma))
    axes[1].set_xlabel(r"Student ability $\theta$")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("partB_icc_comparison.png", dpi=200)
    plt.close()
    print("Saved partB_icc_comparison.png")

    # ---- diagram: train vs val log-likelihood, 1PL vs 2PL ----
    # Separate panels (not one shared axis) because train log-lik is summed
    # over ~13x more pairs than val log-lik, so on one axis the val curves
    # would be squashed flat near the bottom and the comparison unreadable.
    # train_nll_lst / val_nll_lst already store the raw (negative)
    # log-likelihood -log(NLL) despite the "nll" name (see train_2pl:
    # it appends -neg_log_likelihood_2pl(...)) - same sign convention as
    # partA_irt_summary.md, so higher/less-negative = a better fit and
    # "peaks then drifts down" is the overfitting signature, not "up".
    iters = range(iterations)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(iters, train_nll_1pl, color="tab:blue", label="1PL")
    axes[0].plot(iters, train_nll_2pl, color="tab:orange", label="2PL (γ=0)")
    axes[0].set_title("Training log-likelihood")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("Log-likelihood")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(iters, val_nll_1pl, color="tab:blue", label="1PL")
    axes[1].plot(iters, val_nll_2pl, color="tab:orange", label="2PL (γ=0)")
    axes[1].set_title("Validation log-likelihood")
    axes[1].set_xlabel("Iteration")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("partB_train_val_gap.png", dpi=200)
    plt.close()
    print("Saved partB_train_val_gap.png")

    # ---- bootstrap stability experiment: is a_j LESS STABLE for sparse questions? ----
    # Refit unregularized and shrunk 2PL on R independent bootstrap resamples
    # of the training set, then look at how much a_j itself varies run-to-run
    # for each question, and whether that variability correlates with how
    # many times the question was observed in the (fixed) original train set.
    R = 10
    a_runs_unreg = np.zeros((R, num_questions))
    a_runs_shrunk = np.zeros((R, num_questions))
    for r in range(R):
        boot = bootstrap_data(train_data)
        _, _, a_r0, _, _, _ = train_2pl(
            boot, val_data, num_users, num_questions, lr, iterations, reg_lambda=0.0
        )
        _, _, a_rg, _, _, _ = train_2pl(
            boot, val_data, num_users, num_questions, lr, iterations, reg_lambda=best_gamma
        )
        a_runs_unreg[r] = a_r0
        a_runs_shrunk[r] = a_rg
        print("bootstrap replicate {}/{} done".format(r + 1, R))

    a_std_unreg = a_runs_unreg.std(axis=0)
    a_std_shrunk = a_runs_shrunk.std(axis=0)
    q_counts = np.bincount(np.array(train_data["question_id"]), minlength=num_questions)

    corr_unreg = np.corrcoef(q_counts, a_std_unreg)[0, 1]
    corr_shrunk = np.corrcoef(q_counts, a_std_shrunk)[0, 1]
    print("\ncorr(count, std(a_j) across {} bootstrap fits), γ=0:      {:.3f}".format(R, corr_unreg))
    print("corr(count, std(a_j) across {} bootstrap fits), γ={}:  {:.3f}".format(R, best_gamma, corr_shrunk))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True, sharey=True)
    axes[0].scatter(q_counts, a_std_unreg, s=8, alpha=0.4)
    axes[0].set_title("Unregularized 2PL (γ=0), r={:.2f}".format(corr_unreg))
    axes[0].set_xlabel("# training observations for question j")
    axes[0].set_ylabel(r"std of $a_j$ across {} bootstrap fits".format(R))
    axes[0].grid(True, alpha=0.3)

    axes[1].scatter(q_counts, a_std_shrunk, s=8, alpha=0.4)
    axes[1].set_title("Shrunk 2PL (γ={}), r={:.2f}".format(best_gamma, corr_shrunk))
    axes[1].set_xlabel("# training observations for question j")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("partB_a_stability.png", dpi=200)
    plt.close()
    print("Saved partB_a_stability.png")

    # ---- negative-a_j diagnosis, using 1PL theta as the (non-circular) ----
    # ---- ability estimate instead of a per-student accuracy proxy that   ----
    # ---- would otherwise include question j's own answer.                ----
    neg_idx = np.where(a2 < 0)[0]
    print("\n{} of {} questions have negative a_j under γ=0".format(len(neg_idx), num_questions))
    users_arr = np.array(train_data["user_id"])
    questions_arr = np.array(train_data["question_id"])
    correct_arr = np.array(train_data["is_correct"])
    for j in neg_idx:
        mask = questions_arr == j
        ability = theta1[users_arr[mask]]
        c = correct_arr[mask]
        corr = np.corrcoef(ability, c)[0, 1] if len(set(c)) > 1 else float("nan")
        print("q={}: n={}, a_j={:.2f}, corr(1PL theta, correct)={:.3f}".format(
            j, mask.sum(), a2[j], corr))


if __name__ == "__main__":
    main()
