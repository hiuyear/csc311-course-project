import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.autograd import Variable
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.utils.data
import torch

from utils import (
    load_valid_csv,
    load_public_test_csv,
    load_train_sparse,
)


def load_data(base_path="./data"):
    """Load the data in PyTorch Tensor.

    :return: (zero_train_matrix, train_data, valid_data, test_data)
        WHERE:
        zero_train_matrix: 2D sparse matrix where missing entries are
        filled with 0.
        train_data: 2D sparse matrix
        valid_data: A dictionary {user_id: list,
        user_id: list, is_correct: list}
        test_data: A dictionary {user_id: list,
        user_id: list, is_correct: list}
    """
    train_matrix = load_train_sparse(base_path).toarray()
    valid_data = load_valid_csv(base_path)
    test_data = load_public_test_csv(base_path)

    zero_train_matrix = train_matrix.copy()
    # Fill in the missing entries to 0.
    zero_train_matrix[np.isnan(train_matrix)] = 0
    # Change to Float Tensor for PyTorch.
    zero_train_matrix = torch.FloatTensor(zero_train_matrix)
    train_matrix = torch.FloatTensor(train_matrix)

    return zero_train_matrix, train_matrix, valid_data, test_data


class AutoEncoder(nn.Module):
    def __init__(self, num_question, k=100):
        """Initialize a class AutoEncoder.

        :param num_question: int
        :param k: int
        """
        super(AutoEncoder, self).__init__()

        # Define linear functions.
        self.g = nn.Linear(num_question, k)
        self.h = nn.Linear(k, num_question)

    def get_weight_norm(self):
        """Return ||W^1||^2 + ||W^2||^2.

        :return: float
        """
        g_w_norm = torch.norm(self.g.weight, 2) ** 2
        h_w_norm = torch.norm(self.h.weight, 2) ** 2
        return g_w_norm + h_w_norm

    def forward(self, inputs):
        """Return a forward pass given inputs.

        :param inputs: user vector.
        :return: user vector.
        """
        encoded = torch.sigmoid(self.g(inputs))
        out = torch.sigmoid(self.h(encoded))
        return out


def train(model, lr, lamb, train_data, zero_train_data, valid_data, num_epoch):
    """Train the neural network, where the objective also includes
    a regularizer.

    :param model: Module
    :param lr: float
    :param lamb: float
    :param train_data: 2D FloatTensor
    :param zero_train_data: 2D FloatTensor
    :param valid_data: Dict
    :param num_epoch: int
    :return: (train_losses, valid_accs)
    """
    model.train()

    optimizer = optim.SGD(model.parameters(), lr=lr)
    num_student = train_data.shape[0]

    train_losses = []
    valid_accs = []

    for epoch in range(0, num_epoch):
        train_loss = 0.0

        for user_id in range(num_student):
            inputs = Variable(zero_train_data[user_id]).unsqueeze(0)
            target = inputs.clone()

            optimizer.zero_grad()
            output = model(inputs)

            # Mask the target to only compute the gradient of valid entries.
            nan_mask = np.isnan(train_data[user_id].unsqueeze(0).numpy())
            target[nan_mask] = output[nan_mask]

            loss = torch.sum((output - target) ** 2.0) + (lamb / 2.0) * model.get_weight_norm()
            loss.backward()

            train_loss += loss.item()
            optimizer.step()

        valid_acc = evaluate(model, zero_train_data, valid_data)
        train_losses.append(train_loss)
        valid_accs.append(valid_acc)
        print(
            "Epoch: {} \tTraining Cost: {:.6f}\t Valid Acc: {:.4f}".format(
                epoch, train_loss, valid_acc
            )
        )

    return train_losses, valid_accs


def evaluate(model, train_data, valid_data):
    """Evaluate the valid_data on the current model.

    :param model: Module
    :param train_data: 2D FloatTensor
    :param valid_data: A dictionary {user_id: list,
    question_id: list, is_correct: list}
    :return: float
    """
    # Tell PyTorch you are evaluating the model.
    model.eval()

    total = 0
    correct = 0

    for i, u in enumerate(valid_data["user_id"]):
        inputs = Variable(train_data[u]).unsqueeze(0)
        output = model(inputs)

        guess = output[0][valid_data["question_id"][i]].item() >= 0.5
        if guess == valid_data["is_correct"][i]:
            correct += 1
        total += 1
    return correct / float(total)


def main():
    zero_train_matrix, train_matrix, valid_data, test_data = load_data()

    num_question = train_matrix.shape[1]
    lr = 0.01
    num_epoch_sweep = 25   # for k and lambda sweeps
    num_epoch_full  = 50   # for the best-k diagnostic / final runs

    # ------------------------------------------------------------------ #
    # (c) k sweep — no regularization
    # ------------------------------------------------------------------ #
    k_values = [10, 50, 100, 200, 500]
    k_val_accs = []

    for k in k_values:
        print("\n=== Training AutoEncoder with k={} ===".format(k))
        model = AutoEncoder(num_question, k=k)
        _, valid_accs = train(model, lr, 0.0, train_matrix, zero_train_matrix, valid_data, num_epoch_sweep)
        best_val = max(valid_accs)
        k_val_accs.append(best_val)
        print("k={} best val acc: {:.4f}".format(k, best_val))

    best_k = k_values[int(np.argmax(k_val_accs))]
    print("\nBest k* = {}".format(best_k))

    # ------------------------------------------------------------------ #
    # (d) Train with best k*, plot training loss and val accuracy
    # ------------------------------------------------------------------ #
    print("\n=== Training final model with k*={} ===".format(best_k))
    model_best = AutoEncoder(num_question, k=best_k)
    train_losses, valid_accs = train(
        model_best, lr, 0.0, train_matrix, zero_train_matrix, valid_data, num_epoch_full
    )

    final_val_acc = evaluate(model_best, zero_train_matrix, valid_data)
    final_test_acc = evaluate(model_best, zero_train_matrix, test_data)
    print("k*={} | Val Acc: {:.4f} | Test Acc: {:.4f}".format(best_k, final_val_acc, final_test_acc))

    epochs = list(range(1, num_epoch_full + 1))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(epochs, train_losses)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Training Loss")
    ax1.set_title("Training Loss vs Epoch (k*={})".format(best_k))
    ax1.grid(True, alpha=0.3)
    ax2.plot(epochs, valid_accs)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation Accuracy")
    ax2.set_title("Validation Accuracy vs Epoch (k*={})".format(best_k))
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("nn_training_curves.png", dpi=200)
    plt.close()
    print("Saved nn_training_curves.png")

    # ------------------------------------------------------------------ #
    # (e) Lambda sweep with best k*
    # ------------------------------------------------------------------ #
    lambda_values = [0.001, 0.01, 0.1, 1]
    lambda_val_accs = []

    for lamb in lambda_values:
        print("\n=== Lambda={} ===".format(lamb))
        model_reg = AutoEncoder(num_question, k=best_k)
        _, val_accs_reg = train(
            model_reg, lr, lamb, train_matrix, zero_train_matrix, valid_data, num_epoch_sweep
        )
        best_val_reg = max(val_accs_reg)
        lambda_val_accs.append(best_val_reg)
        print("lambda={} best val acc: {:.4f}".format(lamb, best_val_reg))

    best_lamb = lambda_values[int(np.argmax(lambda_val_accs))]
    print("\nBest lambda* = {}".format(best_lamb))

    print("\n=== Final regularized model: k*={}, lambda*={} ===".format(best_k, best_lamb))
    model_final = AutoEncoder(num_question, k=best_k)
    train(
        model_final, lr, best_lamb, train_matrix, zero_train_matrix, valid_data, num_epoch_full
    )
    final_reg_val_acc = evaluate(model_final, zero_train_matrix, valid_data)
    final_reg_test_acc = evaluate(model_final, zero_train_matrix, test_data)
    print(
        "Regularized model | Val Acc: {:.4f} | Test Acc: {:.4f}".format(
            final_reg_val_acc, final_reg_test_acc
        )
    )

    # Summary
    print("\n========== SUMMARY ==========")
    for k, acc in zip(k_values, k_val_accs):
        print("  k={:<4d}  val acc={:.4f}".format(k, acc))
    print("Best k*={}, no-reg val acc={:.4f}, test acc={:.4f}".format(
        best_k, final_val_acc, final_test_acc))
    for lam, acc in zip(lambda_values, lambda_val_accs):
        print("  lambda={:<6}  val acc={:.4f}".format(lam, acc))
    print("Best lambda*={}, reg val acc={:.4f}, test acc={:.4f}".format(
        best_lamb, final_reg_val_acc, final_reg_test_acc))


if __name__ == "__main__":
    main()
