import numpy as np
from torch.autograd import Variable
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.utils.data
import torch
import matplotlib.pyplot as plt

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
        filled with 0. (network's INPUT)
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
    zero_train_matrix = torch.FloatTensor(zero_train_matrix) # nn's INPUT, NaN replaced by 0
    train_matrix = torch.FloatTensor(train_matrix) #a mask of zero_train_matrix, NaN left as-is (actual observation of entries)

    return zero_train_matrix, train_matrix, valid_data, test_data


class AutoEncoder(nn.Module):
    def __init__(self, num_question, k=100):
        """Initialize a class AutoEncoder.

        :param num_question: int
        :param k: int
        """
        super(AutoEncoder, self).__init__()

        # Define linear functions.
        # one nn.Linear per layer. this autoencoder has exactly two
        # g encodes 1774 -> k (the bottleneck), h decodes k -> 1774
        self.g = nn.Linear(num_question, k)
        self.h = nn.Linear(k, num_question)

    def get_weight_norm(self):
        """Return ||W^1||^2 + ||W^2||^2.

        :return: float
        """
        # returns the weight norm  (size of each weight matrix) of EACH layer.
        g_w_norm = torch.norm(self.g.weight, 2) ** 2
        h_w_norm = torch.norm(self.h.weight, 2) ** 2
        return g_w_norm + h_w_norm

    def forward(self, inputs):
        """Return a forward pass given inputs.

        :param inputs: user vector.
        :return: user vector.
        """
        #####################################################################
        # TODO:                                                             #
        # Implement the function as described in the docstring.             #
        # Use sigmoid activations for f and g.                              #
        #####################################################################
        encoded = torch.sigmoid(self.g(inputs))
        decoded = torch.sigmoid(self.h(encoded))
        #####################################################################
        #                       END OF YOUR CODE                            #
        #####################################################################
        return decoded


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
    :return: None
    """
    # TODO: Add a regularizer to the cost function.

    # Tell PyTorch you are training the model.
    model.train()

    # for question 3.2d: collect training loss to plot
    train_loss_history = [] # one number per epoch
    valid_loss_history = []

    # Define optimizers and loss function.
    optimizer = optim.SGD(model.parameters(), lr=lr)
    num_student = train_data.shape[0]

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

            reconstruction_loss = torch.sum((output - target) ** 2.0)
            loss = reconstruction_loss + (lamb / 2) * model.get_weight_norm()
            loss.backward()


            train_loss += reconstruction_loss.item()
            optimizer.step()

        valid_acc = evaluate(model, zero_train_data, valid_data)
        valid_loss = squared_error_loss(model, zero_train_data, valid_data)

        train_loss_history.append(train_loss)
        valid_loss_history.append(valid_loss)

        print(
            "Epoch: {} \tTraining Cost: {:.6f}\t " "Valid Acc: {}".format(
                epoch, train_loss, valid_acc
            )
        )
    return train_loss_history, valid_loss_history
    #####################################################################
    #                       END OF YOUR CODE                            #
    #####################################################################


def evaluate(model, train_data, valid_data):
    """Evaluate the valid_data on the current model.

    :param model: Module
    :param train_data: 2D FloatTensor
    :param valid_data: A dictionary {user_id: list,
    question_id: list, is_correct: list}
    :return: float
    """
    # measures accuracy of an already-trained model.

    # runs a user's row throguh the trained model -> user predicted answers output row
    # reads off predicted prob, threshold it to define correct/false
    # compare with the actual result from the target question (throw away other questions) from valid set ->

    # Tell PyTorch you are evaluating the model.
    model.eval()

    total = 0
    correct = 0

    for i, u in enumerate(valid_data["user_id"]):
        inputs = Variable(train_data[u]).unsqueeze(0)
        output = model(inputs)

        # The model hands you 1774 numbers, a predicted probability for every question, including the ~1500 that student never touched
        #You care about exactly one of them: the question in the eval pair
        # So you index at that position and throw the other 1773 away
        guess = output[0][valid_data["question_id"][i]].item() >= 0.5
        if guess == valid_data["is_correct"][i]:
            correct += 1
        total += 1
    return correct / float(total)

# part 3.2d, defining our own validation objective MSE
# data: the set of val/testing data at hand
def squared_error_loss(model, train_data, data):
    """Return sum of (prediction - true_answer)^2 over data's observed entries.

    :param model: Module
    :param train_data: 2D FloatTensor (pass zero_train_matrix)
    :param data: dict {user_id, question_id, is_correct}
    :return: float
    """
    model.eval()
    loss = 0.0

    # loop through each student user
    for index, user in enumerate(data["user_id"]): # i = index, u = user id
        inputs = Variable(train_data[user]).unsqueeze(0)
        output = model(inputs)  # prediction for student's entire row

        question_id = data["question_id"][index]  # get question id for that user
        prediction = output[0][question_id].item()  # get the predicted outcome for that user for that question id
        target = data["is_correct"][index]  # the target outcome

        loss += (prediction - target) ** 2
    return loss


def main():
    zero_train_matrix, train_matrix, valid_data, test_data = load_data()

    #####################################################################
    # TODO:                                                             #
    # Try out 5 different k and select the best k using the             #
    # validation set.                                                   #
    #####################################################################
    results = {}
    num_questions = train_matrix.shape[1]
    # Set model hyperparameters.
    k_values = [10, 50, 100, 200, 500]  # size of bottleneck.

    # Set optimization hyperparameters. 
    # SEE ANSWERS.MD FOR TUNING RESULTS
    lr = 0.05 # try lr = {0.001, 0.01, 0.05, 0.1} # learning rate, step size for gradient descent
    num_epoch = 8 # number of passes over the data. one epoch = one full pass over all 542 students
    lamb = 0.0  # lambda, regularization strength (penality forb large weights). BIG WEIGHTS => OVERFIT!

    for k in k_values:
        torch.manual_seed(311)  # fix seed so model's weight initialization is constant across runs
        model = AutoEncoder(num_questions, k)

        train(model, lr, lamb, train_matrix, zero_train_matrix, valid_data, num_epoch)

        # Next, evaluate your network on validation/test data
        results[k]= evaluate(model, zero_train_matrix, valid_data)

    k_best = max(results, key=results.get)
    
    print(f"\nlr={lr},num_epoch={num_epoch}, lamb={lamb}")
    for k in results:
        print(f"k = {k}: accuracy = {results[k]}")
    print(k_best)
    
    # part (d): retrain at k*, keep the loss history this time ---
    k_star = 100   # from part (c) sweep above. see ANSWERS.MD for results from tuning

    torch.manual_seed(311)                              # same pattern as the sweep loop
    best_model = AutoEncoder(num_questions, k_star)
    train_loss_history, valid_loss_history = train(
        best_model, lr, lamb, train_matrix, zero_train_matrix, valid_data, num_epoch
    )

    test_acc = evaluate(best_model, zero_train_matrix, test_data)
    print(f"k* = {k_star}, test accuracy = {test_acc:.4f}")

    # PLOT
    epochs = list(range(len(train_loss_history)))
    plt.plot(epochs, train_loss_history, label="Training")
    plt.plot(epochs, valid_loss_history, label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Squared Error Loss")
    plt.title(f"Objective vs. Epoch (k* = {k_star})")
    plt.legend()
    plt.savefig("nn_objective_vs_epoch.png")

    print("Training loss per epoch:", [f"{v:.1f}" for v in train_loss_history])
    print("Validation loss per epoch:", [f"{v:.1f}" for v in valid_loss_history])

    # part 3.2e, tune lambda
    lambdas = [0.001, 0.01, 0.1, 1.0]
    lamb_results = {}

    for lamb_val in lambdas:
        torch.manual_seed(311)
        model = AutoEncoder(num_questions, k_star)
        train(model, lr, lamb_val, train_matrix, zero_train_matrix, valid_data, num_epoch)
        lamb_results[lamb_val] = {
            "valid_acc": evaluate(model, zero_train_matrix, valid_data),
            "test_acc": evaluate(model, zero_train_matrix, test_data),
        }
        print(f"lambda = {lamb_val}: {lamb_results[lamb_val]}")

    # part 3.2e, pick lambda and report final validation and test accuracy
    lambda_star = max(lamb_results, key = lambda l: lamb_results[l]["valid_acc"])
    print (f"lambda star: {lambda_star}, {lamb_results[lambda_star]}")


    #####################################################################
    #                       END OF YOUR CODE                            #
    #####################################################################


if __name__ == "__main__":
    main()
