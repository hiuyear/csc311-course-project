import numpy as np
from sklearn.impute import KNNImputer
import matplotlib.pyplot as plt
from utils import (
    load_valid_csv,
    load_public_test_csv,
    load_train_sparse,
    sparse_matrix_evaluate,
)


def knn_impute_by_user(matrix, valid_data, k):
    """Fill in the missing values using k-Nearest Neighbors based on
    student similarity. Return the accuracy on valid_data.

    See https://scikit-learn.org/stable/modules/generated/sklearn.
    impute.KNNImputer.html for details.

    :param matrix: 2D sparse matrix
    :param valid_data: A dictionary {user_id: list, question_id: list,
    is_correct: list}
    :param k: int
    :return: float
    """
    nbrs = KNNImputer(n_neighbors=k)
    # We use NaN-Euclidean distance measure.
    mat = nbrs.fit_transform(matrix)
    acc = sparse_matrix_evaluate(valid_data, mat)
    print("Validation Accuracy: {}".format(acc))
    return acc


def knn_impute_by_item(matrix, valid_data, k):
    """Fill in the missing values using k-Nearest Neighbors based on
    question similarity. Return the accuracy on valid_data.

    :param matrix: 2D sparse matrix
    :param valid_data: A dictionary {user_id: list, question_id: list,
    is_correct: list}
    :param k: int
    :return: float
    """
    # Transpose to treat questions as "samples" for KNN imputation,
    # then transpose back so we can evaluate by (user_id, question_id).
    nbrs = KNNImputer(n_neighbors=k)
    mat = nbrs.fit_transform(matrix.T).T
    acc = sparse_matrix_evaluate(valid_data, mat)
    print("Validation Accuracy: {}".format(acc))
    return acc


def main():
    sparse_matrix = load_train_sparse("./data").toarray()
    val_data = load_valid_csv("./data")
    test_data = load_public_test_csv("./data")

    print("Sparse matrix:")
    print(sparse_matrix)
    print("Shape of sparse matrix:")
    print(sparse_matrix.shape)

    k_values = [1, 6, 11, 16, 21, 26]

    # User-based collaborative filtering.
    user_val_acc = []
    for k in k_values:
        print("User-based CF, k={}".format(k))
        acc = knn_impute_by_user(sparse_matrix, val_data, k)
        user_val_acc.append(acc)

    best_user_idx = int(np.argmax(user_val_acc))
    best_user_k = k_values[best_user_idx]
    print("Best user-based k*: {}".format(best_user_k))

    user_nbrs = KNNImputer(n_neighbors=best_user_k)
    user_mat = user_nbrs.fit_transform(sparse_matrix)
    user_test_acc = sparse_matrix_evaluate(test_data, user_mat)
    print("User-based test accuracy: {}".format(user_test_acc))

    # Item-based collaborative filtering.
    item_val_acc = []
    for k in k_values:
        print("Item-based CF, k={}".format(k))
        acc = knn_impute_by_item(sparse_matrix, val_data, k)
        item_val_acc.append(acc)

    best_item_idx = int(np.argmax(item_val_acc))
    best_item_k = k_values[best_item_idx]
    print("Best item-based k*: {}".format(best_item_k))

    item_nbrs = KNNImputer(n_neighbors=best_item_k)
    item_mat = item_nbrs.fit_transform(sparse_matrix.T).T
    item_test_acc = sparse_matrix_evaluate(test_data, item_mat)
    print("Item-based test accuracy: {}".format(item_test_acc))

    # Plot validation accuracy vs k for both methods.
    plt.figure(figsize=(8, 5))
    plt.plot(k_values, user_val_acc, marker="o", label="User-based CF")
    plt.plot(k_values, item_val_acc, marker="s", label="Item-based CF")
    plt.xlabel("k")
    plt.ylabel("Validation Accuracy")
    plt.title("Validation Accuracy vs k")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("knn_validation_accuracy.png", dpi=200)
    plt.show()


if __name__ == "__main__":
    main()
