import csv
import math
import random
import matplotlib.pyplot as plt
from collections import defaultdict
from pathlib import Path
from random_forest import train_random_forest, predict_forest
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split
import statistics

BASE_DIR = Path(__file__).resolve().parent.parent
GRAPH_DIR = BASE_DIR / "random_forest_graphs"

def stratified_k_fold(data, k=10):
    #split data into k stratified folds
    class_buckets = defaultdict(list)
    for row in data:
        class_buckets[int(row[-1])].append(row)
    
    for label in class_buckets:
        random.shuffle(class_buckets[label])
    
    folds = [[] for _ in range(k)]
    for label, rows in class_buckets.items():
        for i, row in enumerate(rows):
            folds[i % k].append(row)
            
    return folds


def evaluate_predictions(y_true, y_pred):
    #compute accuracy and F1 (binary: positive class = 1, multiclass: macro-averaged F1)
    total = len(y_true)
    accuracy = sum(1 for t, p in zip(y_true, y_pred) if t == p) / total if total > 0 else 0.0

    classes = sorted(set(y_true) | set(y_pred))
    if set(classes) <= {0, 1}:
        classes = [1]

    f1s = []
    for c in classes:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp > 0 else 0.0)

    return accuracy, sum(f1s) / len(f1s)


def cross_validate(folds, header, attributes, numerical_attributes, ntree, min_samples_split=2, min_gain=0.0, max_depth=None):
    #run k-fold on pre-built folds with the given stopping criteria
    y_true, y_pred = [], []
    k = len(folds)

    for i in range(k):
        test_fold = folds[i]
        train_fold = [row for j, fold in enumerate(folds) if j != i for row in fold]

        m = max(1, int(math.sqrt(len(attributes))))
        forest = train_random_forest(
            header=header,
            data=train_fold,
            attributes=attributes,
            numerical_attributes=numerical_attributes,
            ntree=ntree,
            m=m,
            min_samples_split=min_samples_split,
            min_gain=min_gain,
            max_depth=max_depth
        )

        for row in test_fold:
            pred = predict_forest(forest, header, row)
            y_true.append(int(row[-1]))
            y_pred.append(int(pred))

    return evaluate_predictions(y_true, y_pred)  # acc, f1


def print_table(title, settings, ntree_values, table):
    #rows = ntree values, columns = stopping criteria settings
    width = max(len(label) for label, _ in settings) + 2
    print(f"\n{title}")
    print("ntree".ljust(8) + "".join(label.rjust(width) for label, _ in settings))
    for ntree in ntree_values:
        print(str(ntree).ljust(8) + "".join(f"{table[(label, ntree)]:.4f}".rjust(width) for label, _ in settings))


def run_experiment(dataset_name, header, data, attributes, numerical_attributes, k=10):
    #test each stopping criterion individually across ntree values
    ntree_values = [1, 5, 10, 20, 30, 40, 50]
    settings = [(f"min_samples_split={v}", {"min_samples_split": v}) for v in [2, 5, 10, 20]]
    settings += [(f"min_gain={v}", {"min_gain": v}) for v in [0.001, 0.01]]
    settings += [(f"max_depth={v}", {"max_depth": v}) for v in [3, 5, 10]]

    #build folds once so every setting is evaluated on identical splits
    folds = stratified_k_fold(data, k=k)

    print(f"\nRunning Experiment: {dataset_name}")
    acc_table, f1_table = {}, {}
    for label, params in settings:
        for ntree in ntree_values:
            print(f"Testing {label}, ntree = {ntree}")
            acc, f1 = cross_validate(folds, header, attributes, numerical_attributes, ntree, **params)
            acc_table[(label, ntree)] = acc
            f1_table[(label, ntree)] = f1

    print_table(f"{dataset_name} - Table 1: Accuracy", settings, ntree_values, acc_table)
    print_table(f"{dataset_name} - Table 2: F1 Score", settings, ntree_values, f1_table)

    best_f1_label, best_f1_ntree = max(f1_table, key=f1_table.get)  # highest F1 cell
    print(f"\nBest F1 Score for {dataset_name}: {best_f1_label}, ntree={best_f1_ntree}, "
          f"accuracy={acc_table[(best_f1_label, best_f1_ntree)]:.4f}, f1={f1_table[(best_f1_label, best_f1_ntree)]:.4f}")

    best_acc_label, best_acc_ntree = max(acc_table, key=acc_table.get)  # highest Accuracy cell
    print(f"\nBest Accuracy Score for {dataset_name}: {best_acc_label}, ntree={best_acc_ntree}, "
              f"accuracy={acc_table[(best_acc_label, best_acc_ntree)]:.4f}, f1={f1_table[(best_acc_label, best_acc_ntree)]:.4f}")

    #plot accuracy and F1 vs ntree for the best stopping criterion based on best ACCURACY SCORE
    for metric_name, table in [("Accuracy", acc_table), ("F1 Score", f1_table)]:
        values = [table[(best_acc_label, ntree)] for ntree in ntree_values]
        plt.figure(figsize=(7, 4.5))
        plt.plot(ntree_values, values, marker='o', linewidth=2, color='navy')
        plt.title(f"{dataset_name} - {metric_name} vs. ntree ({best_acc_label})")
        plt.xlabel("Number of Trees (ntree)")
        plt.ylabel(metric_name)
        plt.grid(True, linestyle='--', alpha=0.6)

        filename = f"{dataset_name.replace(' ', '_')}_{metric_name.lower().replace(' ', '_')}.png"
        plt.savefig(GRAPH_DIR / filename, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved: {filename}")


def load_csv(filename, label_map=None):
    #load a csv whose label is the last column; attributes ending in "_cat" are categorical, all others numerical
    with open(BASE_DIR / filename, mode="r", encoding="utf-8") as file:
        reader = csv.reader(file)
        header = next(reader)
        raw_data = list(reader)

    attributes = header[:-1]
    numerical_attributes = {a for a in attributes if not a.endswith("_cat")}

    #cast numerical features and the label to float, leave categorical features
    data = []
    for row in raw_data:
        parsed_row = []
        for i, val in enumerate(row):
            if i == len(row) - 1:
                parsed_row.append(float(label_map[val] if label_map else val))
            elif header[i] in numerical_attributes:
                parsed_row.append(float(val))
            else:
                parsed_row.append(val)
        data.append(parsed_row)
    return header, data, attributes, numerical_attributes


def plot_accuracy_histogram(dataset_name, header, data, attributes, numerical_attributes, params, ntree=1, n_experiments=100, k=10):
    #repeat k-fold CV with fresh random folds each time to get a distribution of accuracies
    GRAPH_DIR.mkdir(exist_ok=True)
    acc_list, f1_list = [], []

    for i in range(n_experiments):
        folds = stratified_k_fold(data, k=k) 
        acc, f1 = cross_validate(folds, header, attributes, numerical_attributes, ntree, **params)
        acc_list.append(acc)
        f1_list.append(f1)
        print(f"Experiment {i + 1}/{n_experiments}: accuracy={acc:.4f}, f1={f1:.4f}")

    print(f"\n{dataset_name} (ntree={ntree}, {params})")
    print(f"Accuracy Mean: {statistics.mean(acc_list):.4f}, Std: {statistics.stdev(acc_list):.4f}")
    print(f"F1 Mean: {statistics.mean(f1_list):.4f}, Std: {statistics.stdev(f1_list):.4f}")

    for metric_name, values in [("Accuracy", acc_list), ("F1 Score", f1_list)]:
        plt.figure(figsize=(8, 6))
        plt.hist(values, bins=10, rwidth=0.9)
        plt.xlabel(metric_name)
        plt.ylabel("Frequency")
        plt.title(f"{metric_name} over {n_experiments} Experiments (ntree={ntree}, {params})")
        plt.grid(axis="y")
        filename = f"{dataset_name.replace(' ', '_')}_{metric_name.lower().replace(' ', '_')}_hist.png"
        plt.savefig(GRAPH_DIR / filename, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Saved: {filename}")

    return acc_list, f1_list



if __name__ == "__main__":
    #Hand-Written Digits Dataset
    # from sklearn import datasets
    # digits = datasets.load_digits(return_X_y=True)
    # digits_x, digits_y = digits
    # digits_attributes = [f"pixel{i}_num" for i in range(64)]
    # digits_header = digits_attributes + ["label"]
    # digits_data = [[float(v) for v in x] + [float(y)] for x, y in zip(digits_x, digits_y)]
    # run_experiment("Digits Dataset", digits_header, digits_data, digits_attributes, set(digits_attributes))

    #run_experiment("Parkinsons Dataset", *load_csv("parkinsons.csv"))

    #run_experiment("Rice Dataset", *load_csv("rice.csv", label_map={"Cammeo": 0, "Osmancik": 1}))

    #run_experiment("Credit Approval Dataset", *load_csv("credit_approval.csv"))

    # For decision tree:
    header, data, attributes, numerical_attributes = load_csv("credit_approval.csv")
    plot_accuracy_histogram("Credit Approval Dataset", header, data, attributes, numerical_attributes, params={"min_gain": 0.01}, ntree=1)