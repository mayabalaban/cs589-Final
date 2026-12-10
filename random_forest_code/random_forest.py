
import random
from collections import Counter
from tree import generate_tree_info, predict

def bootstrap_sample(data):
    if len(data) == 0:
        return []
    return random.choices(data, k=len(data))

def train_random_forest(header, data, attributes, numerical_attributes, ntree, m=None, min_samples_split=2, min_gain=0.0, max_depth=None):
    #train a random forest using one bootstrap sample per tree
    forest = []

    for _ in range(ntree):
        #each tree gets its own bootstrap sample
        sample = bootstrap_sample(data)

        #tain a decision tree on that sample
        tree = generate_tree_info(header=header, data=sample, attributes=attributes, numerical_attributes=numerical_attributes, m=m, min_samples_split=min_samples_split, min_gain=min_gain, max_depth=max_depth)
        forest.append(tree)

    return forest


def predict_forest(forest, header, row):
    #predict a label using majority voting
    if len(forest) == 0:
        raise ValueError("Forest is empty")
    
    predictions = [predict(tree, header, row) for tree in forest]

    #return the most frequently predicted class
    return Counter(predictions).most_common(1)[0][0]