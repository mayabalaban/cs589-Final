from collections import Counter
import math
import random

class Node:
    def __init__(self, attribute=None, prediction=None, threshold=None):
        self.attribute = attribute
        self.prediction = prediction #stores the majority class of the data
        self.children = {} #dictionary that will store {"vhigh": Node, "high": Node, etc} or if numerical {"higher": Node, "lower": Node}
        self.threshold = threshold #if numerical, stores the number its splitting by

    
def get_mode(nums):
    return Counter(nums).most_common(1)[0][0] 

def entropy_term(prob):
    if prob == 0:
        return 0
    return -prob * math.log2(prob)

def calc_entropy(data):
    neg_class_counter = 0.0
    pos_class_counter = 0.0
    for row in data:
        if int(row[-1]) == 1:
            pos_class_counter += 1
        elif int(row[-1]) == 0:
            neg_class_counter += 1

    prob_pos_class = pos_class_counter / len(data)
    prob_neg_class = neg_class_counter / len(data)

    return (entropy_term(prob_pos_class) + entropy_term(prob_neg_class))

def calc_infogain(data, child_subsets):
    if len(data) == 0:
        return 0.0

    parent_entropy = calc_entropy(data)
    weighted_child_entropy = 0.0

    for subset in child_subsets:
        if len(subset) == 0:
            continue

        weight = len(subset) / len(data)
        weighted_child_entropy += weight * calc_entropy(subset)

    return parent_entropy - weighted_child_entropy

def find_best_split(data, header, candidate_attributes, numerical_attributes):
    best_split = None
    best_gain = float("-inf")

    if len(data) == 0:
        return None

    for attr in candidate_attributes:
        column = header.index(attr)

        # Numerical attribute
        if attr in numerical_attributes:
            values = [float(row[column]) for row in data]
            threshold = sum(values) / len(values) #just taking the mean of the numerical attribute

            subsets = {
                "lower": [row for row in data if float(row[column]) <= threshold],
                "higher": [row for row in data if float(row[column]) > threshold]
            }

            #skip if either branch is empty
            if any(len(subset) == 0 for subset in subsets.values()):
                continue

            gain = calc_infogain(data, list(subsets.values()))

            split = {
                "attribute": attr,
                "is_numerical": True,
                "threshold": threshold,
                "gain": gain,
                "subsets": subsets
            }

        #categorical attribute
        else:
            values = set(row[column] for row in data)

            subsets = {
                value: [row for row in data if row[column] == value] for value in values
            }

            gain = calc_infogain(data, list(subsets.values()))

            split = {
                "attribute": attr,
                "is_numerical": False,
                "threshold": None,
                "gain": gain,
                "subsets": subsets
            }

        if gain > best_gain:
            best_gain = gain
            best_split = split

    return best_split

def generate_tree_info(header, data, attributes, numerical_attributes, m=None, min_samples_split=2, min_gain=0.0, max_depth=None, depth=0):
    if len(data) == 0:
        return Node()

    #majority class for predictions if this node becomes a leaf
    labels = [row[-1] for row in data]
    majority_class = get_mode(labels)

    #stop if all rows have the same class
    if calc_entropy(data) == 0:
        return Node(prediction=labels[0])

    #stop if there are no attributes left
    if len(attributes) == 0:
        return Node(prediction=majority_class)

    #optional stopping criteria
    if len(data) < min_samples_split:
        return Node(prediction=majority_class)

    if max_depth is not None and depth >= max_depth:
        return Node(prediction=majority_class)

    # randomly select candidate attributes for this node
    if m is None:
        m = max(1, int(math.sqrt(len(attributes))))

    num_candidates = min(m, len(attributes))
    candidate_attributes = random.sample(attributes, num_candidates)

    #find the best split among the randomly selected attributes
    best_split = find_best_split(data, header, candidate_attributes, numerical_attributes)

    #stop if no valid split exists or the gain is too small
    if best_split is None or best_split["gain"] <= min_gain:
        return Node(prediction=majority_class)

    #create a node containing its split information
    node = Node( attribute=best_split["attribute"], prediction=majority_class, threshold=best_split["threshold"])

    #build a child subtree for every branch
    for branch, subset in best_split["subsets"].items():
        child = generate_tree_info(header, subset, attributes, numerical_attributes, m=m, min_samples_split=min_samples_split, min_gain=min_gain, max_depth=max_depth, depth=depth + 1)
        node.children[branch] = child

    return node

def predict(tree, header, row):
    if len(tree.children) == 0:
        return tree.prediction

    column = header.index(tree.attribute)
    value = row[column]

    #numerical split
    if tree.threshold is not None:
        if float(value) <= tree.threshold:
            branch = "lower"
        else:
            branch = "higher"

    #categorical split
    else:
        branch = value

    #fall back to the majority class if a branch is missing
    if branch not in tree.children:
        return tree.prediction

    return predict(tree.children[branch], header, row)