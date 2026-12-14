from sklearn.utils import shuffle
import math, statistics
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import StratifiedKFold
from sklearn import datasets
from sklearn.preprocessing import OneHotEncoder
parkinsons = pd.read_csv('./parkinsons.csv')
rice = pd.read_csv('./rice.csv')
def import_numbers():
    digits = datasets.load_digits(return_X_y=True)
    digits_x, digits_y = digits
    return pd.DataFrame(digits_x),pd.Series(digits_y)

def import_X_y(df):
    data_shuffle = shuffle(df)
    X = data_shuffle.iloc[: , 0: df.shape[1]-1]
    y = data_shuffle.iloc[: , df.shape[1]-1]
    y = pd.Series(pd.factorize(y)[0], index=y.index)

    return X,y

def get_distances(X_train,point): # returns array of distances from each point 
    dist = []
    for index, p in X_train.iterrows(): 
        dist.append((math.dist(point,p), index))
    dist.sort()
    return dist

def make_prediction(k, distances, y_train): #return 0 or 1 label
    nearest_neighbors = distances[:k]
    labels = [y_train.loc[index] for distance, index in nearest_neighbors] # Find the most common class
    return (statistics.mode(labels))

def knn_cross_validation(X, y):
    k_values = range(1,52,2)
    all_accuracies_train = {k: [] for k in k_values}
    all_accuracies_test = {k: [] for k in k_values}
    all_f1_test = {k: [] for k in k_values}
<<<<<<< Updated upstream
    data_shuffle = shuffle(test_data)
    X = data_shuffle.iloc[: , 0: attr]
    y = data_shuffle.iloc[: , attr]
    y = pd.Series(pd.factorize(y, sort=True)[0], index=y.index)
=======

>>>>>>> Stashed changes
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=4)
    for train_index, test_index in tqdm(skf.split(X, y)):
        X_train, X_test = X.iloc[train_index], X.iloc[test_index]
        y_train, y_test = y.iloc[train_index], y.iloc[test_index]
        train_mean = X_train.mean()
        train_stdev = X_train.std().replace(0,1)
        X_train = (X_train-train_mean)/train_stdev
        X_test = (X_test-train_mean)/train_stdev
        predictions_train = {k: [] for k in k_values} #to store if prediction was correct 
        predictions_test = {k: [] for k in k_values} #to store if prediction was correct  

        # Predictions for training set:
        for index, p in tqdm(X_train.iterrows()):
            
            distances = get_distances(X_train, p)

            for k in k_values:

                prediction = make_prediction(k, distances, y_train)

                if (prediction == y_train.loc[index]):
                    predictions_train[k].append(1)
                else:
                    predictions_train[k].append(0)
        
        # Predictions for test set
        for index, p in X_test.iterrows():
            
            distances = get_distances(X_train, p)

            for k in k_values:
                prediction = make_prediction(k, distances, y_train)
                predictions_test[k].append(prediction)

        for k in k_values:
            accuracy_train = statistics.mean(predictions_train[k]) #accuracy of run for one k  
            all_accuracies_train[k].append(float(accuracy_train))

            tp = fp = tn = fn  = 0 
            accuracy_test = sum(
                predicted == actual
                for predicted, actual in zip(predictions_test[k], y_test)
            ) / len(y_test)
            all_accuracies_test[k].append(float(accuracy_test))  
            class_f1_scores = [] #calc F1 for each class          
            for class_label in y.unique():
                tp = fp = fn = 0
                for predicted, actual in zip(predictions_test[k], y_test):
                    if predicted == class_label and actual == class_label: tp +=1
                    elif predicted == class_label and actual != class_label: fp +=1
                    elif predicted != class_label and actual == class_label: fn +=1
                precision = tp / (tp+fp) if (tp+fp) > 0 else 0.0
                recall = tp / (tp+fn) if (tp+fn) > 0 else 0.0
                F1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
                class_f1_scores.append(F1)
            F1 = statistics.mean(class_f1_scores)
            all_f1_test[k].append(float(F1))


    all_train = [[],[]] # [[mean, stdev], [mean, stdev], [mean, stdev]]
    all_test = [[],[]] 
    results = []
    for k in k_values:
        results.append([
            k,
            statistics.mean(all_accuracies_test[k]),
            statistics.mean(all_f1_test[k])
        ])
        train = [statistics.mean(all_accuracies_train[k]) , statistics.stdev(all_accuracies_train[k])]
        test = [statistics.mean(all_accuracies_test[k]) , statistics.stdev(all_accuracies_test[k])]
        all_train[0].append(train[0])
        all_train[1].append(train[1])
        all_test[0].append(test[0])
        all_test[1].append(test[1])
    
    results_df = pd.DataFrame(
            results,
            columns=["K", "Test Accuracy", "Test F1"]
        )
    print(results_df.to_string(index=False))

    return [all_train, all_test, k_values]


def make_graph(X, y):
    mean_stdev_kval = knn_cross_validation(X, y)
    train = mean_stdev_kval[0]
    test = mean_stdev_kval[1]

    # make training graph: 
    plt.figure()
    plt.title("Training data")
    plt.xlabel("Value of K")
    plt.ylabel("Accuracy over training data")
    xAxis = mean_stdev_kval[2] # k vals
    yAxis = train[0] # means 
    sd = train[1]
    plt.errorbar(xAxis,yAxis, yerr = sd, marker = 'o')
    plt.show()

    # make testing graph 
    plt.figure()
    plt.title("Test data")
    plt.xlabel("Value of K")
    plt.ylabel("Accuracy over test data")
    xAxis = mean_stdev_kval[2] # k vals
    yAxis = test[0] # means 
    sd = test[1]
    plt.errorbar(xAxis,yAxis, yerr = sd, marker = 'o')
    plt.show()


### RUN CODE ###
rice_X, rice_y = import_X_y(rice)
make_graph(rice_X, rice_y)

parkinsons_X, parkinsons_y = import_X_y(parkinsons)
make_graph(parkinsons_X, parkinsons_y)

digits_x, digits_y = import_numbers()
make_graph(digits_x, digits_y)
