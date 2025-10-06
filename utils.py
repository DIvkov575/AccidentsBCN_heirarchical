
import pandas as pd
import numpy as np
from scipy.stats import entropy as scipy_entropy

def entropy(labels):
    """Computes entropy of a label distribution."""
    value_counts = labels.value_counts()
    return scipy_entropy(value_counts)

def conditional_entropy(x, y):
    """Computes the conditional entropy of y given x."""
    y_values = y.unique()
    total_entropy = 0
    for value in y_values:
        subset_indices = y[y == value].index
        subset_x = x[subset_indices]
        total_entropy += len(subset_indices) / len(y) * entropy(subset_x)
    return total_entropy

def information_gain(x, y):
    """Computes the information gain of y given x."""
    return entropy(x) - conditional_entropy(x, y)
