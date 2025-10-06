
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import entropy as scipy_entropy

# --- config.py ---
CATEGORICAL_COLS = [
    'District', 'Neighbourhood', 'Day_name', 'Month_name', 'Day_shift',
    'Pedestrian_situation', 'Vehicle_type', 'Gender', 'Person_type',
    'Pedestrian_hit_location', 'Reason_displacement_pedestrian',
    'Driver_displacement_reason', 'Accident_severity', 'Accident_type',
    'Street_type', 'Traffic_density', 'Near_holiday', 'Vehicle_type_binned',
    'Hour_binned', 'Season', 'Quarter', 'Age_binned', 'Accident_type_binned',
    'Day_type', 'Day_name_binned', 'Traffic_density_binned', 'Street_type_binned'
]

SELECTED_COLS = ['']

# --- utils.py ---
def entropy(labels):
    """Computes entropy of a label distribution."""
    value_counts = labels.value_counts()
    return scipy_entropy(value_counts)

def split_info(labels):
    """Computes the split information for a set of labels."""
    n_labels = len(labels)
    if n_labels <= 1:
        return 0
    value_counts = labels.value_counts()
    probs = value_counts / n_labels
    return -np.sum(probs * np.log2(probs))

def gain_ratio(data, target_attr, split_attr):
    """Computes the gain ratio of a split attribute with respect to a target attribute."""
    info_gain = entropy(data[target_attr]) - conditional_entropy_for_gain_ratio(data, target_attr, split_attr)
    si = split_info(data[split_attr])
    if si == 0:
        return 0
    return info_gain / si

def conditional_entropy_for_gain_ratio(data, target_attr, split_attr):
    """Computes the conditional entropy for the gain ratio calculation."""
    total_entropy = 0
    for value in data[split_attr].unique():
        partition = data[data[split_attr] == value]
        total_entropy += len(partition) / len(data) * entropy(partition[target_attr])
    return total_entropy

# --- dendrogram_mgr.py ---
class Node:
    def __init__(self, name):
        self.name = name
        self.children = []

def add_children_mgr(df, remaining_vars, parent_node):
    if not remaining_vars or len(df) == 0:
        return

    # Find the variable with the highest mean gain ratio
    mgrs = {}
    for var in remaining_vars:
        # Here, we calculate the gain ratio for each variable against all others
        # and take the mean. This is one interpretation of "Mean Gain Ratio".
        other_vars = [v for v in remaining_vars if v != var]
        if not other_vars:
            mgrs[var] = 0
            continue
        ratios = [gain_ratio(df, other_var, var) for other_var in other_vars]
        mgrs[var] = np.mean(ratios)

    best_var = max(mgrs, key=mgrs.get)

    new_remaining_vars = [v for v in remaining_vars if v != best_var]

    # Create children nodes for each label of the best variable
    for label in df[best_var].unique():
        partition_df = df[df[best_var] == label]
        child_node = Node(f"{best_var}: {label}")
        parent_node.children.append(child_node)
        add_children_mgr(partition_df, new_remaining_vars, child_node)

def get_tree_depth(node):
    if not node.children:
        return 1
    return 1 + max(get_tree_depth(child) for child in node.children)

def get_max_leaves(node):
    if not node.children:
        return 1
    return sum(get_max_leaves(child) for child in node.children)

def plot_tree(node, x, y, dx, dy, ax, level=0):
    ax.text(y, x, node.name, ha='right', va='center', fontsize=10)
    if not node.children:
        return

    num_leaves = get_max_leaves(node)
    child_x_positions = np.linspace(x - dx / 2, x + dx / 2, len(node.children))

    for i, child in enumerate(node.children):
        child_dx = dx * (get_max_leaves(child) / num_leaves)
        child_x = child_x_positions[i]
        child_y = y + dy
        ax.plot([y, child_y], [x, child_x], '-', color='gray')
        plot_tree(child, child_x, child_y, child_dx, dy, ax, level=level+1)

def main():
    # Load the data
    df = pd.read_csv('var.csv')

    df_selected = df[SELECTED_COLS].dropna()

    # Build the hierarchy as a tree
    root_node = Node("Accidents")
    add_children_mgr(df_selected, SELECTED_COLS, root_node)

    # Plot the tree
    depth = get_tree_depth(root_node)
    max_leaves = get_max_leaves(root_node)
    fig, ax = plt.subplots(figsize=(20, max_leaves * 0.5))
    plot_tree(root_node, 0, 0, max_leaves, 1, ax)
    ax.invert_yaxis()
    ax.axis('off')
    plt.title('Hierarchical Partitioning of Accidents Data (MGR)', fontsize=20)
    plt.savefig('dendrogram_mgr.png')
    print("Dendrogram saved to dendrogram_mgr.png")

if __name__ == '__main__':
    main()
