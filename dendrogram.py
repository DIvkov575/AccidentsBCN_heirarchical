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

SELECTED_COLS = ['District', 'Accident_type', 'Day_shift', 'Gender']

# --- utils.py ---
def entropy(labels):
    """Computes entropy of a label distribution."""
    value_counts = labels.value_counts()
    return scipy_entropy(value_counts)

# --- dendrogram.py ---
class Node:
    def __init__(self, name):
        self.name = name
        self.children = []

def add_children(df, remaining_vars, parent_node):
    if not remaining_vars:
        return

    # Find the variable with the highest entropy for the current partition
    entropies = {var: entropy(df[var]) for var in remaining_vars}
    best_var = max(entropies, key=entropies.get)

    new_remaining_vars = [v for v in remaining_vars if v != best_var]

    # Create children nodes for each label of the best variable
    for label in df[best_var].unique():
        partition_df = df[df[best_var] == label]
        child_node = Node(f"{best_var}: {label}")
        parent_node.children.append(child_node)
        add_children(partition_df, new_remaining_vars, child_node)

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
    add_children(df_selected, SELECTED_COLS, root_node)

    # Plot the tree
    depth = get_tree_depth(root_node)
    max_leaves = get_max_leaves(root_node)
    fig, ax = plt.subplots(figsize=(20, max_leaves * 0.5))
    plot_tree(root_node, 0, 0, max_leaves, 1, ax)
    ax.invert_yaxis()
    ax.axis('off')
    plt.title('Hierarchical Partitioning of Accidents Data', fontsize=20)
    plt.savefig('dendrogram.png')
    print("Dendrogram saved to dendrogram.png")

if __name__ == '__main__':
    main()