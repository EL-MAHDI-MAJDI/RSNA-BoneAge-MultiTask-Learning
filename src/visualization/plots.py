import matplotlib.pyplot as plt
import seaborn as sns

def plot_distribution(data, column, title, xlabel):
    plt.figure(figsize=(10, 6))
    sns.histplot(data[column], bins=30, kde=True)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel('Frequency')
    return plt