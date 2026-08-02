import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def exploratory_analysis(data):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    data['age'].hist(bins=30, ax=axes[0])
    axes[0].set_title('Age Distribution')
    
    data['gender'].value_counts().plot(kind='bar', ax=axes[1])
    axes[1].set_title('Gender Distribution')
    
    data['race'].value_counts().plot(kind='bar', ax=axes[2])
    axes[2].set_title('Race Distribution')
    
    return plt