import matplotlib.pyplot as plt
import numpy as np

def visualize_predictions(images, age_pred, gender_pred, race_pred, age_true, gender_true, race_true):
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for i, ax in enumerate(axes.flat):
        ax.imshow(np.transpose(images[i].cpu().numpy(), (1, 2, 0)))
        ax.set_title(f'Age: {age_pred[i]:.1f}/{age_true[i]}\nGender: {gender_pred[i]}/{gender_true[i]}\nRace: {race_pred[i]}/{race_true[i]}')
        ax.axis('off')
    return plt