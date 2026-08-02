import pandas as pd
import matplotlib.pyplot as plt

def compare_models():
    models = ['vgg16', 'resnet50', 'densenet121', 'inceptionv3']
    results = []
    for model in models:
        try:
            df = pd.read_csv(f'outputs/results/metrics_{model}.csv')
            results.append(df)
        except:
            print(f"Fichier metrics_{model}.csv non trouvé")
    
    if results:
        comparison = pd.concat(results)
        comparison.to_csv('outputs/results/comparison.csv', index=False)
        print("Comparaison sauvegardée dans outputs/results/comparison.csv")

if __name__ == '__main__':
    compare_models()