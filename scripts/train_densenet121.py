from src.utils.config import load_config
from src.models.densenet121 import DenseNet121MultiTask

def main():
    config = load_config('configs/densenet121.yaml')
    model = DenseNet121MultiTask()
    print("Modèle DenseNet121 créé avec succès!")
    # Code d'entraînement à compléter

if __name__ == '__main__':
    main()