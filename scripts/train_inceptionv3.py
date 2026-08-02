from src.utils.config import load_config
from src.models.inceptionv3 import InceptionV3MultiTask

def main():
    config = load_config('configs/inceptionv3.yaml')
    model = InceptionV3MultiTask()
    print("Modèle InceptionV3 créé avec succès!")
    # Code d'entraînement à compléter

if __name__ == '__main__':
    main()