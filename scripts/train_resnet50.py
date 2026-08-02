from src.utils.config import load_config
from src.models.resnet50 import create_resnet50

def main():
    config = load_config('configs/resnet50.yaml')
    model = create_resnet50()
    print("Modèle ResNet50 créé avec succès!")
    # Code d'entraînement à compléter

if __name__ == '__main__':
    main()