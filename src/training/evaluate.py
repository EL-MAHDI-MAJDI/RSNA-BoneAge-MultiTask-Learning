from .validate import validate

def evaluate(model, test_loader, device):
    return validate(model, test_loader, device)