"""Utilitário: checar se PyTorch e ResNet-18 carregam no ambiente.

Uso: python utils/testar_pytorch.py
Não usa nenhum áudio nem dado de voz.
"""

import torch
import torchvision.models as models


def main():
    print("PyTorch:", torch.__version__)
    print("GPU disponivel" if torch.cuda.is_available()
          else "Rodando em CPU")
    models.resnet18(weights=None)
    print("ResNet-18 carregada com sucesso")


if __name__ == "__main__":
    main()
