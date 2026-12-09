"""Utilitário: gerar um espectrograma Mel ou CQT de um áudio.

Uso: python utils/gerar_espectrograma.py --entrada audio.wav --saida mel.png
     python utils/gerar_espectrograma.py --entrada audio.wav --saida cqt.png --representacao cqt

Parâmetros do projeto formal: Mel n_fft 512, 80 bandas, até 8 kHz;
CQT fmin 65,4 Hz, 24 bins/oitava, 166 bins.

A imagem gerada deriva de voz quando a entrada é voz, e é uma
representação potencialmente reidentificável: uso local apenas.
Não publicar nem commitar espectrogramas de voz real (o `.gitignore`
bloqueia `*.png`). Para exemplos na documentação, usar dado
sintético/genérico, nunca voz real.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "src"))

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

from common import (HOP_LENGTH, SR_PADRAO, parametros_cqt,
                    parametros_mel)


def main():
    ap = argparse.ArgumentParser(description="Gerar espectrograma Mel ou CQT.")
    ap.add_argument("--entrada", required=True)
    ap.add_argument("--saida", required=True)
    ap.add_argument("--representacao", default="mel",
                    choices=["mel", "cqt"])
    ap.add_argument("--sr", type=int, default=SR_PADRAO)
    args = ap.parse_args()
    y, sr = librosa.load(args.entrada, sr=args.sr)
    if args.representacao == "mel":
        p = parametros_mel()
        matriz = librosa.feature.melspectrogram(y=y, sr=sr, **p)
        eixo_y = "mel"
    else:
        p = parametros_cqt()
        matriz = np.abs(librosa.cqt(y=y, sr=sr, **p)) ** 2
        eixo_y = "cqt_note"
    matriz_db = librosa.power_to_db(matriz, ref=np.max)
    plt.figure(figsize=(10, 4))
    librosa.display.specshow(matriz_db, sr=sr, hop_length=HOP_LENGTH,
                             x_axis="time", y_axis=eixo_y)
    plt.colorbar(format="%+2.0f dB")
    plt.title("Espectrograma %s" % args.representacao.upper())
    plt.tight_layout()
    plt.savefig(args.saida)
    print("Espectrograma salvo em %s (uso local apenas)" % args.saida)


if __name__ == "__main__":
    main()
