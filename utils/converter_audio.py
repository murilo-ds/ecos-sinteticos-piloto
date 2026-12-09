"""Utilitário: converter um áudio para WAV 16 kHz mono.

Uso: python utils/converter_audio.py --entrada audio.mp3 --saida audio.wav
     python utils/converter_audio.py --entrada a.mp3 --saida a.wav --normalizar

Com --normalizar, aplica a normalização de amplitude por regra fixa
(pico 0,9, sem saturação), a mesma do passo 1. Nenhum arquivo é fixo
no código. O arquivo de saída é local e fica fora do versionamento
quando deriva de voz real.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "src"))

import librosa
import soundfile as sf

from common import SR_PADRAO, normalizar_amplitude


def main():
    ap = argparse.ArgumentParser(description="Converter áudio para WAV 16 kHz.")
    ap.add_argument("--entrada", required=True)
    ap.add_argument("--saida", required=True)
    ap.add_argument("--sr", type=int, default=SR_PADRAO)
    ap.add_argument("--normalizar", action="store_true",
                    help="Normalizar amplitude (pico 0,9, sem saturação)")
    args = ap.parse_args()
    y, sr = librosa.load(args.entrada, sr=args.sr)
    if args.normalizar:
        y = normalizar_amplitude(y)
    sf.write(args.saida, y, sr, subtype="PCM_16")
    print("Convertido: %s -> %s" % (args.entrada, args.saida))


if __name__ == "__main__":
    main()
