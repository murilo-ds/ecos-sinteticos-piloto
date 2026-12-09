"""Utilitário: simular compressão Opus ou AAC num áudio via FFmpeg.

Uso: python utils/simular_compressao.py --entrada a.wav --saida a.ogg --codec opus --bitrate 16k
     python utils/simular_compressao.py --entrada a.wav --saida a.m4a --codec aac --bitrate 32k

Condições do projeto formal: Opus e AAC a 16, 32 e 64 kbps, uma
passagem. É uma simulação com codecs, não o fluxo real de nenhum
aplicativo de mensagens. Para AAC, o formal pede o codificador de
melhor qualidade disponível (libfdk_aac, quando habilitado) ou o
registro explícito da limitação do codificador nativo; aqui usa-se
o codificador nativo do FFmpeg (ver `common.montar_comando_aac`).
"""

import argparse
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "src"))

from common import montar_comando_compressao


def main():
    ap = argparse.ArgumentParser(
        description="Simular compressão Opus ou AAC (FFmpeg).")
    ap.add_argument("--entrada", required=True)
    ap.add_argument("--saida", required=True)
    ap.add_argument("--codec", default="opus", choices=["opus", "aac"])
    ap.add_argument("--bitrate", default="16k",
                    choices=["16k", "32k", "64k"])
    args = ap.parse_args()
    subprocess.run(montar_comando_compressao(
        args.codec, args.entrada, args.saida, args.bitrate),
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("Simulação %s %s: %s -> %s"
          % (args.codec.upper(), args.bitrate, args.entrada, args.saida))


if __name__ == "__main__":
    main()
