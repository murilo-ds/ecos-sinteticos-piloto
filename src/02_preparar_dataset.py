"""Passo 2 do piloto: fatiar áudios em janelas e gerar espectrogramas.

Alinhei este passo ao meu projeto formal (seções 8.8 e 8.9):

- Janelas de 4 s, não sobrepostas (padrão). Trechos curtos recebem
  preenchimento uniforme; resíduos inferiores a 1 s são descartados
  (regra registrada em `common.janelas_com_preenchimento`).
- Duas representações: Mel (n_fft 512, 80 bandas, até 8 kHz) e CQT
  (fmin 65,4 Hz, 24 bins/oitava, 166 bins), cada uma na sua pasta.
- Matrizes normalizadas e convertidas para 224 x 224 no passo 3;
  aqui as imagens são salvas sem eixos, títulos ou barras de cor,
  para não codificar o rótulo na figura.

Lê os WAV 16 kHz produzidos pelo passo 1 e salva espectrogramas
em `<saida>/<representacao>/<treino|val>/<real|clonado>/`, com um
`dataset_info.json` local registrando representação, janela,
locutores, gerador de síntese e semente.

As imagens geradas derivam de voz real e são representações
potencialmente reidentificáveis: material local, fora do versionamento (o `.gitignore` bloqueia `dataset_*` e `*.png`). Este
repositório é publicado como código apenas.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from common import (JANELA_SEGUNDOS_FORMAL, SEED_PADRAO,
                    SPEAKERS_TREINO, SPEAKERS_VALIDACAO, SR_PADRAO,
                    janelas_com_preenchimento, parametros_cqt,
                    parametros_mel)


def espectro(y, sr, representacao):
    import librosa
    if representacao == "mel":
        p = parametros_mel()
        matriz = librosa.feature.melspectrogram(y=y, sr=sr, **p)
    elif representacao == "cqt":
        p = parametros_cqt()
        matriz = np.abs(librosa.cqt(y=y, sr=sr, **p)) ** 2
    else:
        raise ValueError("representação desconhecida: %s" % representacao)
    return librosa.power_to_db(matriz, ref=np.max)


def processar_audio_e_salvar(caminho_wav, pasta_destino, prefixo,
                             amostras_por_janela, representacao, sr):
    import librosa
    import matplotlib.pyplot as plt

    if not os.path.exists(caminho_wav):
        print("Arquivo nao encontrado: %s" % caminho_wav)
        return 0, 0
    y, sr = librosa.load(caminho_wav, sr=sr)
    n_janelas, n_preenchidas, descartou = janelas_com_preenchimento(
        len(y), amostras_por_janela, sr=sr)
    for i in range(n_janelas):
        inicio = i * amostras_por_janela
        pedaco = y[inicio:inicio + amostras_por_janela]
        if pedaco.size < amostras_por_janela:
            # Janela com preenchimento uniforme (zeros).
            pedaco = np.pad(pedaco, (0, amostras_por_janela - pedaco.size))
        matriz_db = espectro(pedaco, sr, representacao)
        plt.imsave(os.path.join(
            pasta_destino, "%s_fatia_%d.png" % (prefixo, i)),
            matriz_db, cmap="magma", origin="lower")
    if descartou:
        print("Residuo < 1 s descartado: %s" % caminho_wav)
    return n_janelas, n_preenchidas


def main():
    ap = argparse.ArgumentParser(
        description="Piloto Ecos Sintéticos, passo 2: preparar dataset "
                    "de espectrogramas (Mel e CQT, janelas de 4 s).")
    ap.add_argument("--origem", default="Resultados",
                    help="Pasta com a saída do passo 1")
    ap.add_argument("--saida", default="dataset_tcc",
                    help="Pasta do dataset gerado (não versionada)")
    ap.add_argument("--treino", nargs="+", default=SPEAKERS_TREINO,
                    help="IDs neutros de treino")
    ap.add_argument("--val", nargs="+", default=SPEAKERS_VALIDACAO,
                    help="IDs neutros de validação (vozes inéditas)")
    ap.add_argument("--representacao", nargs="+",
                    default=["mel", "cqt"], choices=["mel", "cqt"],
                    help="Representações (formal: mel e cqt)")
    ap.add_argument("--gerador", default="elevenlabs",
                    choices=["elevenlabs", "coqui"],
                    help="Gerador da síntese clonada presente nos "
                         "arquivos de entrada. O piloto só tem "
                         "ElevenLabs; Coqui entra no estudo formal.")
    ap.add_argument("--janela-segundos", type=float,
                    default=JANELA_SEGUNDOS_FORMAL,
                    help="Duração da janela em segundos (formal: 4)")
    ap.add_argument("--sr", type=int, default=SR_PADRAO)
    ap.add_argument("--seed", type=int, default=SEED_PADRAO)
    args = ap.parse_args()
    amostras_por_janela = int(args.janela_segundos * args.sr)
    total = 0
    total_preenchidas = 0
    for representacao in args.representacao:
        for grupo, pessoas in [("treino", args.treino),
                               ("val", args.val)]:
            pasta_real = os.path.join(args.saida, representacao,
                                      grupo, "real")
            pasta_clon = os.path.join(args.saida, representacao,
                                      grupo, "clonado")
            os.makedirs(pasta_real, exist_ok=True)
            os.makedirs(pasta_clon, exist_ok=True)
            for pessoa in pessoas:
                origem = os.path.join(args.origem, pessoa)
                for papel, pasta in (("REAL", pasta_real),
                                     ("CLONADO", pasta_clon)):
                    n, n_preench = processar_audio_e_salvar(
                        os.path.join(origem, "%s_%s_16kHz.wav"
                                    % (pessoa, papel)),
                        pasta, "%s_%s" % (pessoa, papel),
                        amostras_por_janela, representacao, args.sr)
                    total += n
                    total_preenchidas += n_preench
    info = {"representacoes": args.representacao,
            "janela_segundos": args.janela_segundos,
            "gerador_sintese": args.gerador,
            "treino": args.treino, "val": args.val,
            "seed": args.seed, "n_fatias": total,
            "n_fatias_com_preenchimento": total_preenchidas}
    with open(os.path.join(args.saida, "dataset_info.json"), "w",
              encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    print("Dataset gerado em %s/ (%d fatias no total, %d com "
          "preenchimento)" % (args.saida, total, total_preenchidas))


if __name__ == "__main__":
    main()
