"""Passo 1 do piloto: padronizar áudios e simular compressão.

Alinhei este passo ao meu projeto formal (seções 8.8 e 8.9):

- Decodificação, mono, WAV PCM 16 bits, reamostragem para 16 kHz.
- Remoção de silêncio de início e fim por energia (aproximação
  local do VAD do formal; o VAD do protocolo exige parâmetros
  registrados e revisão de amostra, conforme o README).
- Normalização de amplitude por regra fixa, sem saturação
  (pico 0,9), aplicada do mesmo jeito às duas classes.
- Condições pareadas de compressão com FFmpeg, uma passagem:
  Opus e AAC a 16, 32 e 64 kbps. É simulação com codecs, não o
  fluxo real de nenhum aplicativo de mensagens.
- Espectrogramas Mel (n_fft 512, 80 bandas, até 8 kHz) e CQT
  (fmin 65,4 Hz, 24 bins/oitava, 166 bins) comparativos.

Entrada: pasta com áudios de origem, um par por locutor, com IDs
neutros: `<id>_real.*` e `<id>_clonado.*` (ex.: `speaker_01_real.mp4`).
A extensão de origem é detectada automaticamente.

Saída (local, fora do versionamento): por locutor, WAV 16 kHz real e
clonado, versões com simulação de compressão e espectrogramas
comparativos. Os espectrogramas derivam de voz real e são
representações potencialmente reidentificáveis: material de
trabalho local, fora do versionamento (o `.gitignore`
bloqueia `*.png`). Este repositório é publicado como código
apenas: nenhum áudio, espectrograma ou resultado medido entra
nele.
"""

import argparse
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from common import (CONDICOES_COMPRESSAO, SPEAKERS_PILOTO, SR_PADRAO,
                    encontrar_audio, montar_comando_compressao,
                    normalizar_amplitude, parametros_cqt,
                    parametros_mel)


def remover_silencio_inicio_fim(y, sr, top_db=30):
    """Retira silêncio de início e fim por energia (librosa trim).

    Aproximação local do VAD do projeto formal. O VAD do protocolo
    exige parâmetros registrados e revisão de uma amostra para
    evitar corte de fricativas ou fala de baixa energia; pausas
    internas não são removidas aqui. Se a entrada for só silêncio,
    devolve o sinal original.
    """
    import librosa
    try:
        y_trim, _ = librosa.effects.trim(y, top_db=top_db)
    except Exception:
        return y
    return y_trim if y_trim.size else y


def espectrograma_mel_db(y, sr):
    import librosa
    p = parametros_mel()
    return librosa.power_to_db(
        librosa.feature.melspectrogram(y=y, sr=sr, **p), ref=np.max)


def espectrograma_cqt_db(y, sr):
    import librosa
    p = parametros_cqt()
    cqt = np.abs(librosa.cqt(y=y, sr=sr, **p)) ** 2
    return librosa.power_to_db(cqt, ref=np.max)


def comparar(a, b, titulo_a, titulo_b, saida, sr, eixo_y):
    import librosa.display
    import matplotlib.pyplot as plt
    plt.figure(figsize=(12, 5))
    for i, (m, t) in enumerate([(a, titulo_a), (b, titulo_b)], 1):
        plt.subplot(1, 2, i)
        librosa.display.specshow(m, sr=sr, hop_length=160,
                                 x_axis="time", y_axis=eixo_y)
        plt.colorbar(format="%+2.0f dB")
        plt.title(t)
    plt.tight_layout()
    plt.savefig(saida)
    plt.close()


def comprimir(entrada, saida, codec, bitrate):
    subprocess.run(montar_comando_compressao(codec, entrada, saida,
                                             bitrate),
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                   check=True)


def extensao_comprimida(codec):
    return ".ogg" if codec == "opus" else ".m4a"


def processar_locutor(entrada, saida_base, speaker_id, condicoes):
    import librosa
    import soundfile as sf

    real_orig = encontrar_audio(entrada, speaker_id, "real")
    clon_orig = encontrar_audio(entrada, speaker_id, "clonado")
    if real_orig is None or clon_orig is None:
        print("Arquivos de %s nao encontrados. Pulando." % speaker_id)
        return False
    destino = os.path.join(saida_base, speaker_id)
    os.makedirs(destino, exist_ok=True)
    wav_r = os.path.join(destino, "%s_REAL_16kHz.wav" % speaker_id)
    wav_c = os.path.join(destino, "%s_CLONADO_16kHz.wav" % speaker_id)

    for origem, destino_wav in ((real_orig, wav_r), (clon_orig, wav_c)):
        y, sr = librosa.load(origem, sr=SR_PADRAO)
        y = remover_silencio_inicio_fim(y, sr)
        y = normalizar_amplitude(y)
        sf.write(destino_wav, y, sr, subtype="PCM_16")

    y_r, sr = librosa.load(wav_r, sr=SR_PADRAO)
    y_c, sr = librosa.load(wav_c, sr=SR_PADRAO)

    for codec, bitrate in condicoes:
        ext = extensao_comprimida(codec)
        rotulo = "%s%s" % (codec.upper(), bitrate)
        comp_r = os.path.join(
            destino, "%s_REAL_%s%s" % (speaker_id, rotulo, ext))
        comp_c = os.path.join(
            destino, "%s_CLONADO_%s%s" % (speaker_id, rotulo, ext))
        comprimir(wav_r, comp_r, codec, bitrate)
        comprimir(wav_c, comp_c, codec, bitrate)

    # Comparativos Mel e CQT: real vs clonado, sem compressão, e
    # real sem compressão vs real com Opus 16 kbps (primeira
    # condição de referência). Saída local apenas.
    comparar(espectrograma_mel_db(y_r, sr),
             espectrograma_mel_db(y_c, sr), "Audio Real",
             "Audio Clonado",
             os.path.join(destino, "%s_Comparacao_Mel.png" % speaker_id),
             sr, "mel")
    comparar(espectrograma_cqt_db(y_r, sr),
             espectrograma_cqt_db(y_c, sr), "Audio Real",
             "Audio Clonado",
             os.path.join(destino, "%s_Comparacao_CQT.png" % speaker_id),
             sr, "cqt_note")
    opus16 = os.path.join(destino, "%s_REAL_OPUS16k.ogg" % speaker_id)
    if os.path.exists(opus16):
        y_opus, _ = librosa.load(opus16, sr=SR_PADRAO)
        comparar(espectrograma_mel_db(y_r, sr),
                 espectrograma_mel_db(y_opus, sr), "Real (Original)",
                 "Real (Opus 16 kbps)",
                 os.path.join(destino, "%s_Comparacao_Opus16k.png"
                              % speaker_id),
                 sr, "mel")
    print("%s ok (%d condicoes de compressao)" % (speaker_id,
                                                  len(condicoes)))
    return True


def main():
    ap = argparse.ArgumentParser(
        description="Piloto Ecos Sintéticos, passo 1: padronizar áudio "
                    "e simular compressão Opus e AAC.")
    ap.add_argument("--entrada", default="Dados_brutos",
                    help="Pasta com os áudios de origem (não versionada)")
    ap.add_argument("--saida", default="Resultados",
                    help="Pasta de saída local (não versionada)")
    ap.add_argument("--locutores", nargs="+", default=SPEAKERS_PILOTO,
                    help="IDs neutros, ex.: speaker_01 speaker_02")
    ap.add_argument("--codecs", nargs="+", default=["opus", "aac"],
                    choices=["opus", "aac"],
                    help="Codecs simulados (formal: opus e aac)")
    ap.add_argument("--bitrates", nargs="+",
                    default=["16k", "32k", "64k"],
                    choices=["16k", "32k", "64k"],
                    help="Bitrates simulados (formal: 16, 32 e 64 kbps)")
    args = ap.parse_args()
    condicoes = [(c, b) for c, b in CONDICOES_COMPRESSAO
                 if c in args.codecs and b in args.bitrates]
    for speaker_id in args.locutores:
        processar_locutor(args.entrada, args.saida, speaker_id,
                          condicoes)


if __name__ == "__main__":
    main()
