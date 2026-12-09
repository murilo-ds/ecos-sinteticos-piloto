"""Funções puras do piloto Ecos Sintéticos (só stdlib + numpy).

Ficam aqui para poderem ser testadas sem áudio, sem GPU e sem
instalar torch/librosa. Nada neste módulo importa áudio nem modelo.

Parâmetros alinhados ao projeto formal
"P_Pesquisa_-_Murilo___1.docx" (seções 8.8 a 8.11):

- Mel: STFT Hann 25 ms (400 amostras a 16 kHz), salto 10 ms,
  n_fft 512, 80 bandas, limite superior 8 kHz.
- CQT: fmin 65,4 Hz (C2), 24 bins por oitava, ~160-166 bins, com
  a frequência máxima abaixo do Nyquist de 8 kHz (166 bins aqui).
- Janelas de 4 s, não sobrepostas; trechos curtos com preenchimento
  uniforme; resíduos inferiores a 1 s podem ser descartados.
- Compressão: Opus e AAC a 16, 32 e 64 kbps (FFmpeg, uma passagem).
- Treino: AdamW lr 1e-4, weight decay 1e-4, lote 16, até 50 épocas,
  early stopping com paciência de 7 épocas na perda de validação.
- Métrica primária: EER (falsa aceitação = aceitar sintético como
  real; falsa rejeição = classificar real como sintético), com a
  classe positiva sendo a fala sintética.
"""

import glob
import os
import random
import re

import numpy as np

# IDs neutros do piloto. Os códigos originais pareciam conter
# iniciais e foram removidos de todo o código.
SPEAKERS_PILOTO = ["speaker_01", "speaker_02", "speaker_03",
                   "speaker_04", "speaker_05"]
SPEAKERS_TREINO = SPEAKERS_PILOTO[:4]
SPEAKERS_VALIDACAO = SPEAKERS_PILOTO[4:]

SR_PADRAO = 16000

# --- Representações (projeto formal, seção 8.9) ---
N_FFT_FORMAL = 512
WIN_LENGTH_FORMAL = 400  # janela Hann de 25 ms a 16 kHz
HOP_LENGTH = 160  # salto de 10 ms a 16 kHz
N_MELS_FORMAL = 80
FMAX_FORMAL = 8000
FMIN_CQT = 65.41  # C2
BINS_POR_OITAVA_CQT = 24
N_BINS_CQT = 166  # maior valor com fmax < 8 kHz (ver teste smoke)

# --- Segmentação (projeto formal, seção 8.8) ---
JANELA_SEGUNDOS_FORMAL = 4.0
RESIDUO_MINIMO_SEGUNDOS = 1.0  # resíduos menores podem ser descartados

# --- Compressão (projeto formal, seção 8.8) ---
CODECS_FORMAL = ("opus", "aac")
BITRATES_KBPS_FORMAL = ("16k", "32k", "64k")
CONDICOES_COMPRESSAO = [(codec, bitrate)
                        for codec in CODECS_FORMAL
                        for bitrate in BITRATES_KBPS_FORMAL]

# --- Treino (projeto formal, seção 8.10) ---
LR_FORMAL = 1e-4
WEIGHT_DECAY_FORMAL = 1e-4
EPOCAS_MAX_FORMAL = 50
PACIENCIA_EARLY_STOPPING = 7
BATCH_SIZE_FORMAL = 16
SEED_PADRAO = 42


def parametros_mel():
    """Parâmetros do espectrograma Mel (formal, seção 8.9)."""
    return {"n_fft": N_FFT_FORMAL, "win_length": WIN_LENGTH_FORMAL,
            "hop_length": HOP_LENGTH, "window": "hann",
            "n_mels": N_MELS_FORMAL, "fmax": FMAX_FORMAL}


def parametros_cqt():
    """Parâmetros da CQT (formal, seção 8.9)."""
    return {"fmin": FMIN_CQT, "bins_per_octave": BINS_POR_OITAVA_CQT,
            "n_bins": N_BINS_CQT, "hop_length": HOP_LENGTH}


def fmax_cqt():
    """Frequência máxima efetiva da CQT configurada (Hz)."""
    return FMIN_CQT * (2.0 ** (N_BINS_CQT / BINS_POR_OITAVA_CQT))


def contar_janelas(n_amostras, amostras_por_janela):
    """Quantas janelas completas cabem num sinal. Resto é descartado."""
    if amostras_por_janela <= 0:
        raise ValueError("amostras_por_janela deve ser positivo")
    return max(0, n_amostras // amostras_por_janela)


def janelas_com_preenchimento(n_amostras, amostras_por_janela, sr=SR_PADRAO,
                              residuo_minimo_s=RESIDUO_MINIMO_SEGUNDOS):
    """Janelas de 4 s com a regra do formal (seção 8.8).

    Retorna (n_janelas, n_preenchidas, descartou_residuo):
    - janelas completas contam normalmente;
    - um resto com pelo menos 1 s vira uma janela com preenchimento
      uniforme (zeros) até completar a janela;
    - um resto menor que 1 s é descartado.
    """
    if amostras_por_janela <= 0:
        raise ValueError("amostras_por_janela deve ser positivo")
    completas = n_amostras // amostras_por_janela
    resto = n_amostras % amostras_por_janela
    if resto == 0:
        return completas, 0, False
    if resto >= int(residuo_minimo_s * sr):
        return completas + 1, 1, False
    return completas, 0, True


def normalizar_amplitude(y, pico_alvo=0.9):
    """Normalização de amplitude por regra fixa, sem saturação.

    Regra: escalar o sinal para que o pico absoluto seja 0,9, sem
    cortar (clip) amostras. Silêncio (pico 0) volta inalterado.
    Estatísticas de corpus, quando existirem, devem ser estimadas
    só nos dados de treinamento (formal, seção 8.8); esta regra
    por arquivo não usa estatísticas do corpus.
    """
    y = np.asarray(y, dtype=float)
    pico = float(np.max(np.abs(y))) if y.size else 0.0
    if pico == 0.0:
        return y
    return y * (pico_alvo / pico)


def montar_comando_opus(entrada, saida, bitrate="16k"):
    """Comando FFmpeg para simular compressão Opus.

    É uma simulação com codec Opus, não o fluxo real de nenhum
    aplicativo de mensagens.
    """
    return ["ffmpeg", "-i", entrada, "-ac", "1", "-c:a", "libopus",
            "-b:a", bitrate, saida, "-y"]


def montar_comando_aac(entrada, saida, bitrate="16k"):
    """Comando FFmpeg para simular compressão AAC.

    Usa o codificador AAC nativo do FFmpeg. O projeto formal pede
    o codificador AAC de melhor qualidade disponível no ambiente
    (libfdk_aac, quando habilitado) ou o registro explícito da
    limitação do codificador nativo, sobretudo a 16 kbps. Se o
    ambiente tiver libfdk_aac, trocar "aac" por "libfdk_aac" aqui
    e registrar a troca antes de treinar.
    """
    return ["ffmpeg", "-i", entrada, "-ac", "1", "-c:a", "aac",
            "-b:a", bitrate, saida, "-y"]


def montar_comando_compressao(codec, entrada, saida, bitrate):
    """Comando FFmpeg para uma condição (codec, bitrate) do formal."""
    if codec == "opus":
        return montar_comando_opus(entrada, saida, bitrate)
    if codec == "aac":
        return montar_comando_aac(entrada, saida, bitrate)
    raise ValueError("codec desconhecido: %s (esperado opus ou aac)"
                     % codec)


def encontrar_audio(pasta, speaker_id, papel):
    """Encontra `<speaker_id>_<papel>.*` numa pasta.

    papel é "real" ou "clonado". A extensão de origem é detectada
    (o piloto original misturava .mp4, .ogg e .mp3). Retorna None
    se não houver arquivo. Mais de um arquivo é erro: ambiguidade
    de origem não pode ser resolvida silenciosamente.
    """
    padrao = os.path.join(pasta, "%s_%s.*" % (speaker_id, papel))
    achados = sorted(p for p in glob.glob(padrao)
                     if os.path.isfile(p))
    if len(achados) > 1:
        raise ValueError("Mais de um arquivo %s/%s: %s"
                         % (speaker_id, papel, achados))
    return achados[0] if achados else None


def id_eh_neutro(speaker_id):
    """True só para IDs no formato speaker_NN."""
    return re.fullmatch(r"speaker_\d{2}", speaker_id) is not None


def folds_por_locutor(locutores, n_folds=5):
    """Divisão por locutor, adaptada do formal para o piloto.

    O formal (seção 8.10) usa validação cruzada em 5 folds
    agrupados por locutor, com ~8 locutores no teste e ~8 na
    validação por rodada, de 40 participantes. O piloto tem 5
    vozes, então cada fold é leave-one-speaker-out: teste com 1
    locutor, validação com 1 locutor diferente, treino com os 3
    restantes. Nenhuma janela, frase ou versão de um locutor
    vaza para outro fold. Não é o protocolo de 40 locutores do
    formal; é a adaptação honesta dele para 5 vozes.
    """
    locutores = list(locutores)
    if n_folds != len(locutores):
        raise ValueError("no piloto, n_folds deve ser igual ao número "
                         "de locutores (%d)" % len(locutores))
    folds = []
    for k in range(n_folds):
        teste = [locutores[k]]
        validacao = [locutores[(k + 1) % n_folds]]
        treino = [s for s in locutores
                  if s not in teste and s not in validacao]
        folds.append({"fold": k + 1, "treino": treino,
                      "validacao": validacao, "teste": teste})
    return folds


def agregar_por_frase(pontuacoes):
    """Agrega pontuações de janelas por frase, por média.

    Entrada: lista de (frase_id, pontuacao). Saída: lista de
    (frase_id, pontuacao_media), ordenada por frase_id.
    É a regra do formal (seção 8.8): no teste, as pontuações das
    janelas da mesma frase são agregadas por média antes do
    cálculo principal das métricas.
    """
    somas = {}
    contagens = {}
    for frase_id, pontuacao in pontuacoes:
        somas[frase_id] = somas.get(frase_id, 0.0) + float(pontuacao)
        contagens[frase_id] = contagens.get(frase_id, 0) + 1
    return [(f, somas[f] / contagens[f]) for f in sorted(somas)]


def calcular_eer(pontuacoes, rotulos):
    """EER a partir de pontuações contínuas (formal, seção 8.11).

    Classe positiva: fala sintética (rótulo 1). Pontuação maior =
    mais provável de ser sintética. Falsa aceitação = aceitar
    sintético como real; falsa rejeição = classificar real como
    sintético. A EER é o ponto em que as duas taxas se igualam,
    por interpolação linear entre limiares vizinhos.

    Retorna (eer, limiar), com eer entre 0 e 1. Levanta
    ValueError se não houver as duas classes.
    """
    pontuacoes = np.asarray(pontuacoes, dtype=float)
    rotulos = np.asarray(rotulos, dtype=int)
    n_pos = int(np.sum(rotulos == 1))
    n_neg = int(np.sum(rotulos == 0))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("EER exige as duas classes (real e sintético)")
    limiares = np.unique(pontuacoes)[::-1]
    # Começo: limiar acima de tudo, nada é aceito como sintético.
    far_anterior, frr_anterior = 1.0, 0.0
    limiar_anterior = float("inf")
    for limiar in limiares:
        pred_pos = pontuacoes >= limiar
        tp = int(np.sum(pred_pos & (rotulos == 1)))
        fp = int(np.sum(pred_pos & (rotulos == 0)))
        fn = n_pos - tp
        far = fn / n_pos  # sintético aceito como real
        frr = fp / n_neg  # real classificado como sintético
        if far <= frr:
            # Interpolação linear entre o ponto anterior e este.
            denom = (frr - far) - (frr_anterior - far_anterior)
            if denom == 0:
                return float((far + frr) / 2.0), float(limiar)
            t = (0.0 - (frr_anterior - far_anterior)) / denom
            eer = far_anterior + t * (far - far_anterior)
            if limiar_anterior == float("inf"):
                # Ponto anterior é o início virtual (limiar infinito):
                # não há como interpolar a partir dele.
                limiar_interp = float(limiar)
            else:
                limiar_interp = limiar_anterior + t * (limiar - limiar_anterior)
            return float(eer), float(limiar_interp)
        far_anterior, frr_anterior = far, frr
        limiar_anterior = float(limiar)
    # Último limiar: tudo é aceito como sintético (far=0, frr=1).
    return float((far_anterior + frr_anterior) / 2.0), float(limiar_anterior)


def metricas_classificacao(pontuacoes, rotulos, limiar):
    """Sensibilidade, especificidade, acurácia e confusão.

    Sintético é a classe positiva. O limiar deve ser definido na
    validação e fixado antes do teste (formal, seção 8.11).
    """
    pontuacoes = np.asarray(pontuacoes, dtype=float)
    rotulos = np.asarray(rotulos, dtype=int)
    pred_pos = pontuacoes >= limiar
    tp = int(np.sum(pred_pos & (rotulos == 1)))
    tn = int(np.sum(~pred_pos & (rotulos == 0)))
    fp = int(np.sum(pred_pos & (rotulos == 0)))
    fn = int(np.sum(~pred_pos & (rotulos == 1)))
    total = max(tp + tn + fp + fn, 1)
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "sensibilidade": tp / max(tp + fn, 1),
            "especificidade": tn / max(tn + fp, 1),
            "acuracia": (tp + tn) / total}


def bootstrap_ic_eer(pontuacoes_por_locutor, n_repeticoes=1000,
                     seed=SEED_PADRAO):
    """IC 95% da EER por reamostragem de locutores (formal, 8.11).

    Entrada: dict locutor -> (pontuacoes, rotulos). Cada reamostragem
    sorteia locutores com reposição, preservando em bloco todas as
    pontuações da pessoa. Retorna (limite_inferior, limite_superior,
    n_repeticoes_validas). Com poucos locutores o intervalo é
    instável: o piloto tem 5 vozes, o formal usa 20 por capital,
    então o IC do piloto não deve ser apresentado como o IC do
    formal. Se nenhuma reamostragem for válida, retorna
    (None, None, 0).
    """
    locutores = list(pontuacoes_por_locutor.keys())
    if len(locutores) < 2:
        return None, None, 0
    rng = random.Random(seed)
    eers = []
    for _ in range(n_repeticoes):
        sorteados = [rng.choice(locutores) for _ in locutores]
        pontuacoes, rotulos = [], []
        for loc in sorteados:
            p, r = pontuacoes_por_locutor[loc]
            pontuacoes.extend(p)
            rotulos.extend(r)
        try:
            eer, _ = calcular_eer(pontuacoes, rotulos)
        except ValueError:
            continue
        eers.append(eer)
    if not eers:
        return None, None, 0
    eers.sort()
    lo = eers[int(0.025 * len(eers))]
    hi = eers[min(int(0.975 * len(eers)), len(eers) - 1)]
    return float(lo), float(hi), len(eers)
