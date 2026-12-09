"""Exemplo que roda sem nenhum áudio e sem dado humano.

Gera pontuações sintéticas (números inventados, sem nenhuma voz),
calcula EER, sensibilidade, especificidade e acurácia, estima um
IC 95% por reamostragem de locutores sintéticos e lista os folds
de validação por locutor do piloto. Serve para mostrar como as
métricas do projeto formal funcionam sem expor nenhum resultado
medido nas vozes do piloto.

Uso: python exemplos/exemplo_metricas_sinteticas.py
Só precisa de numpy. Não lê nem escreve nenhum arquivo de áudio.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "src"))

import numpy as np

from common import (SPEAKERS_PILOTO, bootstrap_ic_eer, calcular_eer,
                    folds_por_locutor, janelas_com_preenchimento,
                    metricas_classificacao)


def main():
    rng = np.random.default_rng(42)
    # Pontuações sintéticas: real ~ N(0, 1), sintético ~ N(2, 1).
    # Maior pontuação = mais provável de ser sintético.
    n_por_classe = 40
    pontuacoes = np.concatenate([
        rng.normal(0.0, 1.0, n_por_classe),
        rng.normal(2.0, 1.0, n_por_classe)])
    rotulos = np.array([0] * n_por_classe + [1] * n_por_classe)

    eer, limiar = calcular_eer(pontuacoes, rotulos)
    metricas = metricas_classificacao(pontuacoes, rotulos, limiar)
    print("Exemplo sintético (40 reais + 40 sintéticos inventados):")
    print("  EER: %.4f (limiar %.3f)" % (eer, limiar))
    print("  Acurácia: %.1f%% | sensibilidade: %.3f | especificidade: %.3f"
          % (100 * metricas["acuracia"], metricas["sensibilidade"],
             metricas["especificidade"]))
    print("  Confusão: TP=%d TN=%d FP=%d FN=%d"
          % (metricas["tp"], metricas["tn"], metricas["fp"],
             metricas["fn"]))

    # IC 95% por reamostragem de locutores sintéticos.
    por_locutor = {}
    for i, locutor in enumerate(SPEAKERS_PILOTO):
        p = pontuacoes[i * 16:(i + 1) * 16]
        r = rotulos[i * 16:(i + 1) * 16]
        por_locutor[locutor] = (p.tolist(), r.tolist())
    lo, hi, n_validas = bootstrap_ic_eer(por_locutor, n_repeticoes=200)
    print("  IC 95%% da EER (reamostragem de locutores sintéticos, "
          "%d válidas): [%.4f, %.4f]" % (n_validas, lo, hi))

    # Janelas de 4 s num sinal sintético de 10,5 s a 16 kHz.
    n_janelas, n_preenchidas, descartou = janelas_com_preenchimento(
        int(10.5 * 16000), 4 * 16000)
    print("  Sinal de 10,5 s em janelas de 4 s: %d janelas, %d com "
          "preenchimento, resíduo descartado: %s"
          % (n_janelas, n_preenchidas, descartou))

    print("\nFolds de validação por locutor do piloto:")
    for fold in folds_por_locutor(SPEAKERS_PILOTO):
        print("  Fold %(fold)d: treino=%(treino)s validação="
              "%(validacao)s teste=%(teste)s" % fold)
    print("\nNenhum número acima vem de voz real: tudo é sintético.")


if __name__ == "__main__":
    main()
