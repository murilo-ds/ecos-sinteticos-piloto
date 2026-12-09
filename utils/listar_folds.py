"""Utilitário: listar os 5 folds de validação por locutor do piloto.

Uso: python utils/listar_folds.py
     python utils/listar_folds.py --locutores speaker_01 speaker_02 speaker_03 speaker_04 speaker_05

Não usa nenhum áudio nem dado de voz: só imprime a divisão. O
protocolo formal usa 5 folds agrupados por locutor com ~8 locutores
no teste e ~8 na validação por rodada, de 40 participantes. O piloto
tem 5 vozes, então cada fold é leave-one-speaker-out (teste com 1
locutor, validação com 1 locutor diferente, treino com os 3
restantes). Para rodar um fold, passar os locutores de treino e
validação dele para os passos 2 e 3 com --treino e --val.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "src"))

from common import SPEAKERS_PILOTO, folds_por_locutor


def main():
    ap = argparse.ArgumentParser(
        description="Listar os folds de validação por locutor do piloto.")
    ap.add_argument("--locutores", nargs="+", default=SPEAKERS_PILOTO)
    ap.add_argument("--json", action="store_true",
                    help="Imprimir em JSON em vez de texto")
    args = ap.parse_args()
    folds = folds_por_locutor(args.locutores)
    if args.json:
        print(json.dumps(folds, indent=2, ensure_ascii=False))
        return
    for fold in folds:
        print("Fold %(fold)d: treino=%(treino)s validação=%(validacao)s "
              "teste=%(teste)s" % fold)
        print("  passo 2: --treino %s --val %s" % (
            " ".join(fold["treino"]), " ".join(fold["validacao"])))


if __name__ == "__main__":
    main()
