"""Passo 4 do piloto: avaliar o modelo numa condição de compressão.

Alinhei este passo ao meu projeto formal (seções 8.8 e 8.11):

- Condição de compressão: um codec (Opus ou AAC) e um bitrate
  (16, 32 ou 64 kbps), com o arquivo comprimido gerado no passo 1.
- Representação: Mel ou CQT, janelas de 4 s com a regra de
  preenchimento/descarte do passo 2.
- Métrica primária: EER (classe positiva = sintético), além de
  acurácia, sensibilidade, especificidade e matriz de confusão.
- Comparação com a condição sem compressão só é feita com um JSON
  de referência medido (`--referencia-json`, com
  `eer_sem_compressao`). Sem ele, nenhuma comparação é afirmada.
  No formal, a diferença de EER é calculada dentro de cada fold
  e depois resumida pela média das diferenças dos 5 folds; aqui
  há um único fold de piloto, então a diferença é descritiva.
- O IC 95% por reamostragem de locutores não é estimado neste
  passo: o teste do piloto tem 1 locutor, e o formal usa 20
  locutores por capital. Em `common.bootstrap_ic_eer` e
  ALINHAMENTO.md.

O modelo avaliado (.pth) foi treinado com vozes: é local, fora do
versionamento, e não faz parte do repositório. O JSON de resultado é
local e não versionado (`.gitignore`): nenhum número medido
nas vozes do piloto entra no repositório, que é publicado
como código apenas.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from common import (JANELA_SEGUNDOS_FORMAL, SR_PADRAO, calcular_eer,
                    janelas_com_preenchimento, metricas_classificacao,
                    parametros_cqt, parametros_mel)

AMOSTRAS = int(JANELA_SEGUNDOS_FORMAL * SR_PADRAO)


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


def gerar_fatias(arquivo, destino, prefixo, representacao):
    import librosa
    import matplotlib.pyplot as plt

    if not os.path.exists(arquivo):
        print("Arquivo nao encontrado: %s" % arquivo)
        return 0
    y, sr = librosa.load(arquivo, sr=SR_PADRAO)
    n_janelas, _, _ = janelas_com_preenchimento(len(y), AMOSTRAS, sr=sr)
    for i in range(n_janelas):
        inicio = i * AMOSTRAS
        pedaco = y[inicio:inicio + AMOSTRAS]
        if pedaco.size < AMOSTRAS:
            pedaco = np.pad(pedaco, (0, AMOSTRAS - pedaco.size))
        plt.imsave(os.path.join(
            destino, "%s_fatia_%d.png" % (prefixo, i)),
            espectro(pedaco, sr, representacao),
            cmap="magma", origin="lower")
    return n_janelas


def avaliar(modelo_path, pasta):
    import torch
    import torch.nn as nn
    from torchvision import datasets, models, transforms
    from torch.utils.data import DataLoader

    transformacoes = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    dataset = datasets.ImageFolder(pasta, transform=transformacoes)
    loader = DataLoader(dataset, batch_size=16, shuffle=False)
    idx_clonado = dataset.class_to_idx["clonado"]

    modelo = models.resnet18(weights=None)
    modelo.fc = nn.Linear(modelo.fc.in_features, 1)
    modelo.load_state_dict(torch.load(modelo_path, map_location="cpu",
                                      weights_only=True))
    modelo.eval()

    logits_todos, rotulos_todos = [], []
    with torch.no_grad():
        for imagens, rotulos in loader:
            saidas = modelo(imagens).squeeze(1)
            logits_todos.extend(saidas.tolist())
            rotulos_todos.extend(
                (rotulos == idx_clonado).int().tolist())
    eer, limiar = calcular_eer(logits_todos, rotulos_todos)
    metricas = metricas_classificacao(logits_todos, rotulos_todos,
                                      limiar)
    return {"n": len(dataset), "eer": eer, "limiar_eer": limiar,
            "acuracia_pct": 100 * metricas["acuracia"],
            "sensibilidade": metricas["sensibilidade"],
            "especificidade": metricas["especificidade"],
            "confusao": {k: metricas[k]
                         for k in ("tp", "tn", "fp", "fn")}}


def main():
    ap = argparse.ArgumentParser(
        description="Piloto Ecos Sintéticos, passo 4: avaliar o modelo "
                    "numa condição de compressão (EER).")
    ap.add_argument("--modelo", default="resnet18_piloto.pth",
                    help="Modelo treinado no passo 3 (local)")
    ap.add_argument("--representacao", default="mel",
                    choices=["mel", "cqt"])
    ap.add_argument("--codec", default="opus", choices=["opus", "aac"],
                    help="Codec da condição avaliada")
    ap.add_argument("--bitrate", default="16k",
                    choices=["16k", "32k", "64k"])
    ap.add_argument("--arquivo-real", required=True,
                    help="Arquivo comprimido de voz real (passo 1)")
    ap.add_argument("--arquivo-clonado", required=True,
                    help="Arquivo comprimido de voz clonada (passo 1)")
    ap.add_argument("--saida", default="dataset_compressao/val",
                    help="Pasta das fatias geradas (não versionada)")
    ap.add_argument("--prefixo", default="speaker_val",
                    help="Prefixo neutro das fatias (sem identificadores)")
    ap.add_argument("--resultado", default=None,
                    help="Arquivo JSON com o resultado medido (local, "
                         "fora do versionamento). Padrão: "
                         "resultados_compressao_<codec><bitrate>.json")
    ap.add_argument("--referencia-json", default=None,
                    help="JSON medido com 'eer_sem_compressao' (e "
                         "opcionalmente 'acuracia_sem_compressao_pct'). "
                         "Sem ele, nenhuma comparação é feita.")
    args = ap.parse_args()

    os.makedirs(os.path.join(args.saida, "real"), exist_ok=True)
    os.makedirs(os.path.join(args.saida, "clonado"), exist_ok=True)
    gerar_fatias(args.arquivo_real, os.path.join(args.saida, "real"),
                 "%s_REAL" % args.prefixo, args.representacao)
    gerar_fatias(args.arquivo_clonado,
                 os.path.join(args.saida, "clonado"),
                 "%s_CLONADO" % args.prefixo, args.representacao)

    resultado = avaliar(args.modelo, args.saida)
    resultado.update({"representacao": args.representacao,
                      "codec": args.codec, "bitrate": args.bitrate,
                      "ic95_eer": None,
                      "ic95_eer_motivo":
                          "teste do piloto com 1 locutor; IC por "
                          "reamostragem de locutores exige mais "
                          "locutores (formal: 20 por capital)"})
    print("%s %s (%s): EER %.4f | acuracia %.1f%% (%d fatias)"
          % (args.codec.upper(), args.bitrate, args.representacao,
             resultado["eer"], resultado["acuracia_pct"],
             resultado["n"]))
    if args.referencia_json:
        with open(args.referencia_json, encoding="utf-8") as f:
            ref = json.load(f)
        eer_ref = ref.get("eer_sem_compressao")
        if eer_ref is None:
            print("referencia-json sem 'eer_sem_compressao'; "
                  "comparação não feita.")
        else:
            diferenca = resultado["eer"] - eer_ref
            resultado["eer_sem_compressao_referencia"] = eer_ref
            resultado["diferenca_eer_comprimido_menos_referencia"] = \
                round(diferenca, 4)
            print("Sem compressão (medido): EER %.4f | %s %s: EER "
                  "%.4f | diferença: %+.4f"
                  % (eer_ref, args.codec.upper(), args.bitrate,
                     resultado["eer"], diferenca))
            print("Diferença descritiva de um único fold de piloto; "
                  "o formal resume a média das diferenças dos 5 folds.")
    else:
        print("Sem arquivo de referência medido: nenhuma comparação "
              "com a condição sem compressão é afirmada.")

    caminho_resultado = args.resultado or \
        "resultados_compressao_%s%s.json" % (args.codec, args.bitrate)
    with open(caminho_resultado, "w", encoding="utf-8") as f:
        json.dump(resultado, f, indent=2, ensure_ascii=False)
    print("Resultado medido salvo em %s (arquivo local, fora do "
          "versionamento)" % caminho_resultado)


if __name__ == "__main__":
    main()
