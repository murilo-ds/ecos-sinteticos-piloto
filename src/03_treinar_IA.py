"""Passo 3 do piloto: fine-tuning da ResNet-18 (real vs clonado).

Alinhei este passo ao meu projeto formal (seção 8.10):

- ResNet-18 pré-treinada no ImageNet, camada final substituída
  por uma saída binária (1 logit).
- Perda BCEWithLogitsLoss, classe positiva = fala sintética.
- AdamW lr 1e-4, weight decay 1e-4, lote 16, até 50 épocas,
  early stopping com paciência de 7 épocas na perda de validação.
- Seed registrada (padrão 42); versões e configurações efetivas
  ficam no JSON de métricas.
- Métrica primária: EER na validação, além de acurácia,
  sensibilidade e especificidade. A EER aqui é por janela: os
  nomes de arquivo do piloto não carregam ID de frase, então a
  agregação por frase do formal (média das janelas da mesma
  frase) não pode ser aplicada neste piloto; conforme ALINHAMENTO.md.

Neste piloto, o conjunto de validação serve tanto para o early
stopping quanto para a escolha do limiar. No formal, validação
(~8 locutores) e teste (~8 locutores) são conjuntos separados,
e o limiar é fixado na validação antes do teste. A EER de
validação deste piloto não equivale à EER de teste.

Toda execução registra métricas em JSON (--metricas). O arquivo
de métricas é local e não versionado (`.gitignore`): nenhum
número medido nas vozes do piloto entra no repositório, que é
publicado como código apenas. O modelo salvo (.pth) foi treinado
com vozes: é local, fora do versionamento, e não faz parte do
repositório.
"""

import argparse
import copy
import json
import os
import random
import time

import numpy as np

from common import (BATCH_SIZE_FORMAL, EPOCAS_MAX_FORMAL, LR_FORMAL,
                    PACIENCIA_EARLY_STOPPING, SEED_PADRAO,
                    WEIGHT_DECAY_FORMAL, calcular_eer,
                    metricas_classificacao)


def fixar_seed(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def avaliar(modelo, loader, dispositivo, idx_clonado):
    import torch
    import torch.nn as nn
    modelo.eval()
    perda_total = 0.0
    n_total = 0
    logits_todos, rotulos_todos = [], []
    criterio = nn.BCEWithLogitsLoss()
    with torch.no_grad():
        for imagens, rotulos in loader:
            imagens = imagens.to(dispositivo)
            alvo = (rotulos == idx_clonado).float().to(dispositivo)
            saidas = modelo(imagens).squeeze(1)
            perda_total += criterio(saidas, alvo).item() * len(imagens)
            n_total += len(imagens)
            logits_todos.extend(saidas.cpu().tolist())
            rotulos_todos.extend(alvo.cpu().tolist())
    eer, limiar_eer = calcular_eer(logits_todos, rotulos_todos)
    metricas = metricas_classificacao(logits_todos, rotulos_todos,
                                      limiar_eer)
    return {"perda": perda_total / max(n_total, 1),
            "eer": eer, "limiar_eer": limiar_eer,
            "acuracia_pct": 100 * metricas["acuracia"],
            "sensibilidade": metricas["sensibilidade"],
            "especificidade": metricas["especificidade"],
            "confusao": {k: metricas[k]
                         for k in ("tp", "tn", "fp", "fn")},
            "n": n_total}


def main():
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torchvision import datasets, models, transforms
    from torch.utils.data import DataLoader

    ap = argparse.ArgumentParser(
        description="Piloto Ecos Sintéticos, passo 3: treinar ResNet-18 "
                    "(BCE, AdamW, early stopping).")
    ap.add_argument("--dataset", default="dataset_tcc",
                    help="Pasta com treino/ e val/ (passo 2)")
    ap.add_argument("--representacao", default="mel",
                    choices=["mel", "cqt"],
                    help="Representação usada (formal: mel e cqt, "
                         "com as mesmas partições)")
    ap.add_argument("--saida-modelo", default="resnet18_piloto.pth",
                    help="Arquivo do modelo (local, fora do "
                         "versionamento)")
    ap.add_argument("--metricas", default="metricas_treino.json",
                    help="Arquivo JSON com as métricas medidas (local, "
                         "fora do versionamento)")
    ap.add_argument("--epocas-max", type=int, default=EPOCAS_MAX_FORMAL)
    ap.add_argument("--paciencia", type=int,
                    default=PACIENCIA_EARLY_STOPPING,
                    help="Paciência do early stopping, em épocas")
    ap.add_argument("--lr", type=float, default=LR_FORMAL)
    ap.add_argument("--weight-decay", type=float,
                    default=WEIGHT_DECAY_FORMAL)
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE_FORMAL)
    ap.add_argument("--seed", type=int, default=SEED_PADRAO)
    args = ap.parse_args()

    fixar_seed(args.seed)

    transformacoes = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    base = os.path.join(args.dataset, args.representacao)
    dataset_treino = datasets.ImageFolder(
        os.path.join(base, "treino"), transform=transformacoes)
    dataset_val = datasets.ImageFolder(
        os.path.join(base, "val"), transform=transformacoes)
    loader_treino = DataLoader(dataset_treino, batch_size=args.batch_size,
                               shuffle=True)
    loader_val = DataLoader(dataset_val, batch_size=args.batch_size,
                            shuffle=False)
    idx_clonado = dataset_treino.class_to_idx["clonado"]
    print(len(dataset_treino), len(dataset_val),
          dataset_treino.class_to_idx,
          "(classe positiva: clonado/sintético)")

    modelo = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    modelo.fc = nn.Linear(modelo.fc.in_features, 1)
    dispositivo = torch.device("cuda" if torch.cuda.is_available()
                               else "cpu")
    modelo = modelo.to(dispositivo)

    criterio = nn.BCEWithLogitsLoss()
    otimizador = optim.AdamW(modelo.parameters(), lr=args.lr,
                             weight_decay=args.weight_decay)

    historico = []
    melhor_perda_val = float("inf")
    melhor_estado = None
    melhor_epoca = 0
    epocas_sem_melhora = 0
    for epoca in range(args.epocas_max):
        t0 = time.time()
        modelo.train()
        perda_treino = 0.0
        for imagens, rotulos in loader_treino:
            imagens = imagens.to(dispositivo)
            alvo = (rotulos == idx_clonado).float().to(dispositivo)
            otimizador.zero_grad()
            saidas = modelo(imagens).squeeze(1)
            perda = criterio(saidas, alvo)
            perda.backward()
            otimizador.step()
            perda_treino += perda.item() * len(imagens)
        perda_treino /= max(len(dataset_treino), 1)
        resultado_val = avaliar(modelo, loader_val, dispositivo,
                                idx_clonado)
        historico.append({"epoca": epoca + 1,
                          "perda_treino": round(perda_treino, 4),
                          "perda_val": round(resultado_val["perda"], 4),
                          "eer_val": round(resultado_val["eer"], 4),
                          "acuracia_val_pct":
                              round(resultado_val["acuracia_pct"], 1),
                          "duracao_s": round(time.time() - t0, 1)})
        print("Epoca %d/%d (%.1fs) | perda treino %.4f | perda val "
              "%.4f | EER val %.4f | acuracia val %.1f%%"
              % (epoca + 1, args.epocas_max, time.time() - t0,
                 perda_treino, resultado_val["perda"],
                 resultado_val["eer"], resultado_val["acuracia_pct"]))
        if resultado_val["perda"] < melhor_perda_val - 1e-6:
            melhor_perda_val = resultado_val["perda"]
            melhor_estado = copy.deepcopy(modelo.state_dict())
            melhor_epoca = epoca + 1
            epocas_sem_melhora = 0
        else:
            epocas_sem_melhora += 1
            if epocas_sem_melhora >= args.paciencia:
                print("Early stopping: %d epocas sem melhora na "
                      "perda de validacao." % args.paciencia)
                break

    if melhor_estado is not None:
        modelo.load_state_dict(melhor_estado)
    torch.save(modelo.state_dict(), args.saida_modelo)
    resultado_final = avaliar(modelo, loader_val, dispositivo,
                              idx_clonado)
    metricas = {"representacao": args.representacao,
                "n_treino": len(dataset_treino),
                "n_val": len(dataset_val),
                "classes": dataset_treino.class_to_idx,
                "classe_positiva": "clonado (sintético)",
                "epocas_max": args.epocas_max,
                "epocas_executadas": len(historico),
                "melhor_epoca": melhor_epoca,
                "paciencia_early_stopping": args.paciencia,
                "lr": args.lr, "weight_decay": args.weight_decay,
                "batch_size": args.batch_size, "seed": args.seed,
                "eer_val_melhor_modelo": round(resultado_final["eer"], 4),
                "acuracia_val_melhor_modelo_pct":
                    round(resultado_final["acuracia_pct"], 1),
                "historico": historico}
    with open(args.metricas, "w", encoding="utf-8") as f:
        json.dump(metricas, f, indent=2, ensure_ascii=False)
    print("Modelo salvo em %s; metricas em %s (arquivo local, fora "
          "do versionamento)" % (args.saida_modelo, args.metricas))


if __name__ == "__main__":
    main()
