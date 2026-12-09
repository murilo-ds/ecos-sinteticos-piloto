# Ecos Sintéticos - piloto (pré-teste) de detecção de voz clonada

Pré-teste técnico do TCC "Ecos Sintéticos", de Murilo Pereira
(UEPB, Ciência de Dados, Campus V, João Pessoa), sob orientação de
Regina Alice Rodrigues Araújo Costa. Nome do repositório:
**ecos-sinteticos-piloto**.

Este repositório é publicado como **código apenas**: contém somente
código e documentação. Não contém áudio, voz, clones, espectrogramas
de participantes, dados de participantes, modelo treinado (`.pth`)
nem nenhum número medido nas vozes do piloto.
**Não há resultado validado neste repositório.** O exemplo que roda sem áudio
(`exemplos/exemplo_metricas_sinteticas.py`) usa só números
sintéticos inventados.

## O que este piloto é - e o que não é

- É um pré-teste técnico com **5 vozes**, feito antes da coleta formal.
  Treino: 4 vozes. Validação: 1 voz inédita (ou 5 folds
  leave-one-speaker-out, ver `utils/listar_folds.py`).
- **Não é** o corpus Nordeste-Spoof do projeto formal (40 participantes,
  20 de Recife e 20 de João Pessoa, 20 frases por participante).
- **Não é** o estudo formal: só usa síntese ElevenLabs (o projeto formal
  prevê ElevenLabs Eleven v4 **e** Coqui TTS/XTTS, e este piloto não
  tem dado Coqui); usa espectrogramas Mel **e** CQT, simula compressão
  Opus **e** AAC a 16, 32 e 64 kbps, janelas de 4 s, EER como métrica
  primária, AdamW lr 1e-4 com early stopping. Ver `ALINHAMENTO.md`
  para a comparação completa com o projeto formal.
- A compressão aqui é uma **simulação com codecs via FFmpeg**. Não é
  o fluxo real de nenhum aplicativo de mensagens e não deve ser
  apresentada como equivalente a ele. O projeto formal diz o mesmo:
  a simulação não equivale à reprodução integral do fluxo de
  qualquer aplicativo.
- A métrica primária é a EER (Equal Error Rate), com a classe positiva
  sendo a fala sintética, além de acurácia, sensibilidade,
  especificidade e matriz de confusão. A EER do piloto é por janela:
  os nomes de arquivo do piloto não carregam ID de frase, então a
  agregação por frase do formal (média das janelas da mesma frase)
  não pode ser aplicada aqui.

## Ética e privacidade - ler antes de publicar qualquer resultado

- O estudo formal só começa após parecer final do CEP/UEPB (Comitê
  de Ética em Pesquisa). O pré-projeto já foi submetido ao CEP/UEPB
  para análise e parecer ético, e ainda não há aprovação final.
  Coleta remota não dispensa o CEP: pesquisa com seres humanos não
  fica isenta de avaliação ética só por ser feita à distância.
- Sobre as 5 vozes do piloto, o autor informa que os participantes
  assinaram um TCLE (Termo de Consentimento Livre e Esclarecido)
  para participar desta pesquisa piloto e que ele tem autorização
  para usar essas cinco vozes. O TCLE **não substitui** a aprovação
  do CEP, e o consentimento para participar não é, por si só,
  autorização para publicar resultados. Por isso, este repositório
  publica código apenas, sem nenhum resultado das 5 vozes.
- Duas vias, sem misturar:
  - (a) **Código apenas (este repositório):** não envolve dado de
    participante nem resultado medido neles, então a publicação do
    código como software não depende de autorização do CEP.
  - (b) **Resultados com as 5 vozes:** só entram no repositório ou
    em qualquer divulgação após confirmação escrita da orientadora
    Regina Alice Rodrigues Araújo Costa e, se for o caso, do CEP.
    Em dúvida, a via (b) fica bloqueada.
- Voz permite reidentificação. Por isso, áudios reais e sintéticos,
  clones, perfis de clonagem e representações potencialmente
  reidentificáveis **não são publicados para download livre**.
- Os dados ficam sob responsabilidade da pesquisadora por, no mínimo,
  cinco anos após o término do estudo.
- Os códigos de participante do piloto original pareciam conter iniciais
  e foram substituídos por IDs neutros (`speaker_01` a `speaker_05`).
  Não use nomes, iniciais, cidade ou qualquer identificador no nome
  de arquivos, pastas ou resultados.
- **Não suba áudio nem modelo treinado para este repositório**, mesmo
  que o `.gitignore` deixe passar algum arquivo por engano. Antes de
  publicar qualquer resultado, confirme com a orientadora o que pode
  ser divulgado.

## Pipeline do piloto

1. `src/01_automacao_piloto.py`: converte áudios para WAV 16 kHz mono
   PCM 16 bits, remove silêncio de início e fim por energia
   (aproximação local do VAD do formal), normaliza a amplitude por
   regra fixa (pico 0,9, sem saturação), simula compressão Opus e AAC
   a 16, 32 e 64 kbps (FFmpeg, uma passagem) e gera espectrogramas
   Mel e CQT comparativos.
2. `src/02_preparar_dataset.py`: fatia os áudios em janelas de 4 s
   (trechos curtos com preenchimento uniforme; resíduos menores que
   1 s descartados) e salva espectrogramas Mel e CQT em
   `<saida>/<representacao>/<treino|val>/<real|clonado>/`, com um
   `dataset_info.json` local.
3. `src/03_treinar_IA.py`: fine-tuning (transfer learning) da ResNet-18
   em PyTorch (real vs clonado), saída binária com BCEWithLogitsLoss,
   AdamW lr 1e-4, weight decay 1e-4, lote 16, até 50 épocas, early
   stopping com paciência de 7 épocas na perda de validação. Registra
   EER e acurácia de validação por época em JSON (arquivo local, não
   versionado).
4. `src/04_testar_compressao.py`: avalia o modelo numa condição de
   compressão (codec + bitrate) e mede a EER. A comparação com a
   condição sem compressão só é feita com um JSON de referência
   medido (`--referencia-json`).

Scripts auxiliares em `utils/` (conversão, espectrograma Mel/CQT,
 simulação de compressão, checagem do PyTorch, listagem dos folds
por locutor). Exemplos sintéticos em `exemplos/` (sem áudio).

## Stack

Python 3.10+ · PyTorch · torchvision (ResNet-18) · librosa ·
matplotlib · soundfile · FFmpeg

## Como rodar

```bash
pip install -r requirements.txt
# FFmpeg precisa estar instalado e no PATH
# Exemplo sintético (sem áudio, sem dado humano):
python exemplos/exemplo_metricas_sinteticas.py

# Pipeline com áudio local (nada disto entra no repositório):
python src/01_automacao_piloto.py --entrada Dados_brutos --saida Resultados
python src/02_preparar_dataset.py --origem Resultados --saida dataset_tcc
python src/03_treinar_IA.py --dataset dataset_tcc --representacao mel
python src/04_testar_compressao.py --modelo resnet18_piloto.pth \
    --representacao mel --codec opus --bitrate 16k \
    --arquivo-real Resultados/speaker_05/speaker_05_REAL_OPUS16k.ogg \
    --arquivo-clonado Resultados/speaker_05/speaker_05_CLONADO_OPUS16k.ogg
```

Os áudios de entrada ficam em `Dados_brutos/` (não versionado).
Nomes esperados, com IDs neutros: `speaker_01_real.*` e
`speaker_01_clonado.*` (a extensão de origem é detectada
automaticamente; o piloto original misturava `.mp4`, `.ogg` e `.mp3`).

Use `python <script> --help` para ver todos os parâmetros. Nenhum
script roda só por ser importado: todos têm `if __name__ == "__main__"`.

Para rodar os 5 folds de validação por locutor, ver
`utils/listar_folds.py` e passar os locutores de cada fold para os
passos 2 e 3 com `--treino` e `--val`.

## Testes

```bash
python -m pytest tests/ -q
# ou, sem pytest instalado:
python tests/test_smoke.py
```

O teste smoke não precisa de áudio real nem de GPU: ele verifica
compilação, parâmetros do formal, EER e métricas sobre dados
sintéticos, ausência de identificadores e de valores fixos de
desempenho, e as funções puras de `src/common.py`.

## Licença

MIT (ver `LICENSE`). A licença cobre código e documentação, não dados
de voz nem modelos treinados com voz de participantes. O arquivo é
um rascunho e a confirmação da licença ainda está pendente.

## Autor

Murilo Pereira - João Pessoa, PB - UEPB Ciência de Dados
