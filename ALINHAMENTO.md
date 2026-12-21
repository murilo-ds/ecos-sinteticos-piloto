# Ecos Sintéticos - piloto e projeto formal

Comparo ponto a ponto meu pré-teste piloto, que está neste
repositório, com meu projeto formal "Ecos Sintéticos: Análise
Espectral Forense de Deepfakes de Áudio e a Robustez em Variantes
Prosódicas Regionais", que submeti ao CEP/UEPB.

Para o projeto formal, sigo o documento do projeto, resumo e seções
6 e 8.1 a 8.12. Para o piloto, sigo os 14 arquivos com que comecei
este trabalho: README, requirements, .gitignore, CURRICULO.md, 4
scripts em `src/` e 6 em `utils/`. Nenhum áudio, modelo ou arquivo
de resultados faz parte desse material, então não afirmo aqui
contagens de amostras nem durações do piloto.

## Tabela

| Aspecto | Projeto formal | Piloto (original) | Piloto (este repositório) |
|---|---|---|---|
| Natureza | Pesquisa piloto, exploratória, com 40 participantes | Pré-teste técnico com 5 vozes, antes da coleta formal | Idem; deixo isso explícito no README |
| Amostra | 40 participantes: 20 Recife + 20 João Pessoa, 10 mulheres e 10 homens por capital (autodeclaração), adultos nativos que viveram predominantemente na capital até os 15 anos | 5 vozes, sem registro de cidade, gênero, idade ou critério de inclusão nos arquivos; nomes de arquivo com sufixo de estado e códigos que parecem iniciais | 5 vozes, IDs neutros `speaker_01` a `speaker_05`; sem cidade, gênero ou iniciais nos arquivos. Continua divergente por ser piloto: não é o corpus de 40 |
| Material lido | Exatamente 20 frases curtas por participante, ~3 min, smartphone | Não registrado nos arquivos: número de frases e duração desconhecidos | Não registrado nos arquivos do piloto. |
| Síntese | ElevenLabs Eleven v4 **e** Coqui TTS/XTTS, zero-shot, sem treinar gerador individual do zero; 2 versões sintéticas por frase válida | Só ElevenLabs (arquivos com sufixo de IA; README original citava só ElevenLabs) | Só ElevenLabs; limitação declarada. O código aceita `--gerador coqui` no passo 2 para o estudo formal, mas não há dado Coqui no piloto |
| Representação | Mel **e** CQT; Mel: STFT Hann 25 ms (400 amostras), salto 10 ms, n_fft 512, 80 bandas, até 8 kHz; CQT: fmin 65,4 Hz, 24 bins/oitava, ~160-166 bins | Só Mel; n_fft 400 (não 512), bandas Mel no padrão do librosa (não 80); sem CQT | Mel **e** CQT com os parâmetros do formal (Mel n_fft 512, 80 bandas, até 8 kHz; CQT fmin 65,4 Hz, 24 bins/oitava, 166 bins). Alinhado |
| Janelas | 4 s, não sobrepostas, agregação por média das janelas da mesma frase; VAD e normalização de amplitude com regra fixa | 2 s, sem agregação por frase, sem VAD, sem normalização documentada | 4 s (padrão), com preenchimento uniforme de trechos curtos e descarte de resíduos menores que 1 s. Alinhado. Agregação por frase implementada em `common.agregar_por_frase`, mas não aplicável ao piloto: os nomes de arquivo não carregam ID de frase, então a EER do piloto é por janela (limitação declarada) |
| VAD e normalização | VAD para retirar silêncios de início e fim, com parâmetros registrados e revisão de amostra; normalização de amplitude com regra fixa, sem saturação; estatísticas de corpus só do treino | Nenhum dos dois | Remoção de silêncio por energia (`librosa.effects.trim`, top_db=30) e normalização por pico fixo (0,9, sem saturação), aplicadas do mesmo jeito às duas classes. É uma aproximação local, não o VAD do protocolo: os parâmetros e a revisão de amostra do formal continuam pendentes |
| Compressão | Opus e AAC a 16, 32 e 64 kbps, FFmpeg, uma passagem; **não** equivale ao fluxo real de aplicativo; referência chamada "sem degradação adicional"; Ogg é contêiner, não codec | Só Opus a 16 kbps, chamado pelo nome de um aplicativo de mensagens no README, nos nomes de arquivo e nos scripts | Opus **e** AAC a 16, 32 e 64 kbps (6 condições), FFmpeg, uma passagem. Alinhado. Nomes de aplicativo removidos do código. Ressalva: o AAC usa o codificador nativo do FFmpeg; o formal pede libfdk_aac quando habilitado, ou o registro explícito da limitação do codificador nativo |
| Arquitetura/treino | ResNet-18 pré-treinada ImageNet, saída binária, BCEWithLogitsLoss, AdamW lr 1e-4, weight decay 1e-4, lote 16, até 50 épocas, early stopping (paciência 7 na perda de validação); baselines LFCC+GMM/SVM e ResNet sem pré-treino; seed registrada | ResNet-18 pré-treinada, CrossEntropyLoss (2 saídas), Adam lr 0,001, 5 épocas fixas, sem early stopping, sem baselines, sem seed | BCEWithLogitsLoss (1 logit, classe positiva = sintético), AdamW lr 1e-4, weight decay 1e-4, lote 16, até 50 épocas, early stopping com paciência 7, seed 42. Alinhado. Baselines LFCC+GMM/SVM e ResNet sem pré-treino **não** implementados (fora do escopo do piloto) |
| Validação | Validação cruzada 5 folds agrupados por locutor (~8 no teste e ~8 na validação por rodada, de 40; resto treino); todas as janelas/frases/versões de um locutor no mesmo fold | Hold-out único: treino 4 vozes, validação 1 voz inédita (a 5a voz) | Validação por locutor implementada como 5 folds leave-one-speaker-out (`common.folds_por_locutor`, `utils/listar_folds.py`): teste 1, validação 1, treino 3 por fold. É a adaptação do protocolo de 5 folds para 5 vozes, não o protocolo de 40 locutores. O passo 3 continua sendo uma execução por partição (treino/val passados por argumento) |
| Métrica primária | Diferença de EER entre áudio sem degradação adicional e áudio comprimido, por fold; IC 95% por reamostragem de locutores (1.000 reamostragens, seed registrada); sensibilidade, especificidade e acurácia como secundárias; limiar definido na validação e fixado antes do teste | Acurácia simples; valor fixo no código, sem arquivo de resultados, sem EER, sem IC, sem matriz de confusão, sem contagem de amostras | EER como métrica primária (implementada em `common.calcular_eer`), com sensibilidade, especificidade, acurácia e confusão. Valor fixo removido: tudo é medido e registrado em JSON local a cada execução. O passo 4 compara com a referência só com JSON medido e registra a diferença de EER. Limitação: neste piloto o conjunto de validação serve ao mesmo tempo para early stopping e para o limiar; no formal, validação e teste são separados |
| IC 95% | Reamostragem de locutores sobre pontuações fora da amostra reunidas por grupo regional (20 locutores por capital), 1.000 reamostragens, seed registrada | Não existia | Função `common.bootstrap_ic_eer` implementada e testada com dados sintéticos. **Não** é estimada no passo 4: o teste do piloto tem 1 locutor, e com 5 vozes o intervalo seria instável. O campo `ic95_eer` do JSON de resultado fica nulo, com o motivo registrado |
| Avaliação cruzada/externa | Treino numa capital e teste na outra; teste fora do domínio na base pública FakeBrAccent | Não existia | Não implementada: o piloto não registra cidade por voz e não tem base externa. Divergência documentada. |
| Ética/CEP | Só começa após aprovação final do CEP/UEPB e autorizações institucionais; recrutamento só após o parecer do CEP (previsão jan-mar/2027); testes técnicos prévios só com material que não pertença a participantes, com origem e autorização compatíveis | Não há, nos 14 arquivos, registro de aprovação do CEP, de consentimento, nem da origem/autorização das 5 vozes | Os participantes do piloto assinaram TCLE e tenho autorização para usar as 5 vozes; já submeti o pré-projeto ao CEP/UEPB e aguardo parecer (registro de 09/12/2026). O TCLE não substitui a aprovação do CEP e a coleta remota não dispensa o CEP. Publicação em duas vias (abaixo) |
| Privacidade | Áudios e clones não publicados para download livre; voz permite reidentificação; dados sob responsabilidade da orientadora por no mínimo 5 anos; compartilhamento público limitado a métodos, código e resultados não identificáveis | `.gitignore` já excluía `Dados_brutos/`, `*.wav`, `*.ogg`, `*.mp3`, `*.pth` e pastas de dataset; mas os códigos de voz pareciam iniciais e o `CURRICULO.md` sugeria subir espectrogramas para `docs/` | Ampliei o `.gitignore` (áudio, modelos, datasets, resultados, espectrogramas, chaves); uso IDs neutros; não incluí o `CURRICULO.md`; não publico espectrogramas nem nenhum número medido nas vozes |
| Reprodutibilidade | Registro de versões, seeds e configurações efetivas | requirements sem versão; scripts sem `main` guard rodando na importação; caminhos e nomes fixos; sem testes; sem contagem de amostras | requirements com versões mínimas; `main` guard e `argparse` em todos os scripts; seed registrada; `dataset_info.json` local; teste smoke sem áudio real; exemplo sintético que roda |

## O que alinhei ao projeto formal

- Mel **e** CQT com os parâmetros exatos do formal (n_fft 512, 80 bandas,
  até 8 kHz; CQT fmin 65,4 Hz, 24 bins/oitava, 166 bins).
- Opus **e** AAC a 16, 32 e 64 kbps (6 condições), FFmpeg, uma passagem.
- Janelas de 4 s, com preenchimento uniforme e descarte de resíduos
  menores que 1 s.
- BCEWithLogitsLoss, AdamW lr 1e-4, weight decay 1e-4, lote 16, até
  50 épocas, early stopping com paciência de 7 épocas.
- EER como métrica primária, com sensibilidade, especificidade,
  acurácia e matriz de confusão, sem valor fixo de desempenho.
- Validação por locutor em 5 folds (leave-one-speaker-out, adaptado
  para 5 vozes) e função de IC 95% por reamostragem de locutores.
- Normalização de amplitude por regra fixa e remoção de silêncio de
  início e fim (aproximação local do VAD).
- Exemplo sintético que roda sem áudio nem dado humano
  (`exemplos/exemplo_metricas_sinteticas.py`).

## O que continua divergente e porquê

1. **Amostra de 5 vozes, não 40.** É piloto, não o corpus
   Nordeste-Spoof. Não consigo alinhar isso sem coletar o estudo formal.
2. **Só ElevenLabs, sem Coqui.** Não há dado Coqui no piloto; inventar
   dado sintético seria fabricar resultado. O código aceita o gerador
   Coqui como parâmetro para o formal.
3. **EER por janela, não por frase.** Os arquivos do piloto não
   carregam ID de frase. A agregação por frase existe no código, mas
   só poderá ser usada quando as frases forem identificadas.
4. **Validação usada para early stopping e para o limiar.** No formal
   há conjuntos separados de validação e teste. No piloto, com 5
   vozes, separar os dois esvaziaria o treino.
5. **Sem baselines LFCC+GMM/SVM e sem ResNet sem pré-treino.** Fora do
   escopo do piloto; ficam para o estudo formal.
6. **Sem avaliação cruzada entre capitais e sem FakeBrAccent.** O
   piloto não registra cidade por voz e não tem base externa.
7. **VAD aproximado por energia, sem revisão de amostra registrada.**
   O VAD do protocolo exige parâmetros registrados e revisão.
8. **AAC com codificador nativo do FFmpeg.** O formal prefere
   libfdk_aac quando habilitado; registro a limitação no código.
9. **IC 95% implementado, mas não reportado no piloto.** Com 1 locutor
   no teste e 5 vozes no total, o intervalo seria instável.

## O que fica fora por privacidade

Minha regra: nenhum dado biométrico e nada pessoal das vozes vai
para o GitHub; só publico código, métodos e resultados não
identificáveis. O teste em `tests/test_smoke.py` confere isso:

- **Áudio:** nenhum arquivo `.wav`, `.ogg`, `.mp3`, `.mp4`, `.m4a`,
  `.flac` ou `.aac` no repositório; os áudios ficam em
  `Dados_brutos/`, fora do versionamento.
- **Clones e modelos treinados:** nenhum `.pth`/`.pt`/`.onnx`; o
  modelo do passo 3 é local e não versionado.
- **Espectrogramas de voz real:** nenhuma imagem `.png`/`.jpg` no
  repositório. Os scripts geram espectrogramas só localmente e o
  `.gitignore` bloqueia `*.png`/`*.jpg`. O `CURRICULO.md` original,
  que sugeria subir espectrogramas para `docs/`, não incluí.
- **Nomes, iniciais e códigos identificadores:** os códigos de
  participante do piloto original, que pareciam conter iniciais e
  traziam sufixo de estado, tirei de código, documentação e nomes de
  arquivo e substituí por `speaker_01` a `speaker_05`. Nenhum nome
  de participante, e-mail, telefone ou metadado pessoal consta no
  repositório; só constam meu nome e o da orientadora, já públicos
  no projeto formal.
- **Números medidos nas 5 vozes:** nenhum. Não publico acurácia, EER,
  matriz de confusão ou contagem de amostras das vozes do piloto em
  nenhum arquivo do repositório. Os scripts medem esses valores
  localmente a cada execução e os salvam em JSONs bloqueados pelo
  `.gitignore` (`metricas_*.json`, `resultados_*.json`). O único
  exemplo com números é sintético e está marcado como tal.
- **Exemplos dependentes de voz real:** nenhum. O teste smoke usa
  só contagens e pontuações sintéticas/genéricas, sem áudio.

Localmente, fora do GitHub, os scripts processam voz real quando
aponto `--entrada` para a pasta local. Isso é o objeto do piloto,
não dado publicado. A guarda é o `.gitignore`, o aviso no README e
o teste smoke. Este repositório tem só código e documentação.

## Duas vias de publicação (sem misturar)

- **(a) Código apenas (este repositório):** não envolve dado de
  participante nem resultado medido neles, então a publicação do
  código como software não depende de autorização do CEP. É a via
  deste repositório.
- **(b) Resultados com as 5 vozes:** acurácia, EER, espectrogramas
  ou qualquer número derivado das vozes do piloto só entram no
  repositório ou em qualquer divulgação após confirmação escrita
  da orientadora Regina Alice Rodrigues Araújo Costa e, se for o
  caso, do CEP. Os participantes assinaram TCLE e tenho
  autorização para usar as 5 vozes; o TCLE não substitui a
  aprovação do CEP, e a coleta remota não dispensa o CEP. Em
  dúvida, deixo a via (b) bloqueada.

## Itens em aberto

1. **Confirmação escrita da orientadora.** Necessária para a via (b). A via (a) não depende dela.
2. **Licença MIT.** Escolhi a MIT em 09/12/2026, para código e documentação apenas, não dados de voz.
3. **IDs neutros.** `speaker_01` a `speaker_05` substituem os códigos originais. Ainda não verifiquei se meus materiais externos, pastas locais e anotações, ainda usam os códigos antigos.
4. **Divergências restantes** (lista acima, itens 1 a 9): ainda não decidi entre manter o piloto como está ou continuar aproximando-o do formal, por exemplo implementando os baselines.
5. **Publicação da via (a).** Publiquei em 09/12/2026 o repositório público murilo-ds/ecos-sinteticos-piloto, código apenas, 18 arquivos, sem dados de participantes.
