# Exemplos

Os exemplos desta pasta rodam **sem nenhum áudio e sem dado humano**:
usam apenas números sintéticos gerados no próprio script.

- `exemplo_metricas_sinteticas.py`: calcula EER, sensibilidade,
  especificidade e acurácia sobre pontuações inventadas, estima um
  IC 95% por reamostragem de locutores sintéticos e lista os folds
  de validação por locutor do piloto. Só precisa de numpy.

```bash
python exemplos/exemplo_metricas_sinteticas.py
```

Nenhum exemplo desta pasta usa voz real, espectrograma de voz real
ou resultado medido nas vozes do piloto. É assim de propósito: o
repositório é publicado como código apenas, e resultados com
participantes só entram depois da confirmação escrita da
orientadora (ver o README principal).
