"""Teste smoke do piloto Ecos Sintéticos.

Só usa a biblioteca padrão + numpy. Não precisa de áudio real, de
GPU nem de torch/librosa instalados: os testes de dados usam
contagens e pontuações sintéticas/genéricas, nunca voz real.

Rodar: python tests/test_smoke.py  (ou: python -m pytest tests/ -q)
"""

import compileall
import os
import pathlib
import re
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

import common  # noqa: E402
import numpy as np  # noqa: E402

# O que não pode aparecer em nenhum arquivo .py do repositório.
# Os padrões são montados por regex / concatenação de propósito: os
# códigos antigos de participante não são armazenados nem neste
# arquivo de teste, só o padrão que os detecta.
# - "voz" + dois dígitos (+ sufixo de iniciais) : código antigo
# - nome de variável de baseline fixa + valor fixo de desempenho
# - nome de aplicativo de mensagens / sufixo WPP (equivalência falsa)
# - perda e constantes do piloto original, substituídas pelo formal
PADROES_PROIBIDOS_PY = [
    re.compile(r"voz\d{2}"),
    re.compile("BASELINE" + "_WAV"),
    re.compile("64" + r"\.3"),
    re.compile(r"[Ww]hats[Aa]pp"),
    re.compile(r"WPP|_wpp"),
    re.compile(r"CrossEntropyLoss"),
    re.compile(r"N_FFT_PILOTO|JANELA_SEGUNDOS_PILOTO|BITRATE_OPUS_PILOTO"),
]
EXTENSOES_PROIBIDAS = {".wav", ".ogg", ".mp3", ".mp4", ".m4a",
                       ".flac", ".aac", ".pth", ".pt", ".png", ".jpg"}


def test_contar_janelas_dado_sintetico():
    # Contagens genéricas, sem nenhum áudio: 3 s a 16 kHz em janelas de 4 s.
    assert common.contar_janelas(48000, 64000) == 0
    assert common.contar_janelas(128000, 64000) == 2
    assert common.contar_janelas(1000, 64000) == 0


def test_janelas_com_preenchimento():
    # 10,5 s a 16 kHz: 2 janelas completas + resto de 2,5 s com preenchimento.
    n, preenchidas, descartou = common.janelas_com_preenchimento(
        int(10.5 * 16000), 64000)
    assert (n, preenchidas, descartou) == (3, 1, False)
    # 8,5 s: 2 completas + resto de 0,5 s (< 1 s) descartado.
    n, preenchidas, descartou = common.janelas_com_preenchimento(
        int(8.5 * 16000), 64000)
    assert (n, preenchidas, descartou) == (2, 0, True)
    # 8 s exatos: 2 completas, nada a preencher ou descartar.
    assert common.janelas_com_preenchimento(128000, 64000) == (2, 0, False)


def test_parametros_formal_mel_cqt():
    mel = common.parametros_mel()
    assert mel["n_fft"] == 512 and mel["n_mels"] == 80
    assert mel["fmax"] == 8000 and mel["hop_length"] == 160
    assert mel["win_length"] == 400
    cqt = common.parametros_cqt()
    assert cqt["fmin"] == 65.41 and cqt["bins_per_octave"] == 24
    assert cqt["n_bins"] == 166
    fmax = common.fmax_cqt()
    assert 7800 < fmax < 8000, fmax
    assert common.JANELA_SEGUNDOS_FORMAL == 4.0
    assert common.LR_FORMAL == 1e-4
    assert common.WEIGHT_DECAY_FORMAL == 1e-4
    assert common.EPOCAS_MAX_FORMAL == 50
    assert common.PACIENCIA_EARLY_STOPPING == 7
    assert common.BATCH_SIZE_FORMAL == 16
    assert common.SEED_PADRAO == 42


def test_condicoes_compressao_formal():
    assert len(common.CONDICOES_COMPRESSAO) == 6
    assert set(common.CONDICOES_COMPRESSAO) == {
        (c, b) for c in ("opus", "aac")
        for b in ("16k", "32k", "64k")}


def test_comandos_compressao_sao_simulacao():
    cmd = common.montar_comando_opus("entrada.wav", "saida.ogg", "32k")
    assert "libopus" in cmd and "32k" in cmd
    cmd = common.montar_comando_aac("entrada.wav", "saida.m4a", "64k")
    assert "aac" in cmd and "64k" in cmd
    cmd = common.montar_comando_compressao("aac", "e.wav", "s.m4a", "16k")
    assert "aac" in cmd
    try:
        common.montar_comando_compressao("mp3", "e", "s", "16k")
    except ValueError:
        pass
    else:
        raise AssertionError("codec inválido deveria levantar ValueError")


def test_normalizar_amplitude():
    y = np.array([0.0, 2.0, -4.0, 1.0])
    yn = common.normalizar_amplitude(y)
    assert abs(float(np.max(np.abs(yn))) - 0.9) < 1e-9
    assert np.allclose(yn, y * 0.225)
    assert np.allclose(common.normalizar_amplitude(np.zeros(5)),
                       np.zeros(5))


def test_eer_separacao_perfeita_e_sobreposicao():
    eer, _ = common.calcular_eer([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1])
    assert eer == 0.0
    eer, _ = common.calcular_eer([0.1, 0.2, 0.3, 0.4], [0, 1, 0, 1])
    assert eer == 0.5
    eer, limiar = common.calcular_eer([0.1, 0.1, 0.9, 0.9], [0, 0, 1, 1])
    assert eer == 0.0 and 0.1 < limiar <= 0.9
    try:
        common.calcular_eer([0.1, 0.2], [0, 0])
    except ValueError:
        pass
    else:
        raise AssertionError("EER sem as duas classes deveria falhar")


def test_metricas_classificacao():
    m = common.metricas_classificacao([0.1, 0.2, 0.8, 0.9],
                                      [0, 0, 1, 1], 0.5)
    assert (m["tp"], m["tn"], m["fp"], m["fn"]) == (2, 2, 0, 0)
    assert m["sensibilidade"] == 1.0 and m["especificidade"] == 1.0
    assert m["acuracia"] == 1.0


def test_agregar_por_frase():
    medias = dict(common.agregar_por_frase(
        [("f1", 0.2), ("f1", 0.4), ("f2", 0.9)]))
    assert abs(medias["f1"] - 0.3) < 1e-9
    assert medias["f2"] == 0.9


def test_folds_por_locutor():
    folds = common.folds_por_locutor(common.SPEAKERS_PILOTO)
    assert len(folds) == 5
    testes = [f["teste"][0] for f in folds]
    assert sorted(testes) == sorted(common.SPEAKERS_PILOTO)
    for f in folds:
        assert len(f["treino"]) == 3 and len(f["validacao"]) == 1
        assert not (set(f["treino"]) & set(f["validacao"])
                    or set(f["treino"]) & set(f["teste"])
                    or set(f["validacao"]) & set(f["teste"]))


def test_bootstrap_ic_eer_sintetico():
    por_locutor = {}
    for i, loc in enumerate(common.SPEAKERS_PILOTO):
        # 4 reais + 4 sintéticos por locutor, bem separados.
        por_locutor[loc] = ([0.1, 0.2, 0.15, 0.25,
                             0.8, 0.9, 0.85, 0.95],
                            [0, 0, 0, 0, 1, 1, 1, 1])
    lo, hi, n = common.bootstrap_ic_eer(por_locutor, n_repeticoes=100)
    assert n == 100
    assert 0.0 <= lo <= hi <= 1.0
    assert common.bootstrap_ic_eer({"só_um": ([0.1], [0])}) == (None, None, 0)


def test_ids_neutros():
    assert common.id_eh_neutro("speaker_01")
    assert common.id_eh_neutro("speaker_05")
    assert not common.id_eh_neutro("speaker_1")
    assert common.SPEAKERS_TREINO == ["speaker_01", "speaker_02",
                                      "speaker_03", "speaker_04"]
    assert common.SPEAKERS_VALIDACAO == ["speaker_05"]


def test_todos_py_compilam():
    ok = compileall.compile_dir(str(REPO / "src"), quiet=1, force=True)
    ok = compileall.compile_dir(str(REPO / "utils"), quiet=1,
                                force=True) and ok
    ok = compileall.compile_dir(str(REPO / "exemplos"), quiet=1,
                                force=True) and ok
    assert ok


def test_sem_tokens_proibidos_no_codigo():
    for pasta in ("src", "utils", "exemplos"):
        for path in sorted((REPO / pasta).rglob("*.py")):
            texto = path.read_text(encoding="utf-8")
            for padrao in PADROES_PROIBIDOS_PY:
                assert not padrao.search(texto), \
                    "%s corresponde a padrão proibido %r" % (path, padrao.pattern)


def test_todo_script_tem_main_guard():
    for path in sorted(REPO.rglob("*.py")):
        if path.name in ("common.py", "test_smoke.py"):
            continue
        texto = path.read_text(encoding="utf-8")
        assert 'if __name__ == "__main__":' in texto, path


def test_nenhum_arquivo_biometrico_ou_modelo():
    for path in sorted(REPO.rglob("*")):
        if "__pycache__" in path.parts:
            continue
        if path.is_file() and path.suffix.lower() in EXTENSOES_PROIBIDAS:
            raise AssertionError("Arquivo proibido no repositório: %s" % path)


def test_gitignore_cobre_audio_modelo_imagem():
    texto = (REPO / ".gitignore").read_text(encoding="utf-8")
    for padrao in ("*.wav", "*.ogg", "*.mp3", "*.m4a", "*.pth", "*.png",
                   "Dados_brutos/", "dataset_tcc/",
                   "dataset_compressao/", "metricas_*.json",
                   "resultados_*.json"):
        assert padrao in texto, ".gitignore sem %s" % padrao


def test_docs_sem_numero_medido_e_com_avisos():
    for nome in ("README.md", "ALINHAMENTO.md"):
        texto = (REPO / nome).read_text(encoding="utf-8")
        assert "64,3" not in texto and "64.3" not in texto, nome
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    assert "pré-teste" in readme or "pre-teste" in readme
    assert "Não há resultado validado" in readme
    assert "código apenas" in readme
    assert "ecos-sinteticos-piloto" in readme
    assert "TCLE" in readme
    assert "não substitui" in readme  # TCLE não substitui o CEP
    assert "CEP" in readme


def test_exemplo_sintetico_roda():
    resultado = subprocess.run(
        [sys.executable, str(REPO / "exemplos"
                              / "exemplo_metricas_sinteticas.py")],
        capture_output=True, text=True, timeout=60)
    assert resultado.returncode == 0, resultado.stderr
    assert "Nenhum número acima vem de voz real" in resultado.stdout
    assert "EER:" in resultado.stdout


if __name__ == "__main__":
    testes = [(nome, fn) for nome, fn in sorted(list(globals().items()))
              if nome.startswith("test_") and callable(fn)]
    falhas = 0
    for nome, fn in testes:
        try:
            fn()
            print("OK  %s" % nome)
        except Exception as exc:  # noqa: BLE001 - smoke: mostrar e contar
            falhas += 1
            print("FALHOU  %s: %s" % (nome, exc))
    print("%d testes, %d falhas" % (len(testes), falhas))
    raise SystemExit(1 if falhas else 0)
