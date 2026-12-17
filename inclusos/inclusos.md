# Detecção de terceiros molares inclusos em radiografias panorâmicas com YOLO

**Primeiro marco do projeto "Sistema para diagnóstico odontológico em radiografias panorâmicas"**
Notebook: `dentes_inclusos.ipynb` (Kaggle, GPU Tesla T4)

> **Aviso:** este é um protótipo experimental de pesquisa. O sistema indica achados radiográficos suspeitos para revisão do cirurgião-dentista. Não estabelece diagnóstico clínico.

---

## 1. Resumo

Treinamos um detector YOLO11n para localizar dentes inclusos/impactados em radiografias panorâmicas, a partir da base pública DENTEX. Avaliamos o modelo em um **conjunto de teste reservado de 250 radiografias** (221 dentes inclusos) que não participou do treino nem da escolha do limiar de confiança.

| Resultado no teste (limiar 0,10 escolhido na validação) | Valor | IC 95% |
|---|---|---|
| Precisão | 0,877 | 0,822 a 0,924 |
| Recall (sensibilidade) | 0,869 | 0,810 a 0,924 |
| F1 | 0,873 | 0,829 a 0,909 |
| mAP50 (Ultralytics) | 0,881 | — |
| mAP50-95 (Ultralytics) | 0,555 | — |

Principais achados:

- O modelo **generaliza**: houve uma queda pequena entre validação (mAP50 0,925) e teste (0,881).
- A **confiança do modelo é informativa**: a precisão sobe de 0,60 (confiança 0,10 a 0,30) para 0,93 (confiança ≥ 0,50), o que sustenta uma saída em dois níveis ("provável" e "possível, revisar").
- Todos os 221 dentes inclusos do teste são **terceiros molares** (18, 28, 38 e 48). O modelo deve ser descrito como detector de **terceiros molares inclusos**, e não de dentes impactados em geral.
- Os terceiros molares **superiores são perdidos com mais frequência** (19%) que os inferiores (8%).
- Dos 27 falsos positivos, 25 estão em locais **sem rótulo próximo**. Pela inspeção visual, parte pode ser dente incluso real não anotado na base. **Isso ainda precisa de confirmação por especialista.**

---

## 2. Objetivo e escopo

**Objetivo do projeto:** desenvolver um sistema em Python que analise radiografias panorâmicas, identifique estruturas, detecte e classifique alterações e gere um relatório preliminar para o cirurgião-dentista.

**Escopo deste marco:** uma única classe, **dentes inclusos/impactados** (item 2 do documento de parâmetros de rotulagem do Label Studio). Foi escolhida por ser a categoria prioritária nº 1 e a mais simples de detectar: tem contorno nítido, é grande e costuma ter o melhor desempenho na literatura.

**Fora do escopo desta etapa:** cárie, lesão periapical, perda óssea, reabsorções, numeração FDI, classificação (EfficientNet/ResNet), relatório automático e interface.

---

## 3. Dados

### 3.1 Base utilizada

**DENTEX** (MICCAI 2023), acessada por uma cópia no Kaggle: `sameer6556/dentex`. A base traz quadrante, numeração FDI e quatro diagnósticos: *Impacted*, *Caries*, *Periapical Lesion* e *Deep Caries*.

Estrutura encontrada no Kaggle (`dentex_needed/`):

| Pasta | Conteúdo | Formato do rótulo | Uso |
|---|---|---|---|
| `training_data/quadrant-enumeration-disease/` | JSON de treino com diagnóstico | COCO (`categories_3`) | treino/validação |
| `validation_triple.json` | JSON adicional com diagnóstico | COCO (`categories_3`) | treino/validação |
| `training_data/quadrant_enumeration/` | JSON sem diagnóstico | COCO | ignorado (sem categorias) |
| `disease/input` + `disease/label` | 250 imagens + 250 JSONs | LabelMe (polígonos) | **teste reservado** |

### 3.2 Composição

| Conjunto | Imagens | Com dente incluso | Sem (negativas) | Caixas |
|---|---|---|---|---|
| Treino + validação (combinados) | 755 | 270 | 485 | 644 |
| Treino (85%) | 642 | — | — | — |
| Validação (15%) | 113 | 44 | 69 | 117 |
| **Teste reservado** | 250 | 91 | 159 | 221 |

### 3.3 Dentes inclusos no teste, por número FDI

| Dente | Quantidade |
|---|---|
| 38 | 64 |
| 48 | 55 |
| 18 | 51 |
| 28 | 51 |
| **Total** | **221** |

Os rótulos de teste estão em turco, no padrão `código-nome-FDI` (ex.: `6-gömülü-38`). A classe de interesse é `gömülü` (incluso/impactado). Outras classes presentes no teste: `çürük` (cárie, 747), `küretaj` (265), `kanal` (canal, 161), `saglam` (hígido, 91), `lezyon` (lesão, 75), `çekim` (extração, 29), `kırık` (fratura, 11).

### 3.4 Licença

A página oficial da DENTEX no Hugging Face indica **CC-BY-NC-SA 4.0** (uso não comercial). Cópias no Kaggle ou no Roboflow podem ter outra licença declarada e devem ser verificadas.

---

## 4. O que foi feito, passo a passo

1. **Ambiente:** instalação do Ultralytics; verificação da GPU (Tesla T4).
2. **Exploração do dataset:** árvore de pastas, extensões e JSONs, para identificar o formato.
3. **Conversão para YOLO (somente `Impacted`):**
   - leitura dos JSONs COCO com `categories_3`;
   - seleção da categoria pelo **nome** (contém "impact"), e não pelo número;
   - conversão de `bbox [x, y, w, h]` em pixels para o formato YOLO normalizado (`0 xc yc w h`);
   - imagens sem dente incluso mantidas como **exemplos negativos**;
   - divisão aleatória **85% treino / 15% validação**, com semente 42.
4. **Checagem visual** das caixas sobre radiografias de treino.
5. **Treinamento** do YOLO11n.
6. **Avaliação na validação** (mAP, precisão, recall).
7. **Inspeção visual** de predições na validação.
8. **Conversão do teste reservado:** polígonos LabelMe convertidos em caixas (menor retângulo que envolve o polígono); classe identificada pelo nome `gömülü`.
9. **Avaliação no teste reservado** (Ultralytics e contagem própria de acertos e erros com IoU ≥ 0,5).
10. **Escolha do limiar de confiança na validação** e aplicação ao teste.
11. **Intervalos de confiança** por bootstrap (por imagem).
12. **Análise de erros:** classificação de FP e FN, galerias de recortes, taxa de perda por dente FDI, concentração por imagem e precisão por faixa de confiança.
13. **Planilha de revisão** para especialista (`revisao_especialista.csv`, 56 casos).

---

## 5. Modelo e treinamento

| Item | Valor |
|---|---|
| Arquitetura | YOLO11n (pré-treinado, `yolo11n.pt`), 2,6 M parâmetros, 6,4 GFLOPs |
| Biblioteca | Ultralytics 8.4.239, PyTorch 2.11 (CUDA 13.0), Python 3.13 |
| Hardware | Tesla T4 (14,9 GB) |
| Resolução de entrada | 1024 px |
| Épocas | máximo 80, `patience=20` |
| Batch | 8 |
| Otimizador | `auto` (selecionou AdamW, lr 0,002) |
| Semente | 42 |
| Aumento de dados | padrão do Ultralytics (mosaic 1,0; flip horizontal 0,5; HSV; escala 0,5; translação 0,1) |
| Duração | 64 épocas em 0,514 h |

**Parada antecipada:** o treino parou na época 64; o melhor modelo (`best.pt`) foi o da época 44.

---

## 6. Protocolo de avaliação

- **Conjunto de teste reservado:** as 250 imagens de `disease/` não entraram no treino, na validação nem na escolha do limiar.
- **Escolha do limiar:** feita **somente na validação** (maior F1); depois aplicada ao teste. Isso evita ajustar o limiar ao conjunto de teste.
- **Critério de acerto:** uma predição é acerto (TP) se IoU ≥ 0,5 com uma caixa de rótulo ainda não pareada; caso contrário é falso positivo (FP). Rótulos sem predição são falsos negativos (FN).
- **Métricas:** precisão, recall (sensibilidade), F1, mAP50 e mAP50-95.
- **Incerteza:** bootstrap com 2000 reamostragens **por imagem** (IC 95%).
- **Observação:** as métricas que o Ultralytics imprime para o teste (P 0,904, R 0,842) usam o ponto de melhor F1 do próprio conjunto avaliado e por isso são levemente otimistas. Os números de referência deste relatório são os da contagem própria no limiar fixado na validação.

---

## 7. Resultados

### 7.1 Validação (113 imagens, 117 dentes)

| Métrica | Valor |
|---|---|
| mAP50 | 0,925 |
| mAP50-95 | 0,615 |
| Precisão | 0,875 |
| Recall | 0,932 |

### 7.2 Teste reservado (250 imagens, 221 dentes), saída do Ultralytics

| Métrica | Valor |
|---|---|
| mAP50 | 0,881 |
| mAP50-95 | 0,555 |
| Precisão | 0,904 |
| Recall | 0,842 |
| F1 | 0,872 |

A queda de mAP50 entre validação e teste (0,925 → 0,881) indica que a validação era levemente otimista, mas o modelo generaliza.

### 7.3 Varredura do limiar de confiança

**Validação**

| Limiar | TP | FP | FN | Precisão | Recall | F1 |
|---|---|---|---|---|---|---|
| 0,05 | 108 | 26 | 9 | 0,806 | 0,923 | 0,861 |
| 0,07 | 108 | 22 | 9 | 0,831 | 0,923 | 0,874 |
| **0,10** | 108 | 17 | 9 | 0,864 | 0,923 | 0,893 |
| 0,12 | 108 | 16 | 9 | 0,871 | 0,923 | 0,896 |
| 0,15 | 105 | 15 | 12 | 0,875 | 0,897 | 0,886 |
| 0,20 | 103 | 15 | 14 | 0,873 | 0,880 | 0,877 |
| 0,25 | 103 | 15 | 14 | 0,873 | 0,880 | 0,877 |
| 0,30 | 99 | 12 | 18 | 0,892 | 0,846 | 0,868 |
| 0,35 | 97 | 12 | 20 | 0,890 | 0,829 | 0,858 |
| 0,40 | 96 | 11 | 21 | 0,897 | 0,821 | 0,857 |
| 0,50 | 90 | 10 | 27 | 0,900 | 0,769 | 0,829 |

O F1 forma um platô entre 0,10 e 0,12 (diferença de 1 FP, ou seja, ruído). Mantivemos **0,10**, que foi o escolhido antes de observar o teste.

**Teste**

| Limiar | TP | FP | FN | Precisão | Recall | F1 |
|---|---|---|---|---|---|---|
| **0,10** | 192 | 27 | 29 | 0,877 | 0,869 | 0,873 |
| 0,15 | 188 | 25 | 33 | 0,883 | 0,851 | 0,866 |
| 0,20 | 186 | 20 | 35 | 0,903 | 0,842 | 0,871 |
| 0,25 | 182 | 19 | 39 | 0,905 | 0,824 | 0,863 |
| 0,30 | 177 | 17 | 44 | 0,912 | 0,801 | 0,853 |
| 0,35 | 177 | 16 | 44 | 0,917 | 0,801 | 0,855 |
| 0,40 | 173 | 13 | 48 | 0,930 | 0,783 | 0,850 |
| 0,50 | 153 | 12 | 68 | 0,927 | 0,692 | 0,793 |

No teste, o F1 varia pouco (0,85 a 0,87) entre 0,10 e 0,40: o limiar controla principalmente o equilíbrio entre alarmes falsos e dentes perdidos. O limiar inicial arbitrário de 0,35 deixava passar 44 dentes; o limiar 0,10 reduziu para 29 ao custo de 11 falsos positivos a mais.

### 7.4 Resultado final e incerteza (teste, limiar 0,10)

| Métrica | Estimativa | IC 95% (bootstrap por imagem) |
|---|---|---|
| Precisão | 0,877 | 0,822 a 0,924 |
| Recall | 0,869 | 0,810 a 0,924 |
| F1 | 0,873 | 0,829 a 0,909 |

Com 221 dentes no teste, a incerteza é de aproximadamente ±4 pontos. Diferenças menores que isso entre configurações, medidas só neste teste, não são distinguíveis de ruído.

### 7.5 Precisão por faixa de confiança (teste, limiar 0,10)

| Faixa | Detecções | Acertos (TP) | Falsos (FP) | Precisão | IC 95% (Wilson) |
|---|---|---|---|---|---|
| 0,10 a 0,30 | 25 | 15 | 10 | 0,600 | 0,41 a 0,77 |
| 0,30 a 0,50 | 29 | 24 | 5 | 0,828 | 0,66 a 0,92 |
| 0,50 a 1,00 | 165 | 153 | 12 | 0,927 | 0,88 a 0,96 |

**Saída em dois níveis (proposta):**

- **Provável (confiança ≥ 0,50):** 165 alertas, 153 corretos. Captura 69% de todos os dentes inclusos (153 de 221) com precisão de 93%.
- **Possível, revisar (0,10 a 0,50):** 54 alertas, 39 corretos. Eleva o recall total para 87% (192 de 221), ao custo de revisar 54 alertas em 250 radiografias.

As faixas foram definidas de forma descritiva; para uso formal, os cortes devem ser fixados na validação.

---

## 8. Análise de erros (teste, limiar 0,10)

### 8.1 Tipos de erro

**Falsos negativos (29)**

| Tipo | Quantidade |
|---|---|
| Não detectado (nenhuma predição com IoU ≥ 0,1) | 23 |
| Detectado, mas com confiança abaixo do limiar* | 5 |
| Caixa deslocada (IoU entre 0,1 e 0,5) | 1 |

\* Pode incluir casos em que a predição pertence a um dente vizinho.

**Falsos positivos (27)**

| Tipo | Quantidade |
|---|---|
| Sem rótulo próximo (dente não anotado ou erro do modelo) | 25 |
| Sobreposto a um rótulo (localização ruim) | 2 |

O gargalo é a **detecção**, e não a precisão da localização: 23 dos 29 dentes perdidos não foram vistos pelo modelo.

### 8.2 Perdas por dente (FDI)

| Dente | Total | Perdidos | Taxa de perda | IC 95% (Wilson) |
|---|---|---|---|---|
| 38 | 64 | 6 | 9% | 4 a 19% |
| 48 | 55 | 4 | 7% | 3 a 17% |
| 18 | 51 | 8 | 16% | 8 a 28% |
| 28 | 51 | 11 | 22% | 13 a 35% |
| **Superiores (18 + 28)** | 102 | 19 | **19%** | 12 a 27% |
| **Inferiores (38 + 48)** | 119 | 10 | **8%** | 5 a 15% |

A diferença superior/inferior é estatisticamente sugestiva (teste exato de Fisher, p ≈ 0,03), mas foi uma análise **exploratória**, feita após observar os dados. Dentro de uma mesma radiografia (test_140 e test_142), o modelo detecta os inferiores e perde os superiores. A causa não foi estabelecida: a sobreposição com o seio maxilar e o menor contraste são hipóteses plausíveis, mas não testadas.

### 8.3 Concentração dos erros

- 43 das 250 imagens (17%) têm algum erro.
- As 5 imagens com mais erros concentram 14 dos 56 erros (25%) — concentração moderada; os erros estão majoritariamente dispersos.
- Casos notáveis: **test_133** (4 FN: os quatro terceiros molares, de aspecto ereto) e **test_159** (3 FP e nenhuma caixa de referência: o modelo marcou três terceiros molares inclinados que a base não anotou).

### 8.4 Inspeção visual (leitura não clínica)

- Os falsos positivos de alta confiança (0,59 a 0,74) parecem, em sua maioria, terceiros molares inclinados **sem rótulo na base**. Se um especialista confirmar, a precisão real é maior que a medida.
- Os falsos positivos de baixa confiança (0,17 a 0,34) parecem terceiros molares inferiores eretos e erupcionados, isto é, erros reais do modelo.
- Alguns falsos negativos são terceiros molares de aspecto relativamente ereto, rotulados como inclusos. Isso sugere **inconsistência de critério de rotulagem** na base: a mesma aparência aparece como "incluso" em uns casos e "não anotado" em outros.

> Essas observações são do desenvolvedor do modelo, e não de um especialista. A planilha `revisao_especialista.csv` (27 FP + 29 FN = 56 casos) foi gerada para revisão por um cirurgião-dentista.

---

## 9. Limitações

1. **Escopo restrito a terceiros molares:** todos os 221 dentes inclusos do teste são 18, 28, 38 ou 48. Não há avaliação de caninos, pré-molares ou outros dentes inclusos.
2. **Uma única base de origem (DENTEX):** não há validação externa em outras clínicas ou aparelhos.
3. **Rótulos possivelmente incompletos ou inconsistentes**, ainda sem revisão por especialista. Isso afeta tanto o treino quanto as métricas.
4. **Divisão treino/validação aleatória, sem ID de paciente** (a base não o fornece). O teste reservado é separado, mas a origem das imagens em relação aos pacientes do treino é desconhecida.
5. **Teste de tamanho moderado** (221 dentes): ICs de cerca de ±4 pontos.
6. **Conversão de polígonos em caixas** nos rótulos de teste: a caixa de um polígono é maior que o dente quando ele é inclinado, o que pode afetar o IoU.
7. **Resultados por faixa de confiança e por dente são exploratórios** e, no caso da faixa baixa (25 detecções), têm incerteza grande.
8. **Não há avaliação por imagem** (presença/ausência de dente incluso), portanto ainda faltam especificidade, AUC-ROC e matriz de confusão por imagem, previstas no plano.
9. **Uso comercial restrito** pela licença da base (CC-BY-NC-SA 4.0, a confirmar na cópia usada).

---

## 10. Conclusão

O detector YOLO11n alcança, em um teste reservado, precisão 0,88 e recall 0,87 para terceiros molares inclusos, com intervalos de confiança de cerca de ±4 pontos. A confiança do modelo discrimina bem os acertos dos erros, o que permite uma saída em dois níveis adequada a um sistema de apoio à decisão. Os erros restantes têm componente relevante de possível inconsistência de rotulagem na base, o que deve ser verificado por especialista antes de se concluir que o desempenho está limitado pelo modelo.

O marco pode ser considerado **concluído como protótipo experimental**, com as limitações da seção 9 declaradas.

---

## 11. Próximos passos

**Para fechar este marco**
- Salvar `best.pt`, as listas de imagens de treino, validação e teste, o `revisao_especialista.csv` e as versões das bibliotecas (o armazenamento do Kaggle é temporário).
- Enviar a planilha de 56 casos a um dentista e recalcular precisão e recall com o parecer.

**Melhorias do detector (experimento curto, sempre no mesmo teste)**
- `yolo11s` ou `yolo11m`, resolução `imgsz=1280` e realce de contraste (CLAHE no OpenCV), comparando a **taxa de perda por dente**, e não só o F1.

**Validade científica**
- Validação externa em outra base (por exemplo, PanoraDent ou MOPG-7) e, se possível, em imagens de clínica (com aprovação de comitê de ética e conformidade com a LGPD).
- Métricas por imagem (especificidade, AUC-ROC, matriz de confusão).

**Evolução do sistema**
- Adicionar as classes **cárie** e **lesão periapical** ao mesmo fluxo.
- **Numeração FDI** (os rótulos já trazem o número do dente).
- Classificação de angulação e profundidade (exige anotação nova por especialista).
- Relatório automático e interface (Streamlit).

---

## 12. Reprodutibilidade

- Semente 42 (divisão e treino).
- Divisão treino/validação: 85/15 aleatória sobre 755 imagens.
- Ultralytics 8.4.239, PyTorch 2.11 (CUDA 13.0), Python 3.13, Tesla T4.
- Limiar escolhido na validação: 0,10.
- Critério de acerto: IoU ≥ 0,5.
- Bootstrap: 2000 reamostragens por imagem, semente 42.

---

## 13. Referências

- Hamamci, I. E. et al. *DENTEX: An Abnormal Tooth Detection with Dental Enumeration and Diagnosis Benchmark for Panoramic X-rays.* arXiv:2305.19112 — https://arxiv.org/abs/2305.19112
- Base DENTEX no Hugging Face: `ibrahimhamamci/DENTEX`.
- Estudo de detecção de achados dentários com YOLOv8 no DENTEX (relata F1 ≈ 0,90 para dentes impactados): https://revistas.ucr.ac.cr/index.php/rOdontos/article/view/6911/18377
- Estudo em *BMC Oral Health* (relata F1 ≈ 0,90 e AUC ≈ 0,996 para dentes impactados): https://link.springer.com/10.1186/s12903-024-04129-5
- PanoraDent (Mendeley Data): https://data.mendeley.com/datasets/2w8ppb94s4
- MOPG-7 (Mendeley Data): https://data.mendeley.com/datasets/r43v452t29/4

*Os valores da literatura foram obtidos com divisões de dados diferentes das deste trabalho; a comparação serve apenas como ordem de grandeza.*
