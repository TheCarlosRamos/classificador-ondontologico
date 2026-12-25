# Relatório técnico: detecção de cárie em radiografias panorâmicas (YOLO11s + DENTEX)

Notebooks de origem: `carie_yolo_dentex.ipynb` (v1) e `carie_yolo_dentex_v2.ipynb` (v2, resultados em `dentes-carie-resultado.ipynb`) · Kaggle, GPU Tesla T4 · Segundo marco do projeto de sistema de IA para apoio ao diagnóstico odontológico · 25/12/2026

> **Aviso:** protótipo experimental de pesquisa. O sistema indica achados radiográficos suspeitos para revisão do cirurgião-dentista e não estabelece diagnóstico clínico.

## 1. Resumo

Treinamos detectores YOLO11s para localizar cáries em radiografias panorâmicas da base pública DENTEX, em duas versões: a v1 juntou `Caries` e `Deep Caries` em uma classe; a v2 manteve as duas classes separadas. As duas foram avaliadas em um **teste reservado de 250 radiografias (747 cáries rotuladas como `çürük`)**, que não participou do treino nem da escolha do limiar de confiança.

| Resultado principal no teste (v2, classe `carie` contra `çürük`, limiar 0,35 escolhido na validação) | Valor | IC 95% |
| --- | --- | --- |
| Precisão | 0,526 | 0,483 a 0,569 |
| Recall (sensibilidade) | 0,490 | 0,450 a 0,529 |
| F1 | 0,507 | 0,473 a 0,540 |
| AP50 (cálculo próprio) | 0,495 | n/d |

Principais achados:

- **O desempenho é moderado e a v2 não melhorou de forma significativa a v1** (F1 0,507 contra 0,487; os intervalos se sobrepõem). O detector ainda não serve para triagem.
- **Os rótulos de teste seguem outra definição que os de treino.** O treino diagnostica (`Caries`, `Deep Caries`); o teste parece rotular por tratamento (`çürük`, `kanal`, `çekim`...). A “cárie profunda” prevista pelo modelo cai principalmente sobre caixas `kanal` (46%) e `çekim` (12%).
- Separar as classes **eliminou o gap entre validação e teste** (AP50 de 0,497 e 0,495); na v1 o mAP50 caía de 0,65 para 0,44.
- Mesmo contando `kanal` e `çekim` como alvo (análise exploratória), o F1 chega a no máximo 0,57. O limite parece estar nos rótulos e na ambiguidade da tarefa, e não no treino.
- As caixas da DENTEX cobrem o **dente inteiro** e o modelo “vê” a maioria das cáries com pouca confiança: 76% dos falsos negativos têm uma previsão abaixo do limiar.

## 2. Objetivo e escopo

**Objetivo do projeto:** sistema em Python que analise radiografias panorâmicas, detecte e classifique alterações e gere um relatório preliminar para o cirurgião-dentista.

**Escopo deste marco:** detecção de cárie, a categoria prioritária nº 4 do plano, após o marco de dentes inclusos (F1 0,87). Os itens 10a a 10c do documento de rotulagem do Label Studio (imagem sugestiva de cárie, compatível com cárie e cárie com envolvimento pulpar) são o equivalente conceitual.

**Fora do escopo:** lesão periapical, perda óssea, numeração FDI, classificação por recorte (EfficientNet/ResNet), relatório automático e interface.

## 3. Dados

### 3.1 Base utilizada

**DENTEX** (MICCAI 2023), acessada por uma cópia no Kaggle (`sameer6556/dentex`). Licença oficial: **CC-BY-NC-SA 4.0** (uso não comercial); a licença da cópia do Kaggle deve ser conferida.

- **Treino e validação:** 755 radiografias (JSONs COCO com `categories_3`: *Impacted*, *Caries*, *Periapical Lesion*, *Deep Caries*).
- **Teste reservado:** 250 radiografias em `disease/input`, com rótulos LabelMe (polígonos) em `disease/label`.

### 3.2 Composição do treino (755 imagens)

| Categoria | Anotações | Por imagem |
| --- | --- | --- |
| Caries | 2290 | 3,03 |
| Deep Caries | 610 | 0,81 |
| Impacted | 644 | 0,85 |
| Periapical Lesion | 167 | 0,22 |

Na v2, 694 imagens têm alguma classe-alvo e 61 são negativas. A largura mediana das caixas de `carie` na escala de treino (1280 px) é de **74 px**, isto é, o tamanho de um dente (P10 47 px, P90 116 px).

| Conjunto | Imagens |
| --- | --- |
| Treino (85%) | 642 |
| Validação (15%) | 113 (93 com `carie`, 54 com `carie_profunda`, 14 negativas; 448 caixas) |
| **Teste reservado** | 250 (226 com `çürük`) |

### 3.3 Rótulos de teste (em turco, padrão `código-nome-FDI`)

| Classe do teste | Significado provável | Caixas | Por imagem |
| --- | --- | --- | --- |
| `çürük` | cárie | 747 | 2,99 |
| `küretaj` | curetagem (não identificada com certeza) | 265 | 1,06 |
| `gömülü` | incluso/impactado | 221 | 0,88 |
| `kanal` | tratamento de canal | 161 | 0,64 |
| `saglam` | hígido | 91 | 0,36 |
| `lezyon` | lesão | 75 | 0,30 |
| `çekim` | extração | 29 | 0,12 |
| `kırık` | fratura | 11 | 0,04 |

A classe principal de avaliação é `çürük`. A densidade de `çürük` por imagem (2,99) é muito próxima à de `Caries` no treino (3,03), o primeiro indício de que `çürük` corresponde só a `Caries`.

## 4. Metodologia

### 4.1 Mudanças da v1 para a v2

| Aspecto | v1 | v2 |
| --- | --- | --- |
| Classes | `Caries` + `Deep Caries` em uma classe | `carie` e `carie_profunda` separadas |
| Avaliação principal | uma classe contra `çürük` | classe `carie` contra `çürük` |
| Mapeamento treino → teste | não havia | sobreposição e cobertura por classe |
| AP50 | só do Ultralytics | cálculo próprio, igual em validação e teste |
| Planilha de revisão | 878 casos | enxuta (175 casos) |
| Artefatos | não salvos | pesos, split, configuração, versões |

### 4.2 Passos do notebook v2

1. Instalação do Ultralytics e verificação da GPU.
2. Configuração (`MODE`, modelo, resolução) e contagem de categorias do treino.
3. Leitura dos rótulos de teste (todas as classes) e comparação de densidades com o treino.
4. Conversão COCO para YOLO por categoria, com imagens sem classe-alvo como negativas e divisão 85/15 (semente 42).
5. Checagem visual das anotações (Figura 1).
6. Treinamento do YOLO11s.
7. Avaliação na validação (Ultralytics, por classe).
8. Predições com confiança ≥ 0,05 na validação e no teste.
9. Limiar escolhido na validação (maior F1 da classe `carie`) e resultado no teste, com IC por bootstrap.
10. Análise de sensibilidade (exploratória).
11. Mapeamento empírico treino → teste.
12. Análise de erros (tipo, faixa de confiança, tipo de dente, tamanho da caixa) e galerias.
13. Planilha de revisão por especialista e salvamento dos artefatos.
14. Função de inferência com saída em dois níveis.

![Figura 1: anotações de treino com caixas de dente inteiro](images/image-8d874fdc7fbfe7a8.png)

**Figura 1.** Checagem das anotações de treino: as caixas cobrem o dente inteiro e se sobrepõem às dos dentes vizinhos (vermelho = `carie`, laranja = `carie_profunda`). A tarefa equivale a perguntar “este dente tem cárie?”.

## 5. Modelo e treinamento (v2)

| Item | Valor |
| --- | --- |
| Arquitetura | YOLO11s pré-treinado, 9,4 M parâmetros, 21,4 GFLOPs |
| Biblioteca | Ultralytics 8.4.250, PyTorch 2.11 (CUDA 13.0), Python 3.13 |
| Hardware | Tesla T4 (14,9 GB) |
| Resolução de entrada | 1280 px |
| Épocas | máximo de 100, `patience=25` (parou na época 82; melhor modelo na época 57) |
| Batch | 4 |
| Semente | 42 |
| Aumento de dados | padrão do Ultralytics |
| Duração | 0,91 h |

A v1 usou a mesma configuração com uma única classe: 66 épocas em 0,70 h, melhor modelo na época 41.

## 6. Protocolo de avaliação

- **Teste reservado:** não participa do treino, da validação nem da escolha do limiar.
- **Limiar:** escolhido **somente na validação** (maior F1 da classe `carie`) e aplicado ao teste.
- **Pareamento:** predição é acerto se IoU ≥ 0,5 com uma caixa de referência ainda não pareada (ordem decrescente de confiança); caso contrário, falso positivo. Caixas sem predição são falsos negativos.
- **Rótulos de teste:** polígonos LabelMe convertidos em caixas (menor retângulo envolvente).
- **Métricas:** precisão, recall, F1 e AP50 (all-point, cálculo próprio).
- **Incerteza:** bootstrap com 2000 reamostragens por imagem (IC 95%).
- **Resultado principal** = `carie` contra `çürük`. As análises de sensibilidade foram definidas olhando o teste e são **exploratórias**.

## 7. Resultados

### 7.1 Validação (Ultralytics, 113 imagens, 448 caixas)

| Classe | Precisão | Recall | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- |
| Todas | 0,573 | 0,498 | 0,512 | 0,363 |
| `carie` | 0,526 | 0,565 | 0,533 | 0,396 |
| `carie_profunda` | 0,619 | 0,430 | 0,490 | 0,331 |

### 7.2 Varredura do limiar (classe `carie`, IoU ≥ 0,5)

**Validação**

| Limiar | TP | FP | FN | Precisão | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| 0,05 | 287 | 746 | 47 | 0,278 | 0,859 | 0,420 |
| 0,10 | 257 | 517 | 77 | 0,332 | 0,769 | 0,464 |
| 0,15 | 241 | 385 | 93 | 0,385 | 0,722 | 0,502 |
| 0,20 | 220 | 312 | 114 | 0,414 | 0,659 | 0,508 |
| 0,25 | 205 | 245 | 129 | 0,456 | 0,614 | 0,523 |
| 0,30 | 191 | 194 | 143 | 0,496 | 0,572 | 0,531 |
| **0,35** | 175 | 147 | 159 | 0,543 | 0,524 | 0,534 |
| 0,40 | 153 | 117 | 181 | 0,567 | 0,458 | 0,507 |
| 0,50 | 111 | 70 | 223 | 0,613 | 0,332 | 0,431 |

**Teste**

| Limiar | TP | FP | FN | Precisão | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| 0,05 | 655 | 1560 | 92 | 0,296 | 0,877 | 0,442 |
| 0,10 | 591 | 1080 | 156 | 0,354 | 0,791 | 0,489 |
| 0,15 | 527 | 816 | 220 | 0,392 | 0,705 | 0,504 |
| 0,20 | 477 | 644 | 270 | 0,426 | 0,639 | 0,511 |
| 0,25 | 436 | 511 | 311 | 0,460 | 0,584 | 0,515 |
| 0,30 | 404 | 418 | 343 | 0,491 | 0,541 | 0,515 |
| **0,35** | 366 | 330 | 381 | 0,526 | 0,490 | 0,507 |
| 0,40 | 331 | 261 | 416 | 0,559 | 0,443 | 0,494 |
| 0,50 | 259 | 157 | 488 | 0,623 | 0,347 | 0,445 |

O F1 é praticamente plano no teste entre 0,20 e 0,35 (0,507 a 0,515). Com o limiar escolhido na validação (0,35), o F1 de validação (0,534) fica próximo ao do teste (0,507), ao contrário da v1.

### 7.3 Comparação entre versões

|  | v1 (classes juntas) | v2 (classes separadas) |
| --- | --- | --- |
| Limiar | 0,25 | 0,35 |
| F1 na validação | 0,595 | 0,534 |
| Precisão no teste | 0,432 (0,393 a 0,472) | 0,526 (0,483 a 0,569) |
| Recall no teste | 0,558 (0,514 a 0,603) | 0,490 (0,450 a 0,529) |
| **F1 no teste** | **0,487** (0,452 a 0,523) | **0,507** (0,473 a 0,540) |
| mAP50 do Ultralytics, validação / teste | 0,653 / 0,444 | 0,533 (classe `carie`) / não calculado |
| AP50 próprio, validação / teste | n/d | 0,497 / 0,495 |

A validação da v2 é menor porque a tarefa ficou mais exigente (separar cárie de cárie profunda), mas é muito mais representativa do teste: o gap entre validação e teste que existia na v1 desapareceu.

### 7.4 Critério de IoU no teste (limiar 0,35)

| IoU mínimo | TP | FP | FN |
| --- | --- | --- | --- |
| 0,1 | 393 | 303 | 354 |
| 0,2 | 376 | 320 | 371 |
| 0,3 | 367 | 329 | 380 |
| 0,4 | 366 | 330 | 381 |
| 0,5 | 366 | 330 | 381 |

Os resultados com IoU 0,4 e 0,5 são idênticos e quase não mudam a 0,3. A explicação mais provável é que as caixas de dente inteiro se tocam pouco entre vizinhos: uma previsão ou acerta o dente (IoU alto) ou cai no dente ao lado (IoU baixo), e quase não há valores intermediários. Os 27 acertos adicionais a 0,1 seriam previsões sobre o dente vizinho. Não identificamos erro de código.

## 8. Mapeamento empírico treino → teste e sensibilidade

### 8.1 Onde caem as previsões (confiança ≥ 0,35)

Classe do teste com maior sobreposição (IoU > 0,3):

| Classe do modelo | Total | `çürük` | `kanal` | `çekim` | `lezyon` | `küretaj` | `gömülü` | nenhuma |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `carie` | 696 | 362 (52%) | 46 (7%) | 2 | 6 | 11 | 8 | 259 (37%) |
| `carie_profunda` | 128 | 25 (20%) | 59 (46%) | 15 (12%) | 5 | 2 | 5 | 16 (12%) |

### 8.2 Cobertura das caixas de cada classe do teste (IoU ≥ 0,5)

| Classe do teste | Caixas | Coberta por `carie` | Coberta por `carie_profunda` | Qualquer |
| --- | --- | --- | --- | --- |
| `çürük` | 747 | 49,0% | 3,3% | 51,7% |
| `kanal` | 161 | 31,1% | 39,8% | 67,7% |
| `çekim` | 29 | 6,9% | 51,7% | 58,6% |
| `lezyon` | 75 | 12,0% | 22,7% | 32,0% |
| `küretaj` | 265 | 5,3% | 1,5% | 6,4% |
| `saglam` | 91 | 2,2% | 0,0% | 2,2% |
| `gömülü` | 221 | 2,3% | 2,3% | 4,5% |

Leitura: a `carie_profunda` do modelo corresponde, no teste, principalmente a `kanal` e `çekim`, isto é, a dentes com destruição avançada que receberam tratamento. `küretaj` quase não é detectada, então não corresponde a cárie profunda. O modelo praticamente não marca dentes hígidos (`saglam`) nem inclusos, o que mostra que ele distingue dente doente de dente saudável. Esta correspondência é uma **inferência** feita a partir dos dados.

### 8.3 Análise de sensibilidade (exploratória)

| Cenário | Precisão | Recall | F1 |
| --- | --- | --- | --- |
| **Principal:** `carie` contra `çürük` | 0,526 (0,483 a 0,569) | 0,490 (0,450 a 0,529) | **0,507** (0,473 a 0,540) |
| `carie` + profunda contra `çürük` | 0,468 (0,429 a 0,509) | 0,517 (0,476 a 0,560) | 0,491 (0,456 a 0,524) |
| `carie` contra `çürük` + `kanal` | 0,591 (0,544 a 0,634) | 0,453 (0,415 a 0,490) | 0,512 (0,479 a 0,545) |
| `carie` + profunda contra `çürük` + `kanal` | 0,592 (0,549 a 0,633) | 0,537 (0,499 a 0,576) | 0,564 (0,531 a 0,594) |
| `carie` + profunda contra `çürük` + `kanal` + `çekim` | 0,613 (0,569 a 0,654) | 0,539 (0,501 a 0,578) | 0,574 (0,541 a 0,604) |

O melhor cenário (F1 0,574) é pouco maior que o da v1 sob o mesmo alvo (0,585), então a separação em duas classes esclareceu o descasamento, mas não elevou o teto. Os alvos foram escolhidos olhando o teste; o resultado principal continua sendo o da primeira linha.

## 9. Análise de erros (teste, limiar 0,35, classe `carie`)

### 9.1 Tipos de erro

**Falsos negativos (381)**

| Tipo | Quantidade |
| --- | --- |
| Detectado, mas com confiança abaixo do limiar | 290 (76%) |
| Não detectado | 46 (12%) |
| Caixa deslocada (IoU 0,1 a 0,5) | 45 (12%) |

**Falsos positivos (330), por classe do teste com maior sobreposição**

| Classe | Quantidade |
| --- | --- |
| Nenhuma | 259 (78%) |
| `kanal` | 44 |
| `küretaj` | 9 |
| `gömülü` | 8 |
| `lezyon` | 5 |
| `çekim` | 2 |
| `saglam` | 2 |
| `çürük` | 1 |

O modelo “vê” a maioria das cáries (recall de 0,88 com limiar 0,05), mas com pouca confiança: o problema é discriminar com segurança, e não a capacidade de localizar.

### 9.2 Precisão por faixa de confiança

| Faixa | TP | FP | Precisão |
| --- | --- | --- | --- |
| 0,35 a 0,50 | 107 | 173 | 0,382 |
| 0,50 a 1,00 | 259 | 157 | 0,623 |

A precisão cresce com a confiança, mas mesmo acima de 0,50 ela é de apenas 0,62 (nos dentes inclusos era 0,93). A saída em dois níveis é, portanto, menos informativa para cárie.

### 9.3 Perda por tipo de dente e por tamanho da caixa

| Tipo de dente | Total | Perdidos | Taxa de perda |
| --- | --- | --- | --- |
| Canino | 18 | 17 | 94% (n pequeno) |
| Incisivo | 33 | 23 | 70% |
| Pré-molar | 156 | 97 | 62% |
| Molar | 540 | 244 | 45% |

| Tamanho da caixa (tercis) | Total | Perdidos | Taxa de perda |
| --- | --- | --- | --- |
| Pequena | 249 | 146 | 59% |
| Média | 249 | 125 | 50% |
| Grande | 249 | 110 | 44% |

### 9.4 Concentração e inspeção visual

229 das 250 imagens têm algum erro e as 5 piores concentram só 38 dos 711 erros: os erros estão dispersos.

![Figura 2: falsos positivos de maior confiança sem classe correspondente](images/image-3315bd4db8998f45.png)

**Figura 2.** Falsos positivos de maior confiança sem classe correspondente no teste (259 no total; confiança de 0,72 a 0,84). Vários caem sobre dentes com restaurações radiopacas brilhantes (leitura não clínica, a confirmar por dentista).

![Figura 3: falsos positivos sobre caixas kanal](images/image-b313fef4446be01a.png)

**Figura 3.** Falsos positivos de maior confiança sobre caixas `kanal` (44 no total). São, em geral, molares com perda coronária ampla.

![Figura 4: falsos negativos não detectados](images/image-fd4715bcb84b9b56.png)

**Figura 4.** Falsos negativos não detectados (46 no total; a caixa mostra o rótulo da base).

Os falsos positivos sem classe correspondente podem ser cáries reais não anotadas ou erros do modelo; só a revisão por especialista resolve. A planilha `revisao_especialista_carie_v2.csv` (175 casos: falsos positivos com confiança ≥ 0,5 sem classe correspondente e uma amostra de 60 falsos negativos) foi preparada para essa revisão.

## 10. Limitações

1. **Definições diferentes entre treino e teste** (diagnóstico contra tratamento), inferidas a partir dos dados e não confirmadas pelos autores da base.
2. **Rótulos de cárie ambíguos e possivelmente incompletos**; sem revisão por especialista, não é possível separar erro do modelo de erro da base.
3. **Caixas de dente inteiro e sobrepostas** entre vizinhos, o que torna o pareamento por IoU sensível.
4. **Uma única base de origem (DENTEX)**; sem validação externa.
5. **Divisão treino/validação aleatória, sem ID de paciente.**
6. **Análises por tipo de dente (canino, n = 18), por tamanho e por faixa de confiança são exploratórias.**
7. **Conversão de polígonos em caixas** nos rótulos de teste.
8. **Sem avaliação por imagem** nem por dente (FDI); a tarefa foi avaliada por caixa.
9. **Uso comercial restrito** pela licença da base (CC-BY-NC-SA 4.0).

## 11. Conclusão e próximos passos

O detector de cárie alcança F1 de 0,51 (IC 95% 0,47 a 0,54) no teste reservado, bem abaixo do detector de dentes inclusos (F1 0,87). Separar `Caries` e `Deep Caries` não elevou o desempenho, mas esclareceu a origem do problema: os rótulos de treino e de teste seguem definições diferentes, e a ambiguidade da tarefa limita o que o modelo consegue, mesmo no melhor cenário (F1 ≈ 0,57). Recomenda-se **encerrar este marco como resultado negativo documentado** e não investir em novos ajustes de treino sobre a mesma base.

![Figura 5: saída em dois níveis em uma radiografia de validação](images/image-88c02d981cd43843.png)

**Figura 5.** Exemplo da saída em dois níveis em uma radiografia de validação: verde = provável (confiança ≥ 0,50), amarelo = possível, revisar (0,35 a 0,50).

**Próximos passos**

- Revisão por dentista da planilha enxuta, principalmente dos falsos positivos em dentes restaurados.
- Abordagem em dois estágios, alinhada ao plano do projeto: detectar e numerar os dentes e classificar cada recorte (“tem cárie?”) com EfficientNet ou ResNet. O ganho não é garantido.
- Validação externa (PanoraDent, MOPG-7) e, se possível, imagens de clínica com aprovação de comitê de ética e conformidade com a LGPD.
- Próxima classe do plano: lesão periapical.

## 12. Reprodutibilidade

- Semente 42 (divisão e treino); divisão 85/15 sobre 755 imagens.
- Ultralytics 8.4.250, PyTorch 2.11 (CUDA 13.0), Python 3.13, Tesla T4.
- Limiar escolhido na validação: 0,35. Critério de acerto: IoU ≥ 0,5.
- Bootstrap: 2000 reamostragens por imagem, semente 42.
- Artefatos: `artefatos_carie_v2.zip` (pesos, split, configuração, versões e planilhas).

## 13. Referências

- Hamamci, I. E. et al. DENTEX: An Abnormal Tooth Detection with Dental Enumeration and Diagnosis Benchmark for Panoramic X-rays. arXiv:2305.19112. https://arxiv.org/abs/2305.19112
- Base DENTEX no Hugging Face: `ibrahimhamamci/DENTEX`.
- Estudo de detecção de achados dentários com YOLOv8 no DENTEX: https://revistas.ucr.ac.cr/index.php/rOdontos/article/view/6911/18377
- PanoraDent (Mendeley Data): https://data.mendeley.com/datasets/2w8ppb94s4
- MOPG-7 (Mendeley Data): https://data.mendeley.com/datasets/r43v452t29/4
