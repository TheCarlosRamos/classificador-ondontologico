# Proposta de Projeto

## Sistema de detecção e classificação de alterações odontológicas em radiografias panorâmicas utilizando inteligência artificial

**Área:** Inteligência Artificial aplicada à saúde / Odontologia /
Processamento de imagens\
**Modalidade:** Projeto de desenvolvimento e avaliação experimental\
**Versão:** Proposta inicial

------------------------------------------------------------------------

## 1. Resumo

Este projeto propõe desenvolver e avaliar um sistema computacional
baseado em *Machine Learning* e *Deep Learning* para análise de
radiografias panorâmicas odontológicas. O sistema deverá localizar
estruturas e regiões de interesse, detectar alterações radiográficas e
classificá-las em categorias previamente definidas, apresentando ao
profissional as regiões identificadas, as classes previstas e os
respectivos níveis de confiança.

O desenvolvimento será realizado em Python. A rotulagem das imagens será
organizada no Label Studio; a detecção poderá ser implementada com YOLO;
e a classificação será investigada por meio de redes EfficientNet e
ResNet, utilizando PyTorch. OpenCV será empregado no pré-processamento,
enquanto ferramentas como Scikit-learn apoiarão a avaliação dos
resultados. Em uma etapa posterior, poderá ser desenvolvida uma
interface para demonstração do protótipo.

A primeira versão será limitada a radiografias panorâmicas. O sistema
será concebido como ferramenta experimental de apoio à análise, e não
como substituto do cirurgião-dentista ou como mecanismo de diagnóstico
clínico autônomo.

## 2. Contextualização e justificativa

A análise de radiografias panorâmicas envolve a identificação de
estruturas anatômicas, dentes, tratamentos prévios e possíveis
alterações dentárias e ósseas. A diversidade de achados, a sobreposição
de estruturas e as limitações próprias da modalidade tornam relevante
investigar ferramentas computacionais capazes de auxiliar na localização
e na classificação de regiões de interesse.

Técnicas de visão computacional e aprendizagem profunda permitem
desenvolver modelos para tarefas distintas, como detecção de objetos,
classificação de imagens e segmentação. A combinação dessas tarefas pode
formar um fluxo de análise no qual o sistema primeiro localiza uma
região e, em seguida, estima a classe correspondente.

A proposta busca investigar a viabilidade técnica dessa abordagem em
radiografias panorâmicas, construindo uma base de imagens anotadas e
comparando modelos de detecção e classificação. A contribuição
pretendida é um protótipo reproduzível, acompanhado de uma avaliação
experimental transparente e de uma delimitação clara das suas
capacidades e limitações.

## 3. Objetivos

### 3.1 Objetivo geral

Desenvolver e avaliar um sistema baseado em inteligência artificial para
detectar, localizar e classificar alterações radiográficas em imagens
panorâmicas odontológicas, produzindo resultados que possam apoiar a
avaliação de profissionais da Odontologia.

### 3.2 Objetivos específicos

1.  Identificar e avaliar bases de dados públicas de radiografias
    panorâmicas e verificar a possibilidade de uso de imagens clínicas
    autorizadas.
2.  Definir um protocolo de anotação para estruturas anatômicas, dentes
    e alterações selecionadas.
3.  Organizar e rotular as imagens utilizando o Label Studio.
4.  Implementar procedimentos de pré-processamento e controle de
    qualidade das imagens.
5.  Treinar um modelo YOLO para localizar dentes e/ou regiões com
    alterações selecionadas.
6.  Investigar modelos EfficientNet e ResNet para classificação das
    regiões de interesse.
7.  Comparar o desempenho dos modelos por classe e por tarefa.
8.  Desenvolver, em etapa posterior, uma interface para demonstrar a
    análise de uma radiografia e apresentar os resultados.
9.  Documentar o processo, os experimentos, as limitações e as condições
    de reprodução.

## 4. Escopo inicial

### 4.1 Modalidade de imagem

A primeira versão utilizará exclusivamente radiografias panorâmicas
odontológicas. Tomografias computadorizadas de feixe cônico (CBCT),
radiografias periapicais e outras modalidades não fazem parte do escopo
inicial.

### 4.2 Classes prioritárias

A primeira etapa experimental considerará as seguintes categorias:

  -----------------------------------------------------------------------
  Categoria                           Escopo inicial
  ----------------------------------- -----------------------------------
  Dentes inclusos e impactados        Localização e identificação de
                                      dentes não irrompidos ou impactados

  Lesões periapicais                  Identificação de regiões
                                      radiolúcidas periapicais suspeitas

  Perda óssea                         Identificação de padrões
                                      horizontais e verticais

  Cáries                              Detecção de regiões radiográficas
                                      suspeitas de cárie

  Reabsorções dentárias               Identificação de possíveis sinais
                                      de reabsorção interna ou externa
  -----------------------------------------------------------------------

A inclusão efetiva de cada classe dependerá da disponibilidade de
imagens, da qualidade das anotações e da possibilidade de obter
referências confiáveis. As categorias não precisam ser treinadas todas
ao mesmo tempo.

### 4.3 Expansão futura

Após a avaliação da primeira versão, poderão ser investigadas outras
categorias previstas na estrutura inicial de rotulagem, como cistos
odontogênicos, odontomas, ameloblastomas, displasias cemento-ósseas,
fraturas, alterações de desenvolvimento, tratamentos odontológicos e
artefatos.

A expansão dependerá da quantidade e diversidade de exemplos, da
qualidade dos rótulos e da validação por especialistas. Não se presume
que todas as classes sejam igualmente detectáveis em radiografias
panorâmicas.

## 5. Dados e rotulagem

### 5.1 Origem dos dados

Serão pesquisadas bases públicas de radiografias panorâmicas. Também
poderá ser considerada a utilização de imagens fornecidas por clínicas
ou profissionais parceiros, desde que exista autorização adequada,
proteção dos dados e observância das exigências éticas e legais
aplicáveis.

Antes do treinamento, cada base será avaliada quanto a:

-   modalidade e qualidade das imagens;
-   quantidade de pacientes e exames;
-   presença de rótulos e diagnósticos de referência;
-   distribuição das classes;
-   critérios de inclusão e exclusão;
-   licença, autorização e condições de uso;
-   possibilidade de identificar pacientes ou informações pessoais.

A quantidade de imagens ainda não está definida e será estabelecida após
o levantamento das bases disponíveis.

### 5.2 Protocolo de anotação

O Label Studio será utilizado para registrar as regiões de interesse e
suas categorias. A estrutura de rotulagem preliminar já contempla três
grupos:

1.  **Normalidade e marcos anatômicos:** numeração dentária FDI, dentes
    inclusos e impactados, seio maxilar, canal mandibular, processos
    coronóide e condilar, forame mentoniano, rizogênese incompleta e
    dentes ausentes.
2.  **Patologias e alterações estruturais:** cáries, perdas ósseas,
    fraturas, cálculo dentário, alterações periapicais, cistos, tumores
    odontogênicos, displasias, odontomas, reabsorções e outras
    alterações listadas no documento de rotulagem.
3.  **Intervenções clínicas e artefatos:** tratamento endodôntico,
    restaurações, coroas, implantes, aparelhos e contenções ortodônticas
    e artefatos metálicos.

A configuração inicial prevê o uso de caixas delimitadoras (*bounding
boxes*) para detecção, atributos de numeração FDI e avaliação da
qualidade da radiografia. A segmentação por polígonos poderá ser
acrescentada quando houver necessidade de delimitar contornos com maior
precisão.

O protocolo deverá diferenciar: - **Rótulo:** categoria atribuída à
região. - **Localização:** posição da estrutura ou alteração na
imagem. - **Referência diagnóstica:** conclusão clínica ou
anatomopatológica disponível, quando aplicável.

As anotações deverão ser revisadas por profissionais qualificados.
Quando possível, divergências entre avaliadores serão registradas e
resolvidas por consenso ou por um avaliador de referência. A aparência
radiográfica isolada não será tratada automaticamente como confirmação
de diagnóstico definitivo.

## 6. Metodologia e arquitetura proposta

O desenvolvimento será organizado em módulos, permitindo testar cada
componente separadamente.

### 6.1 Pré-processamento

As imagens serão verificadas quanto à integridade, formato, resolução,
orientação e qualidade. Poderão ser aplicadas operações de padronização,
redimensionamento e normalização, mantendo registro das transformações
realizadas. Técnicas de aumento de dados poderão ser avaliadas
exclusivamente no conjunto de treinamento e sem produzir alterações
incompatíveis com a interpretação radiográfica.

### 6.2 Detecção com YOLO

Um modelo da família YOLO será investigado para localizar dentes,
estruturas ou regiões suspeitas. A saída esperada inclui caixas
delimitadoras, classes previstas e escores de confiança.

A versão e o tamanho do modelo serão escolhidos após testes iniciais,
considerando desempenho, recursos computacionais e licença de uso. A
detecção será treinada com anotações compatíveis com o formato de dados
escolhido.

### 6.3 Classificação com EfficientNet e ResNet

As regiões de interesse poderão ser extraídas a partir das anotações ou
das detecções e utilizadas para treinar classificadores. EfficientNet e
ResNet serão avaliadas como alternativas, preferencialmente com
transferência de aprendizado a partir de pesos pré-treinados.

A comparação deverá utilizar os mesmos conjuntos de treinamento,
validação e teste, as mesmas classes e critérios equivalentes. Como uma
radiografia pode conter múltiplos achados, será avaliado se a tarefa
exige classificação multiclasse por região, classificação multirrótulo
ou uma combinação dessas estratégias.

### 6.4 Segmentação futura

U-Net ou outra arquitetura de segmentação poderá ser investigada em uma
fase posterior, caso seja necessário delinear a extensão de uma lesão ou
estrutura com maior precisão do que uma caixa delimitadora permite.

### 6.5 Fluxo integrado

O fluxo pretendido é:

1.  Receber uma radiografia panorâmica.
2.  Verificar a qualidade e realizar o pré-processamento.
3.  Detectar dentes e regiões de interesse.
4.  Classificar as regiões detectadas.
5.  Apresentar as marcações, as classes previstas e os escores de
    confiança.
6.  Gerar uma saída estruturada para revisão profissional.

A integração entre detector e classificador será implementada somente
após a avaliação individual dos componentes. O desempenho do sistema
integrado será medido separadamente do desempenho isolado de cada
modelo.

## 7. Ferramentas e tecnologias

  Ferramenta         Aplicação prevista
  ------------------ -----------------------------------------
  Python             Linguagem principal
  Label Studio       Anotação e gerenciamento de rótulos
  Ultralytics YOLO   Detecção de objetos
  PyTorch            Treinamento e execução dos modelos
  Torchvision        Implementações de ResNet e EfficientNet
  OpenCV             Leitura e pré-processamento de imagens
  NumPy e Pandas     Manipulação dos dados
  Scikit-learn       Métricas e avaliação de classificação
  Matplotlib         Visualização de resultados
  Streamlit          Interface demonstrativa futura

As versões das bibliotecas, o ambiente de execução e os requisitos de
hardware serão registrados para permitir a reprodução dos experimentos.

## 8. Estratégia experimental e avaliação

### 8.1 Organização dos conjuntos de dados

Os dados serão divididos em treinamento, validação e teste. A divisão
será feita por paciente, e não por recorte ou imagem isolada, para
evitar que imagens de um mesmo paciente apareçam em conjuntos diferentes
e provoquem vazamento de informação.

O conjunto de teste permanecerá isolado durante o desenvolvimento e será
utilizado na avaliação final. Os critérios de exclusão, o tratamento de
imagens incompletas e as regras de controle de qualidade serão definidos
antes da avaliação final.

### 8.2 Métricas

Para classificação, poderão ser utilizadas:

-   sensibilidade (*recall*);
-   especificidade;
-   precisão (*precision*);
-   F1-score;
-   acurácia, quando adequada à distribuição das classes;
-   AUC-ROC, quando aplicável;
-   matriz de confusão.

Para detecção, poderão ser utilizadas métricas como mAP, precisão e
sensibilidade, com os limiares e protocolos de avaliação explicitados.

Os resultados serão apresentados por classe, além de eventuais médias
gerais. Em bases desbalanceadas, métricas agregadas não serão
interpretadas isoladamente.

### 8.3 Comparação dos modelos

EfficientNet e ResNet serão comparadas na tarefa de classificação sob
condições experimentais equivalentes. O YOLO será avaliado na tarefa de
detecção. A escolha do modelo final considerará desempenho por classe,
estabilidade, custo computacional e capacidade de generalização, e não
apenas uma métrica isolada.

Quando o tamanho da base permitir, serão calculados intervalos de
confiança e realizadas análises estatísticas apropriadas. O protocolo
estatístico será definido antes da análise final.

## 9. Resultados esperados

Espera-se obter:

1.  Uma base de radiografias panorâmicas organizada e documentada,
    conforme as permissões de uso.
2.  Um protocolo de anotação reproduzível no Label Studio.
3.  Um modelo experimental de detecção de regiões de interesse.
4.  Classificadores treinados e comparados para as classes com dados
    suficientes.
5.  Uma avaliação quantitativa das capacidades e limitações dos modelos.
6.  Um protótipo capaz de receber uma radiografia, apresentar regiões
    identificadas e exibir classificações e escores de confiança.
7.  Código, configurações e documentação organizados para reprodução,
    respeitando as licenças das bases e bibliotecas utilizadas.

Os resultados são objetivos esperados, não garantias de desempenho. A
viabilidade de cada classe dependerá da qualidade, quantidade e
representatividade dos dados.

## 10. Limitações, segurança e responsabilidade

Radiografias panorâmicas apresentam limitações como sobreposição de
estruturas, distorção geométrica, variações de posicionamento e
diferenças de qualidade. Algumas condições podem exigir exames
complementares, correlação clínica ou confirmação anatomopatológica.

O sistema será apresentado como ferramenta experimental de apoio à
análise. Não deverá emitir diagnóstico definitivo, recomendar tratamento
de forma autônoma ou substituir a avaliação de um cirurgião-dentista.

A validação deverá considerar a diversidade de equipamentos,
instituições, populações e condições de aquisição. O uso de imagens
clínicas deverá respeitar consentimento ou outra base legal aplicável,
anonimização quando pertinente, segurança da informação e aprovação
ética quando exigida.

Antes de qualquer uso clínico, serão necessários estudos adicionais de
validação, avaliação de riscos e atendimento aos requisitos regulatórios
aplicáveis.

## 11. Etapas de execução

  -----------------------------------------------------------------------
  Etapa                   Atividade               Entrega
  ----------------------- ----------------------- -----------------------
  1                       Levantamento de bases e Inventário de dados
                          avaliação das           
                          permissões              

  2                       Definição das classes e Guia de rotulagem
                          do protocolo de         
                          anotação                

  3                       Anotação e revisão das  Dataset anotado
                          imagens                 

  4                       Pré-processamento e     Dataset preparado
                          divisão por paciente    

  5                       Treinamento e avaliação Detector experimental
                          do YOLO                 

  6                       Treinamento de          Classificadores
                          EfficientNet e ResNet   experimentais

  7                       Comparação e integração Pipeline integrado
                          dos modelos             

  8                       Desenvolvimento da      Protótipo
                          interface demonstrativa 

  9                       Avaliação final e       Relatório experimental
                          documentação            e repositório
  -----------------------------------------------------------------------

O cronograma e a duração de cada etapa serão definidos após o
levantamento da disponibilidade de dados, recursos computacionais e
colaboradores especializados.

## 12. Considerações finais

A proposta busca desenvolver um sistema modular de inteligência
artificial para análise de radiografias panorâmicas odontológicas. A
estratégia inicial prioriza a construção de uma base anotada com
qualidade, a detecção de regiões de interesse com YOLO e a comparação de
classificadores EfficientNet e ResNet.

O desenvolvimento será incremental: primeiro serão avaliados os modelos
individualmente; depois, os componentes serão integrados em um
protótipo. A qualidade dos dados, a validação por especialistas e a
avaliação independente serão elementos centrais para determinar a
viabilidade do sistema.

O resultado pretendido é uma prova de conceito tecnicamente documentada,
capaz de localizar e classificar achados radiográficos selecionados e
apresentar essas informações para revisão do profissional, sem
substituir o diagnóstico clínico.

------------------------------------------------------------------------


