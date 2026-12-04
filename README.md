# PrevInad

Sistema preditivo de alerta precoce de inadimplência com aprendizado de máquina. Projeto prático da disciplina SIN 323 (Inteligência Artificial), Universidade Federal de Viçosa, Campus Rio Paranaíba, 2026/2. Docente: Profa. Dra. Larissa Ferreira Rodrigues Moreira.

Autores: Izabela Pereira Duarte, Manuelle Julia Gomes Santana e Rafael Ferreira Ribeiro.

## O que o projeto faz

A partir do perfil de crédito de um cliente (idade, renda, uso do limite, histórico de atrasos e outros campos), um modelo XGBoost calcula um escore de risco de o cliente atrasar 90 dias ou mais nos dois anos seguintes. Quando o escore é maior ou igual ao limiar de 0,458, o cliente entra em alerta. A aplicação web mostra o escore, o alerta e os campos que mais pesaram em cada caso.

O escore ordena os clientes por risco, mas não é uma probabilidade calibrada, porque o treino usou pesos de classe. O resultado serve para apoiar uma revisão feita por uma pessoa, não para decidir crédito sozinho.

## Como rodar a aplicação

Testado com Python 3.13. A aplicação só precisa do arquivo `modelo/modelo_previnad.pkl`, que já está no repositório. Não precisa da base de dados nem de internet depois da instalação.

```
git clone https://github.com/izaduartee/previnad.git
cd previnad
python -m venv .venv
```

Ativar o ambiente virtual:

```
# Windows
.venv\Scripts\activate

# macOS ou Linux
source .venv/bin/activate
```

Instalar as bibliotecas e abrir o app:

```
pip install -r requirements.txt
streamlit run app.py
```

O navegador abre em `http://localhost:8501`.

O modelo foi treinado com xgboost 3.4.1 e scikit-learn 1.8.0. Se o carregamento acusar erro de versão, instalar essas duas:

```
pip install xgboost==3.4.1 scikit-learn==1.8.0
```

## Como usar a aplicação

- Os 10 campos do cliente ficam na barra lateral. O ponto de interrogação ao lado de cada um explica o que o campo significa.
- Os botões Perfil de baixo risco e Perfil de alto risco preenchem todos os campos de uma vez, para testar rápido.
- O resultado muda sozinho a cada ajuste: cartão verde sem alerta ou vermelho com alerta, escore de 0 a 1 e a marca do limiar na barra.
- Abaixo do cartão, o app lista os quatro campos que mais empurraram o escore para cima ou para baixo. Os valores são SHAP calculados pelo próprio XGBoost.
- A aba Guia dos campos explica cada campo e como preenchê-lo. A aba Sobre o modelo traz o limiar, a base usada e as limitações.

## Estrutura do repositório

```
previnad/
  app.py                   aplicação Streamlit
  requirements.txt         bibliotecas da aplicação
  .streamlit/config.toml   tema e configuração do Streamlit
  modelo/                  modelo_previnad.pkl
  notebooks/               limpeza dos dados e treino dos modelos
  dados/                   arquivos CSV da base (baixados do Kaggle)
  poster/                  pôster da apresentação em PDF
```

O arquivo `modelo/modelo_previnad.pkl` guarda um dicionário com três itens:

```python
import joblib

artefato = joblib.load("modelo/modelo_previnad.pkl")
artefato["modelo"]    # XGBClassifier treinado
artefato["colunas"]   # as 10 colunas, na ordem usada no treino
artefato["limiar"]    # 0,458
```

## Dados

Base pública Give Me Some Credit, do Kaggle (competição de 2011): https://www.kaggle.com/competitions/GiveMeSomeCredit. O arquivo original `cs-training.csv` tem 150.000 registros e 11 colunas, sendo 10 variáveis de entrada e a variável-alvo.

A variável-alvo, `inadimplente_target`, vale 1 para quem teve atraso de 90 dias ou mais nos dois anos seguintes.

Para refazer a limpeza, baixar o `cs-training.csv` do Kaggle, colocá-lo em `dados/brutos/` e rodar, a partir da raiz do repositório:

```
python notebooks/limpeza_dados.py
```

O script faz quatro coisas:

1. Remove a coluna de índice do arquivo (`Unnamed: 0`) e traduz os nomes das colunas.
2. Preenche a renda mensal ausente com a mediana e os dependentes ausentes com 0.
3. Remove idades fora do intervalo de 18 a 100 anos e registros com contagem de atrasos igual ou maior que 90, que são códigos de erro da base (96 e 98).
4. Salva a base tratada em `dados/processados/dados_inadimplencia_limpos.csv`.

Foram removidos 283 registros. Ficaram 149.717, dos quais cerca de 6,6% são inadimplentes.

Variáveis de entrada, na ordem em que o modelo as recebe:

| Variável | Significado |
|---|---|
| `uso_limite_credito` | Parte do limite de cartões e linhas de crédito que já está usada |
| `idade` | Idade em anos |
| `qtd_atrasos_30_59_dias` | Vezes com atraso de 30 a 59 dias nos últimos dois anos |
| `razao_endividamento` | Pagamentos mensais de dívidas e despesas fixas divididos pela renda |
| `renda_mensal` | Renda mensal bruta |
| `qtd_emprestimos_abertos` | Empréstimos e linhas de crédito ativos |
| `qtd_atrasos_90_dias` | Vezes com atraso de 90 dias ou mais |
| `qtd_emprestimos_imobiliarios` | Financiamentos e linhas de crédito ligados a imóveis |
| `qtd_atrasos_60_89_dias` | Vezes com atraso de 60 a 89 dias |
| `qtd_dependentes` | Pessoas que dependem financeiramente do cliente |

## Modelagem

- Divisão 80/20 estratificada: 119.773 registros de treino e 29.944 de teste, com 6,6% de inadimplentes nos dois.
- Três modelos comparados: regressão logística (referência), Random Forest e XGBoost, todos com pesos de classe. Na regressão logística, os valores extremos foram cortados no percentil 99 e as variáveis padronizadas. Random Forest e XGBoost não usam esse tratamento.
- O XGBoost foi ajustado por busca aleatória (20 combinações, validação cruzada estratificada de 5 partes, maximizando o ROC-AUC). Valores escolhidos: `n_estimators` 200, `max_depth` 4, `learning_rate` 0,05, `subsample` 0,8, `colsample_bytree` 0,8, `min_child_weight` 10 e `scale_pos_weight` perto de 14.
- O limiar de decisão foi ajustado à parte, por validação cruzada no treino, para um recall alvo de 0,80. O teste só foi usado para reportar.
- A acurácia não foi a métrica principal. Um modelo que previsse que ninguém atrasa acertaria cerca de 93,4% dos casos sem detectar nenhum inadimplente. A comparação se baseia em ROC-AUC e recall.

Versões usadas no treino: scikit-learn 1.8.0, xgboost 3.4.1, shap 0.54.1, joblib 1.5.3 e pandas 3.0.6.

## Resultados

Conjunto de teste (20% da base). Comparação dos modelos com limiar 0,5:

| Modelo | ROC-AUC |
|---|---|
| Regressão logística, sem tratar valores extremos | 0,816 |
| Regressão logística, corte no percentil 99 | 0,854 |
| Random Forest | 0,861 |
| XGBoost otimizado | 0,865 |

Modelo final (XGBoost otimizado, limiar 0,458):

- Detecta 1.569 dos 1.976 inadimplentes do teste (recall de 0,794) e deixa passar 407.
- Sinaliza 26,9% dos clientes. A precision é 0,194, cerca de 2,9 vezes a taxa base de 6,6%.
- O uso do limite de crédito é a variável de maior peso (cerca de 33% do impacto médio no SHAP), seguido pelos atrasos de 30 a 59 dias e de 90 dias ou mais.

## Limitações e uso responsável

- O escore não é uma probabilidade calibrada. Serve para ordenar clientes por risco e comparar com o limiar.
- Priorizar o recall gera falsos alertas: mais de seis mil clientes bons foram sinalizados no teste. O alerta deve levar a uma revisão humana.
- O recall cai com a idade, de 0,894 entre 18 e 29 anos para 0,479 a partir dos 70, faixa com poucos casos. A idade é a quarta variável de maior peso, e o uso dela em decisões de crédito pede cautela.
- Os dados são de 2011 e podem não representar o consumidor brasileiro de hoje.
- A renda foi imputada pela mediana na base inteira, antes da divisão entre treino e teste. É um vazamento leve de informação.
- A importância SHAP descreve o peso das variáveis no modelo, não relações de causa e efeito.
- Cada inadimplente adicional detectado custa cerca de 10 falsos alertas. A escolha de um limiar de 0,458 assume que deixar passar um inadimplente custa mais de dez vezes uma revisão extra. É uma hipótese do grupo.

## Referências

- Kaggle. Give Me Some Credit, 2011. https://www.kaggle.com/competitions/GiveMeSomeCredit
- Chen, T.; Guestrin, C. XGBoost: a scalable tree boosting system. In: KDD '16, p. 785–794, 2016. DOI 10.1145/2939672.2939785
- Lundberg, S. M.; Lee, S.-I. A unified approach to interpreting model predictions. In: Advances in Neural Information Processing Systems 30 (NIPS 2017), p. 4765–4774.
