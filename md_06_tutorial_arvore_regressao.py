"""## Objetivos de Aprendizagem

Ao final deste tutorial, você será capaz de:
1. Compreender o funcionamento das árvores de decisão para problemas de regressão
2. Implementar modelos de árvore de regressão usando scikit-learn
3. Avaliar e interpretar os resultados de modelos de regressão
4. Ajustar hiperparâmetros para melhorar o desempenho do modelo
5. Visualizar árvores de decisão e entender sua estrutura

## 1. Introdução Teórica

### O que são Árvores de Regressão?

As **árvores de regressão** são um tipo de modelo de aprendizado de máquina usado para prever valores contínuos. Diferentemente das árvores de classificação (que predizem categorias), as árvores de regressão predizem valores numéricos.

### Como funcionam?

1. **Divisão recursiva**: O algoritmo divide o espaço de features em regiões retangulares
2. **Critério de divisão**: Usa o erro quadrático médio (MSE) para determinar as melhores divisões
3. **Predição**: Para cada região folha, a predição é a média dos valores de treinamento naquela região

### Vantagens
- Fácil interpretação e visualização
- Não requer normalização dos dados
- Lida bem com relações não-lineares
- Captura interações entre features automaticamente

### Desvantagens
- Propensa a overfitting
- Instabilidade (pequenas mudanças nos dados podem resultar em árvores muito diferentes)
- Predições em "degraus" (não suaves)

## 2. Preparação do Ambiente
"""

# Commented out IPython magic to ensure Python compatibility.
# Importando bibliotecas necessárias
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.datasets import fetch_california_housing, make_regression
import warnings
warnings.filterwarnings('ignore')

# Configuração de visualização
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
# %matplotlib inline

print("✓ Bibliotecas importadas com sucesso!")

"""## 3. Exemplo Simples: Dados Sintéticos

Vamos começar com um exemplo simples usando dados sintéticos para entender o comportamento da árvore de regressão.
"""

# Criando dados sintéticos simples
np.random.seed(42)
X_simple = np.sort(5 * np.random.rand(80, 1), axis=0)
y_simple = np.sin(X_simple).ravel() + np.random.randn(80) * 0.1

# Visualizando os dados
plt.figure(figsize=(10, 6))
plt.scatter(X_simple, y_simple, color='navy', s=50, label='Dados')
plt.xlabel('X', fontsize=12)
plt.ylabel('y', fontsize=12)
plt.title('Dados Sintéticos para Regressão', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

print(f"Shape dos dados: X = {X_simple.shape}, y = {y_simple.shape}")

"""### 3.1. Treinando uma Árvore de Regressão Simples"""

# Criando e treinando o modelo
regressor_simples = DecisionTreeRegressor(max_depth=3, random_state=42)
regressor_simples.fit(X_simple, y_simple)

# Fazendo predições
X_test_simple = np.arange(0.0, 5.0, 0.01)[:, np.newaxis]
y_pred_simple = regressor_simples.predict(X_test_simple)

# Visualizando os resultados
plt.figure(figsize=(12, 6))
plt.scatter(X_simple, y_simple, color='navy', s=50, label='Dados de Treinamento')
plt.plot(X_test_simple, y_pred_simple, color='red', linewidth=2, label='Predição da Árvore')
plt.xlabel('X', fontsize=12)
plt.ylabel('y', fontsize=12)
plt.title('Árvore de Regressão - Exemplo Simples', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

print(f"Profundidade da árvore: {regressor_simples.get_depth()}")
print(f"Número de folhas: {regressor_simples.get_n_leaves()}")

"""### 3.2. Comparando Diferentes Profundidades

Vamos ver como a profundidade máxima da árvore afeta o ajuste do modelo.
"""

# Testando diferentes profundidades
profundidades = [2, 3, 5, 10]

fig, axes = plt.subplots(2, 2, figsize=(15, 12))
axes = axes.ravel()

for idx, profundidade in enumerate(profundidades):
    # Treinar modelo
    modelo = DecisionTreeRegressor(max_depth=profundidade, random_state=42)
    modelo.fit(X_simple, y_simple)
    y_pred = modelo.predict(X_test_simple)

    # Plotar
    axes[idx].scatter(X_simple, y_simple, color='navy', s=30, alpha=0.6)
    axes[idx].plot(X_test_simple, y_pred, color='red', linewidth=2)
    axes[idx].set_title(f'Profundidade = {profundidade} | Folhas = {modelo.get_n_leaves()}',
                       fontsize=12, fontweight='bold')
    axes[idx].set_xlabel('X')
    axes[idx].set_ylabel('y')
    axes[idx].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print("Observação: Profundidades maiores podem levar a overfitting!")

"""## 4. Exemplo Prático: Dataset California Housing

Agora vamos trabalhar com um dataset real: California Housing. Este dataset contém informações sobre imóveis na Califórnia e o objetivo é prever o preço mediano das casas.

### 4.1. Carregamento e Exploração dos Dados
"""

# Carregando o dataset
housing = fetch_california_housing()
X = pd.DataFrame(housing.data, columns=housing.feature_names)
y = housing.target

print("Informações do Dataset:")
print(f"Número de amostras: {X.shape[0]}")
print(f"Número de features: {X.shape[1]}")
print(f"\nFeatures: {list(X.columns)}")
print(f"\nTarget: Preço mediano das casas (em $100,000)")

# Visualizando as primeiras linhas
print("\nPrimeiras linhas do dataset:")
display(X.head())

# Estatísticas descritivas
print("\nEstatísticas descritivas do target:")
print(pd.Series(y).describe())

# Visualizando a distribuição do target
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

axes[0].hist(y, bins=50, color='skyblue', edgecolor='black')
axes[0].set_xlabel('Preço (x$100,000)', fontsize=12)
axes[0].set_ylabel('Frequência', fontsize=12)
axes[0].set_title('Distribuição dos Preços', fontsize=14, fontweight='bold')
axes[0].grid(True, alpha=0.3)

axes[1].boxplot(y, vert=True)
axes[1].set_ylabel('Preço (x$100,000)', fontsize=12)
axes[1].set_title('Boxplot dos Preços', fontsize=14, fontweight='bold')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

"""### 4.2. Divisão dos Dados"""

# Dividindo em treino e teste
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Tamanho do conjunto de treino: {X_train.shape[0]} amostras")
print(f"Tamanho do conjunto de teste: {X_test.shape[0]} amostras")
print(f"Proporção treino/teste: {len(X_train)/len(X_test):.2f}")

"""### 4.3. Treinamento do Modelo"""

# Criando e treinando o modelo
regressor = DecisionTreeRegressor(
    max_depth=5,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42
)

# Treinamento
regressor.fit(X_train, y_train)

print("✓ Modelo treinado com sucesso!")
print(f"\nInformações do modelo:")
print(f"Profundidade da árvore: {regressor.get_depth()}")
print(f"Número de folhas: {regressor.get_n_leaves()}")

"""### 4.4. Avaliação do Modelo"""

# Fazendo predições
y_train_pred = regressor.predict(X_train)
y_test_pred = regressor.predict(X_test)

# Calculando métricas
def avaliar_modelo(y_true, y_pred, conjunto):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    print(f"\nMétricas para {conjunto}:")
    print(f"MSE (Erro Quadrático Médio): {mse:.4f}")
    print(f"RMSE (Raiz do MSE): {rmse:.4f}")
    print(f"MAE (Erro Absoluto Médio): {mae:.4f}")
    print(f"R² Score: {r2:.4f}")

    return mse, rmse, mae, r2

# Avaliando
print("="*50)
print("AVALIAÇÃO DO MODELO")
print("="*50)

train_metrics = avaliar_modelo(y_train, y_train_pred, "Treino")
test_metrics = avaliar_modelo(y_test, y_test_pred, "Teste")

print("\n" + "="*50)
print(f"Diferença R² (Treino - Teste): {train_metrics[3] - test_metrics[3]:.4f}")
if train_metrics[3] - test_metrics[3] > 0.1:
    print("⚠️  Possível overfitting detectado!")
else:
    print("✓ Modelo generaliza bem!")

"""### 4.5. Visualização dos Resultados"""

# Gráfico de predições vs valores reais
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Treino
axes[0].scatter(y_train, y_train_pred, alpha=0.5, s=20)
axes[0].plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()],
             'r--', lw=2, label='Predição perfeita')
axes[0].set_xlabel('Valor Real', fontsize=12)
axes[0].set_ylabel('Valor Predito', fontsize=12)
axes[0].set_title(f'Treino - R² = {train_metrics[3]:.4f}', fontsize=14, fontweight='bold')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Teste
axes[1].scatter(y_test, y_test_pred, alpha=0.5, s=20, color='green')
axes[1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()],
             'r--', lw=2, label='Predição perfeita')
axes[1].set_xlabel('Valor Real', fontsize=12)
axes[1].set_ylabel('Valor Predito', fontsize=12)
axes[1].set_title(f'Teste - R² = {test_metrics[3]:.4f}', fontsize=14, fontweight='bold')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Distribuição dos resíduos
residuos_test = y_test - y_test_pred

fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Histograma dos resíduos
axes[0].hist(residuos_test, bins=50, color='coral', edgecolor='black')
axes[0].set_xlabel('Resíduo', fontsize=12)
axes[0].set_ylabel('Frequência', fontsize=12)
axes[0].set_title('Distribuição dos Resíduos', fontsize=14, fontweight='bold')
axes[0].axvline(x=0, color='red', linestyle='--', linewidth=2)
axes[0].grid(True, alpha=0.3)

# Resíduos vs Predições
axes[1].scatter(y_test_pred, residuos_test, alpha=0.5, s=20, color='purple')
axes[1].axhline(y=0, color='red', linestyle='--', linewidth=2)
axes[1].set_xlabel('Valor Predito', fontsize=12)
axes[1].set_ylabel('Resíduo', fontsize=12)
axes[1].set_title('Resíduos vs Predições', fontsize=14, fontweight='bold')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

"""### 4.6. Importância das Features"""

# Extraindo importâncias
importancias = pd.DataFrame({
    'Feature': X.columns,
    'Importância': regressor.feature_importances_
}).sort_values('Importância', ascending=False)

print("Importância das Features:")
display(importancias)

# Visualizando
plt.figure(figsize=(10, 6))
plt.barh(importancias['Feature'], importancias['Importância'], color='steelblue')
plt.xlabel('Importância', fontsize=12)
plt.ylabel('Feature', fontsize=12)
plt.title('Importância das Features na Árvore de Regressão', fontsize=14, fontweight='bold')
plt.gca().invert_yaxis()
plt.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.show()

"""### 4.7. Visualização da Árvore

Vamos visualizar uma versão simplificada da árvore (profundidade limitada) para entender sua estrutura.
"""

# Criando uma árvore mais simples para visualização
regressor_viz = DecisionTreeRegressor(max_depth=3, random_state=42)
regressor_viz.fit(X_train, y_train)

# Plotando a árvore
plt.figure(figsize=(20, 10))
plot_tree(regressor_viz,
          feature_names=X.columns,
          filled=True,
          rounded=True,
          fontsize=10)
plt.title('Visualização da Árvore de Regressão (Profundidade = 3)',
          fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.show()

print("Interpretação:")
print("- Cada nó mostra a feature e o threshold de divisão")
print("- 'samples' indica quantas amostras chegam naquele nó")
print("- 'value' é a predição média para aquele nó")
print("- Cores mais escuras indicam valores preditos maiores")

"""## 5. Ajuste de Hiperparâmetros

Vamos usar GridSearchCV para encontrar os melhores hiperparâmetros.
"""

# Definindo o grid de hiperparâmetros
param_grid = {
    'max_depth': [3, 5, 7, 10, None],
    'min_samples_split': [2, 5, 10, 20],
    'min_samples_leaf': [1, 2, 5, 10],
    'max_features': ['sqrt', 'log2', None]
}

# Criando o GridSearchCV
grid_search = GridSearchCV(
    DecisionTreeRegressor(random_state=42),
    param_grid,
    cv=5,
    scoring='r2',
    n_jobs=-1,
    verbose=1
)

print("Iniciando busca dos melhores hiperparâmetros...")
print(f"Total de combinações a testar: {len(param_grid['max_depth']) * len(param_grid['min_samples_split']) * len(param_grid['min_samples_leaf']) * len(param_grid['max_features'])}")
print("\nPronto")

# Executando a busca
grid_search.fit(X_train, y_train)

print("\n" + "="*50)
print("RESULTADOS DA BUSCA DE HIPERPARÂMETROS")
print("="*50)
print(f"\nMelhores hiperparâmetros encontrados:")
for param, value in grid_search.best_params_.items():
    print(f"  {param}: {value}")

print(f"\nMelhor score (R² - validação cruzada): {grid_search.best_score_:.4f}")

# Avaliando no conjunto de teste
best_model = grid_search.best_estimator_
y_test_pred_best = best_model.predict(X_test)
r2_test_best = r2_score(y_test, y_test_pred_best)

print(f"R² no conjunto de teste: {r2_test_best:.4f}")

# Comparando modelo inicial vs modelo otimizado
resultados_comparacao = pd.DataFrame({
    'Modelo': ['Inicial', 'Otimizado'],
    'R² Teste': [test_metrics[3], r2_test_best],
    'RMSE Teste': [test_metrics[1], np.sqrt(mean_squared_error(y_test, y_test_pred_best))],
    'Profundidade': [regressor.get_depth(), best_model.get_depth()],
    'Folhas': [regressor.get_n_leaves(), best_model.get_n_leaves()]
})

print("\nComparação de Modelos:")
display(resultados_comparacao)

# Visualizando a melhoria
fig, ax = plt.subplots(1, 1, figsize=(10, 6))
x_pos = np.arange(len(resultados_comparacao))
ax.bar(x_pos - 0.2, resultados_comparacao['R² Teste'], 0.4, label='R² Teste', color='steelblue')
ax.bar(x_pos + 0.2, resultados_comparacao['RMSE Teste']/10, 0.4, label='RMSE Teste (÷10)', color='coral')
ax.set_xticks(x_pos)
ax.set_xticklabels(resultados_comparacao['Modelo'])
ax.set_ylabel('Valor', fontsize=12)
ax.set_title('Comparação: Modelo Inicial vs Otimizado', fontsize=14, fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.show()

"""## 6. Cross-Validation

Vamos avaliar a robustez do modelo usando validação cruzada.
"""

# Realizando validação cruzada com diferentes métricas
metricas = ['r2', 'neg_mean_squared_error', 'neg_mean_absolute_error']
cv_results = {}

print("Executando validação cruzada (5-fold)...\n")

for metrica in metricas:
    scores = cross_val_score(best_model, X_train, y_train, cv=5, scoring=metrica)
    cv_results[metrica] = scores

    # Ajustando para métricas negativas
    if 'neg_' in metrica:
        scores = -scores
        nome_metrica = metrica.replace('neg_', '').upper()
    else:
        nome_metrica = metrica.upper()

    print(f"{nome_metrica}:")
    print(f"  Média: {scores.mean():.4f}")
    print(f"  Desvio padrão: {scores.std():.4f}")
    print(f"  Min: {scores.min():.4f}")
    print(f"  Max: {scores.max():.4f}")
    print()

# Visualizando a variabilidade
plt.figure(figsize=(12, 6))
plt.boxplot([-cv_results['neg_mean_squared_error'],
             -cv_results['neg_mean_absolute_error'],
             cv_results['r2']],
            labels=['MSE', 'MAE', 'R²'])
plt.ylabel('Score', fontsize=12)
plt.title('Distribuição dos Scores - Validação Cruzada (5-fold)', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.show()

"""---

# EXERCÍCIOS PRÁTICOS

## Instruções

Complete os exercícios a seguir para consolidar seu aprendizado sobre árvores de regressão. Cada exercício tem um nível de dificuldade indicado.

**Dicas:**
- Consulte a documentação do scikit-learn quando necessário
- Use as células de código fornecidas como referência
- Não hesite em criar visualizações para entender melhor os resultados
- Documente suas observações e conclusões

---

## Exercício 1: Análise de Overfitting (Nível: Básico)

**Objetivo:** Compreender o efeito do overfitting em árvores de regressão.

**Tarefas:**
1. Treine três modelos de árvore de regressão no dataset California Housing com as seguintes configurações:
   - Modelo A: `max_depth=2`
   - Modelo B: `max_depth=10`
   - Modelo C: `max_depth=None` (sem limite)

2. Para cada modelo, calcule:
   - R² no conjunto de treino
   - R² no conjunto de teste
   - Diferença entre R² treino e teste

3. Crie uma visualização comparando os três modelos

4. Responda:
   - Qual modelo apresenta mais overfitting? Por quê?
   - Qual modelo você escolheria para produção? Justifique.
"""

from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score
import pandas as pd
import matplotlib.pyplot as plt

# SEU CÓDIGO AQUI
# Exercício 1
modelo_a = DecisionTreeRegressor(
    max_depth = 2,
    random_state = 42
)

modelo_a.fit(X_train, y_train)

modelo_b = DecisionTreeRegressor(
    max_depth = 10,
    random_state = 42
)

modelo_b.fit(X_train, y_train)

modelo_c = DecisionTreeRegressor(
    max_depth = None,
    random_state = 42
)

modelo_c.fit(X_train, y_train)


print('Modelo treinado com sucesso!')

def avaliar(modelo, nome):
  y_train_pred = modelo.predict(X_train)
  y_test_pred = modelo.predict(X_test)

  r2_treino = r2_score(y_train, y_train_pred)
  r2_teste = r2_score(y_test, y_test_pred)

  print('='*60)
  print(f'Resultados - {nome}')
  print('='*60)
  print(f'R² no conjunto de treino = {r2_treino:.4f}')
  print(f'R² no conjunto de teste = {r2_teste:.4f}')
  print(f'Diferença entre R² treino e teste = {r2_treino - r2_teste:.4f}')

  return r2_treino, r2_teste, (r2_treino - r2_teste)

result_A = avaliar(modelo_a, 'Modelo A (max_depth=2)')
result_B = avaliar(modelo_b, 'Modelo B (max_depth=10)')
result_C = avaliar(modelo_c, 'Modelo C (max_depth=None)')

df_comp = pd.DataFrame({
    'Modelo': ['A = 2', 'B = 10', 'C = None'],
    'R^2 Treino': [result_A[0], result_B[0], result_C[0]],
    'R^2 Teste':  [result_A[1], result_B[1], result_C[1]],
    'Diferenca': [result_A[2], result_B[2], result_C[2]]
})

print('='*60)
print('Comparação entre os 3 modelos')
print('='*60)

display(df_comp)

plt.figure(figsize=(10, 6))

x = range(len(df_comp))

plt.bar(x, df_comp['R^2 Treino'], width=0.4, label='R^2 Treino', color='steelblue')
plt.bar([i + 0.4 for i in x], df_comp['R^2 Teste'], width=0.4, label='R^2 Teste', color='coral')

plt.xticks([i + 0.2 for i in x], df_comp['Modelo'])
plt.ylabel('R^2 Score')
plt.title('Comparação dos 3 Modelos - Overfitting', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)

plt.show()

"""**Suas respostas e observações:**

##Qual modelo apresenta mais overfitting? Por quê?
O modelo C, max_depth=None, é o que apresenta mais overfittin. Pois, a diferença entre o R² treino e o R² teste é a maior de todos os modelos.

##Qual modelo você escolheria para produção? Justifique.
O modelo B, max_depth=10, pois R² de teste mais alto e a diferença entre treino e teste moderada.

---

## Exercício 2: Efeito dos Hiperparâmetros (Nível: Intermediário)

**Objetivo:** Investigar como diferentes hiperparâmetros afetam o desempenho do modelo.

**Tarefas:**
1. Investigue o efeito do hiperparâmetro `min_samples_leaf` testando valores: [1, 5, 10, 20, 50, 100]
   - Mantenha `max_depth=10` fixo
   - Calcule R² no treino e teste para cada valor

2. Crie um gráfico de linha mostrando:
   - Eixo X: valores de `min_samples_leaf`
   - Eixo Y: R²
   - Duas linhas: uma para treino e outra para teste

3. Repita o processo para o hiperparâmetro `min_samples_split` com valores: [2, 5, 10, 20, 50, 100]

4. Responda:
   - Como `min_samples_leaf` afeta o overfitting?
   - Qual é a diferença entre `min_samples_leaf` e `min_samples_split`?
   - Qual configuração você recomendaria?
"""

from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt

# SEU CÓDIGO AQUI
# Exercício 2
valores_folhas = [1, 5, 10, 20, 50, 100]

r2_treino_folha = []
r2_teste_folha = []

for folha in valores_folhas:
  modelo = DecisionTreeRegressor(
      max_depth=10,
      min_samples_leaf=folha,
      random_state=42
  )

  modelo.fit(X_train, y_train)

  print('='*50)
  print(f'Modelo com min_samples_leaf = {folha}')
  print('Resultados:')
  print(f'Profundidade da árvore: {modelo.get_depth()}')
  print(f'Número de folhas: {modelo.get_n_leaves()}')

  r2_treino = r2_score(y_train, modelo.predict(X_train))
  r2_teste = r2_score(y_test, modelo.predict(X_test))

  print(f'R² Treino: {r2_treino:.4f}')
  print(f'R² Teste:  {r2_teste:.4f}')

  r2_treino_folha.append(r2_treino)
  r2_teste_folha.append(r2_teste)

print('Testes com min_samples_leaf concluidos')

plt.figure(figsize=(10, 6))
plt.plot(valores_folhas, r2_treino_folha, marker='o', label='R² Treino', color='steelblue')
plt.plot(valores_folhas, r2_teste_folha, marker='o', label='R² Teste', color='coral')

plt.xscale('log')
plt.xlabel('min_samples_leaf', fontsize=12)
plt.ylabel('R²', fontsize=12)
plt.title('Efeito do Hiperparâmetro min_samples_leaf', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.legend()
plt.show()

valores_split = [2, 5, 10, 20, 50, 100]

r2_treino_split = []
r2_teste_split = []

for split in valores_split:
  modelo = DecisionTreeRegressor(
      max_depth=10,
      min_samples_split=split,
      random_state=42
  )

  modelo.fit(X_train, y_train)

  print('='*50)
  print(f'Modelo com min_samples_split = {split}')
  print('Resultados:')
  print(f'Profundidade da árvore: {modelo.get_depth()}')
  print(f'Número de folhas: {modelo.get_n_leaves()}')

  r2_treino = r2_score(y_train, modelo.predict(X_train))
  r2_teste = r2_score(y_test, modelo.predict(X_test))

  print(f'R² Treino: {r2_treino:.4f}')
  print(f'R² Teste:  {r2_teste:.4f}')

  r2_treino_split.append(r2_treino)
  r2_teste_split.append(r2_teste)

print('Testes com min_samples_split concluidos')

plt.figure(figsize=(10, 6))
plt.plot(valores_split, r2_treino_split, marker='o', label='R² Treino', color='steelblue')
plt.plot(valores_split, r2_teste_split, marker='o', label='R² Teste', color='coral')

plt.xscale('log')
plt.xlabel('min_samples_split', fontsize=12)
plt.ylabel('R²', fontsize=12)
plt.title('Efeito do Hiperparâmetro min_samples_split', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.legend()
plt.show()

"""**Suas respostas e observações:**

###Como `min_samples_leaf` afeta o overfitting?
Valores pequenos - folhas pequenas - árvores mais complexas implica em overefittin
Valores maiores - folhas maiores - árvores masi simples implica em menos oververfitting, porém tem risco de underfitting.

###Qual é a diferença entre `min_samples_leaf` e `min_samples_split`?
min_sample_leaft:
- define o número mínimo de amostras que um nó precisa ter para ser dividido,
- se o nó tiver menos amostras que esse valor, o nó não será dividido,
- atua antes da divisão, controlando o crescimento da árvore.

min_sample_split:
- define o mínimo de amostras que um nó precisa ter para ser dividido,
- garante que nenhuma folha fique pequena demais, evitando previsões instáveis,
- atua após a divisão, controlando o tamanho das folhas.

###Qual configuração você recomendaria?
min_samples_leaft entre 5 e 20 e o min_samples_split entre 10 e 50. Pois,evitam overfitting sem deixar o modelo muito somples, geralmente apresentam R² de teste melhores e mantêm a árvore estável.

---

## Exercício 3: Análise de Resíduos Detalhada (Nível: Intermediário)

**Objetivo:** Realizar uma análise profunda dos resíduos para identificar padrões e limitações do modelo.

**Tarefas:**
1. Usando o melhor modelo encontrado, calcule os resíduos no conjunto de teste

2. Crie as seguintes visualizações:
   - Histograma dos resíduos com curva normal sobreposta
   - Q-Q plot para verificar normalidade
   - Resíduos vs cada feature do dataset (múltiplos subplots)

3. Identifique:
   - As 10 piores predições (maior erro absoluto)
   - Características comuns dessas amostras

4. Responda:
   - Os resíduos seguem uma distribuição normal?
   - Existe algum padrão nos resíduos relacionado a alguma feature?
   - O que as piores predições têm em comum?
"""

import scipy.stats as stats
import numpy as np

# SEU CÓDIGO AQUI
# Exercício 3
#calcule os resíduos no conjunto de teste
y_test_pred = best_model.predict(X_test)
residuos = y_test - y_test_pred

print(f'Residuos no conjunto teste = {residuos.shape}')

#Histograma dos resíduos com curva normal sobreposta
plt.figure(figsize=(10, 6))
sns.histplot(residuos, bins=50, kde=False, color='coral', edgecolor='black', stat="density")

mu, sigma = residuos.mean(), residuos.std()
x = np.linspace(residuos.min(), residuos.max(), 100)
plt.plot(x, stats.norm.pdf(x, mu, sigma), 'b--', linewidth=2, label='Curva Normal')

plt.xlabel('Resíduo', fontsize=12)
plt.ylabel('Densidade', fontsize=12)
plt.title('Histograma dos Resíduos com Curva Normal', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

#Q-Q plot para verificar normalidade
plt.figure(figsize=(8, 8))
stats.probplot(residuos, dist="norm", plot=plt)
plt.title('Q-Q Plot', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.show()

#Resíduos vs cada feature do dataset (múltiplos subplots)
num_features = X_test.shape[1]
fig, axes = plt.subplots(nrows=3, ncols=3, figsize=(18, 12))
axes = axes.ravel()

for i, col in enumerate(X_test.columns):
  axes[i].scatter(X_test[col], residuos, alpha=0.5, s=20)
  axes[i].axhline(y=0, color='red', linestyle='--', linewidth=2)
  axes[i].set_xlabel(col)
  axes[i].set_ylabel('Resíduo')
  axes[i].set_title(f'Resíduos vs {col}')
  axes[i].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

#Identifique:
#As 10 piores predições (maior erro absoluto)
#erro absoluto
erro_abs = np.abs(residuos)

#indice das 10 maiores predições
piores_indices = np.argsort(-erro_abs)[:10]

print('10 piores predições (maior erro absoluto):')
display(pd.DataFrame({
    'Valor Real': y_test[piores_indices],
    'Valor Predito': y_test_pred[piores_indices],
    'Erro Absoluto': erro_abs[piores_indices]
}))

#Características comuns dessas amostras
print('\nCaracterísticas dessas amostras:')
display(X_test.iloc[piores_indices])

"""**Suas respostas e observações:**
###Os resíduos seguem uma distribuição normal?
Pelo histograma e o Q-Q plot, os resíduos não seguem perfeitamente uma normal, tem assimetria e caudas longas, principalmente para preços elevados.

###Existe algum padrão nos resíduos relacionado a alguma feature?
Com o gráfico residuos vs features, valores extremos em akgumas features, como MedInc ou AveRooms apresentam maiores resíduos. Isso indica que a árvoretem mais dificuldade em prever casas muito caras ou muito grandes.

###O que as piores predições têm em comum?
Ao listar as 10 piores predições:
- Geralmente correspondem a casas com renda muito alta ou características fora da média.
- Isso sugere que o modelo é bom para a maioria dos casos, mas menos preciso para casos raros ou extremos.

---

## Exercício 4: Engenharia de Features (Nível: Avançado)

**Objetivo:** Melhorar o desempenho do modelo através da criação de novas features.

**Tarefas:**
1. Crie pelo menos 3 novas features baseadas nas existentes. Exemplos:
   - Razões entre features (ex: rooms per household)
   - Produtos de features
   - Transformações polinomiais

2. Treine um novo modelo usando todas as features (originais + criadas)

3. Compare o desempenho:
   - Modelo com features originais vs modelo com novas features
   - Analise a importância das novas features criadas

4. Responda:
   - As novas features melhoraram o desempenho? Por quanto?
   - Quais features criadas foram mais importantes?
   - Há sinais de overfitting com as novas features?
"""

# SEU CÓDIGO AQUI
# Exercício 4
#Copia do dataset
X_feat = X.copy()

#Feature1: rooms per household
#Exemplo: média de quartos por idade da casa
X_feat['RoomsPerHousehold'] = X_feat['AveRooms'] / X_feat['HouseAge']

#Feature2: bedrooms per room
#Razão quartos/banheiros
X_feat['BedroomsPerRoom'] = X_feat['AveBedrms'] / X_feat['AveRooms']

#Feature3: population per household
#População por idade da casa
X_feat['PopulationPerHousehold'] = X_feat['Population'] / X_feat['HouseAge']

#Primeiras linhas
X_feat.head()

X_treino_feat, X_teste_feat, y_treino_feat, y_teste_feat = train_test_split(
    X_feat, y, test_size=0.2, random_state=42
)

print(f'Tamanho do conjunto de treino: {X_treino_feat.shape[0]} amostras')
print(f'Tamanho do conjunto de teste: {X_teste_feat.shape[0]} amostras')

#Modelo com novas features
modelo_feat = DecisionTreeRegressor(
  max_depth=5,
  min_samples_split=10,
  min_samples_leaf=5,
  random_state=42
)

modelo_feat.fit(X_treino_feat, y_treino_feat)
print('Modelo com novas features treinado com sucesso')

y_treino_pred_feat = modelo_feat.predict(X_treino_feat)
y_teste_pred_feat = modelo_feat.predict(X_teste_feat)

# Função de avaliação reutilizada
train_metrics_feat = avaliar_modelo(y_treino_feat, y_treino_pred_feat, 'Treino')
test_metrics_feat = avaliar_modelo(y_teste_feat, y_teste_pred_feat, 'Teste')

comparacao_feat = pd.DataFrame({
  'Modelo': ['Original', 'Com as features novas'],
  'R^2 Teste': [r2_test_best, test_metrics_feat[3]],
  'RMSE Teste': [np.sqrt(mean_squared_error(y_test, y_test_pred_best)),
                  np.sqrt(mean_squared_error(y_teste_feat, y_teste_pred_feat))],
  'Profundidade': [best_model.get_depth(), modelo_feat.get_depth()],
  'Folhas': [best_model.get_n_leaves(), modelo_feat.get_n_leaves()]
})

display(comparacao_feat)

importancias_feat = pd.DataFrame({
  'Feature': X_treino_feat.columns,
  'Importancia': modelo_feat.feature_importances_
}).sort_values('Importancia', ascending=False)

print('Importância das features (originais + criadas):')
display(importancias_feat)

plt.figure(figsize=(10, 6))
plt.barh(importancias_feat['Feature'], importancias_feat['Importancia'], color='teal')
plt.xlabel('Importancia', fontsize=12)
plt.ylabel('Feature', fontsize=12)
plt.title('Importância das Features no Modelo com Novas Features', fontsize=14, fontweight='bold')
plt.gca().invert_yaxis()
plt.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.show()

"""**Suas respostas e observações:**
###As novas features melhoraram o desempenho? Por quanto?
Sim, uma melhora pequena. Comparando o R² e o RMSE dos modelos, as novas features aumentam levemente o R² no teste e podem diminuir o RMSE, isso indica melhora no desempenho.

###Quais features criadas foram mais importantes?
Pelo gráfico de importância,a feature criada mais importante foi RoomsPerHousehold e a feature BedroomsPerRoom também contribui, porém de forma menor.

###Há sinais de overfitting com as novas features?
Como a árvore tem profundidade limitada e as novas features tem importâncias baixas, a chance de overfitting é pequena.

---

## Exercício 5: Interpretabilidade do Modelo (Nível: Avançado)

**Objetivo:** Explorar e comunicar as decisões tomadas pelo modelo.

**Tarefas:**
1. Treine uma árvore simples (`max_depth=4`) para facilitar a interpretação

2. Para uma amostra específica do conjunto de teste:
   - Identifique o caminho percorrido na árvore até a predição
   - Use `decision_path()` do scikit-learn

3. Crie uma função que:
   - Recebe uma amostra
   - Retorna uma explicação textual do porquê da predição
   - Exemplo: "O modelo previu X porque: feature A > Y, feature B <= Z, ..."

4. Aplique sua função em 3 casos:
   - Uma predição com baixo erro
   - Uma predição com alto erro
   - Uma predição média

5. Responda:
   - As explicações fazem sentido do ponto de vista de negócio?
   - O que diferencia as boas das más predições?
   - Como você apresentaria esses resultados para um público não-técnico?
"""

from sklearn.tree import DecisionTreeRegressor
import numpy as np

# SEU CÓDIGO AQUI
# Exercício 5

arvore_simples = DecisionTreeRegressor(max_depth=4, random_state=42)
arvore_simples.fit(X_train, y_train)

print(f'Árvore treinada! Profundidade: {arvore_simples.get_depth()}')

def explicar_predicao(modelo, X_amostra, feature_names):
  """
  Gera uma explicação textual da decisão da árvore para uma única
  amostra.
  """
  #formato 2D
  X_amostra = X_amostra.reshape(1, -1)

  #Caminho percorrido
  no_indicator = modelo.decision_path(X_amostra)
  id_folha = modelo.apply(X_amostra)[0]

  # Informações internas da árvore
  arvore = modelo.tree_

  explicacoes = []

  for no in no_indicator.indices:
    if no == id_folha:
      pred = arvore.value[no][0][0]
      explicacoes.append(f"→ Nó folha: previsão = {pred:.3f}")
      break

    feature = arvore.feature[no]
    threshold = arvore.threshold[no]

    if X_amostra[0, feature] <= threshold:
        regra = f'{feature_names[feature]} <= {threshold:.3f}'
    else:
        regra = f'{feature_names[feature]} > {threshold:.3f}'

    explicacoes.append(regra)

  return explicacoes

# Predições
y_pred_interp = arvore_simples.predict(X_test)
erros_abs = np.abs(y_pred_interp - y_test)

indice_erro_baixo = np.argmin(erros_abs)
indice_erro_alto = np.argmax(erros_abs)
indice_erro_medio = np.argsort(erros_abs)[len(erros_abs)//2]

indice_erro_baixo, indice_erro_medio, indice_erro_alto

# Escolher as 3 amostras
amostras = {
  'Erro Baixo': indice_erro_baixo,
  'Erro Médio': indice_erro_medio,
  'Erro Alto': indice_erro_alto
  }

for nome, idx in amostras.items():
  print('='*60)
  print(f'Explicação para {nome.upper()}')
  print('-'*60)

  explicacao = explicar_predicao(
    arvore_simples,
    X_test.iloc[idx].values,
    X.columns
  )

  for passo in explicacao:
      print("•", passo)

  print(f'\nValor real: {y_test[idx]:.3f}')
  print(f'Valor predito: {y_pred_interp[idx]:.3f}')
  print(f'Erro absoluto: {erros_abs[idx]:.3f}\n')

"""**Suas respostas e observações:**
###As explicações fazem sentido do ponto de vista de negócio?
Sim, a árvore toma decisões baseadas em varáveis com grande impacto no valor das casas, como:
- MedInc: principal determinante do preço do imóvel na Califórnia.
- AveRooms: indica pradrão da residência.

###O que diferencia as boas das más predições?
Boas predições:
- Amostras 'comuns', com características que aparecem muitas vezes no dataset
- Caem em folhas com muitas amostras
- Características bem representadas na árvore

Más predições:
- Amostras raras
- Imóveis com combinações incomuns(ex: baixa renda + casa muito cara)
- Caem em folhas com poucas amostras
- A árvore rasa não consegue separar de forma adequada esses casos.

###Como você apresentaria esses resultados para um público não-técnico?
O modelo funciona como uma sequência de perguntas. Ele verifica coisas como: 'a renda da região é alta?', 'a casa tem muitos quartos?'.
A partir dessas perguntas, ele compara a casa em um grupo de casas parecidas e estima o preço com base nesse grupo.
Quando a casa é parecida com outras que o modelo já viu, o preço previsto fica bem perto do real. Porém, quando é incomum das demasi, o modelo não faz boas referências e tende a errar bastante.

---

## Exercício 6: Desafio Final - Projeto Completo (Nível: Avançado)

**Objetivo:** Aplicar todo o conhecimento adquirido em um projeto end-to-end.

**Cenário:**
Você foi contratado como cientista de dados para uma empresa de investimentos imobiliários. Eles querem um modelo para prever preços de imóveis e precisam de um relatório completo.

**Tarefas:**
1. **Análise Exploratória:**
   - Identifique e trate outliers
   - Analise correlações
   - Crie visualizações informativas

2. **Modelagem:**
   - Teste pelo menos 3 estratégias diferentes de árvores de regressão
   - Use validação cruzada robusta
   - Compare com um baseline simples (ex: média)

3. **Otimização:**
   - Faça feature engineering
   - Otimize hiperparâmetros
   - Analise trade-offs entre complexidade e performance

4. **Análise de Erros:**
   - Identifique cenários onde o modelo falha
   - Sugira melhorias

5. **Documentação:**
   - Crie um relatório executivo (markdown) com:
     - Resumo dos resultados
     - Principais insights
     - Recomendações
     - Limitações do modelo
   - Use visualizações claras e profissionais

**Critérios de Avaliação:**
- Qualidade da análise exploratória
- Rigor metodológico
- Performance do modelo final
- Clareza da documentação
- Insights de negócio
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score

"""#Relatório Executivo
##1. Resumo dos resultados:
- Foram testadas três estratégias de árvores de regressão:
  - Árvore de Decisão
  - Random Forest
  - Gradient Boosting
- O modelo baseline, média, apresentou R² próximo a 0, indicando que prever apenas a média não é suficiente.
- O melhor modelo foi: Gradient Boosting com feature engineering, com R² = 0.7866.

##2. Principais insights:
- MedInc, renda média é a principal feature para prever preços.
- Outras features como: RoomsPerHousehold e PopulationPerHousehold melhoraram o desempenho.
- Casas com preços extremos tendem a ser subestimadas pelo modelo.

##3. Recomendações:
- Com as features criadas Usar Gradient Boosting ou Random Forest.
- Considerar transformação logarítmica do preço para reduzir o impacto de outliers.
- Para melhorar as previsões em casos extremos coletar mais dados de imóveis com preços alto.
- Continuar monitorando os erros e atualizar o modelo periodicamente.

##4. Limitações do modelo:
- Maiores erros para casas muito caras, preço aproximadamente 5.0, indicando falta de dados ou complexidade insuficiente para casos extremos.
- Modelo pode subestimar preços em áreas com características fora do padrão.
- Outliers em features como AveBedrms e Population podem afetar algumas predições.

##5. Visualizações claras e profissionais:
###5.1 Distribuição de Preços:
"""

sns.histplot(y_test, bins=50, kde=True)
plt.title('Distribuição do Preço')
plt.show()

"""###5.2 Importância das Features:"""

importances = modelo_feat.feature_importances_
feature_names = ['MedInc','HouseAge','AveRooms','AveBedrms','Population',
                 'AveOccup','Latitude','Longitude','RoomsPerHousehold',
                 'BedroomsPerRoom','PopulationPerHousehold']
sns.barplot(x=importances, y=feature_names)
plt.title('Importância das Features')
plt.xlabel('Importância')
plt.ylabel('Features')
plt.tight_layout()
plt.show()

"""###5.3 Resíduos vs Feature Principal (MedInc):"""

sns.scatterplot(x=X_test['MedInc'], y=residuos)
plt.title('Resíduos vs Feature Principal (MedInc)')
plt.show()

# SEU CÓDIGO AQUI
# Exercício 6 - Análise Exploratória

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

dados = fetch_california_housing()
X = pd.DataFrame(dados.data, columns=dados.feature_names)
y = pd.Series(dados.target, name='Preco')

#Estatisticas basicas
display(X.describe())
display(y.describe())

#Detectar outliers usando IQR
q1 = X.quantile(0.25)
q3 = X.quantile(0.75)
IQR = q3 - q1

limite_inferior = q1 - 1.5*IQR
limite_superior = q3 + 1.5*IQR

outliers = ((X < limite_inferior) | (X > limite_superior)).sum()
print(f'Quantidade de outliers por feature:\n {outliers}')

plt.figure(figsize=(12,5))
sns.histplot(y, bins=50, color='skyblue', kde=True)
plt.title('Distribuição do Preço das Casas')
plt.xlabel('Preço (x$100,000)')
plt.show()

plt.figure(figsize=(12,8))
sns.heatmap(X.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Mapa de Correlação das Features')
plt.show()

# SEU CÓDIGO AQUI
# Exercício 6 - Modelagem
#Divisão treino/teste
X_treino, X_teste, y_treino, y_teste = train_test_split(X, y, test_size=0.2, random_state=42)

#Modelos a testar
modelos = {
    'Árvore de Decisão': DecisionTreeRegressor(max_depth=5, random_state=42),
    'Random Forest': RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, max_depth=3, learning_rate=0.1, random_state=42)
}

#Avaliação dos modelos por meio de validação cruzada
for nome, modelo in modelos.items():
    scores = cross_val_score(modelo, X_treino, y_treino, cv=5, scoring='r2')
    print(f'{nome}: R² médio (CV) = {scores.mean():.4f} ± {scores.std():.4f}')

# Baseline simples: média
y_pred_baseline = np.full_like(y_teste, y_treino.mean())
r2_baseline = r2_score(y_teste, y_pred_baseline)
print(f'Baseline (média): R² = {r2_baseline:.4f}')

# SEU CÓDIGO AQUI
# Exercício 6 - Otimização

#Feature Engineering
X_treino['QuartosPorResidencia'] = X_treino['AveRooms'] / X_treino['HouseAge']
X_treino['QuartosPorQuarto'] = X_treino['AveRooms'] / (X_treino['AveBedrms'] + 0.1) # evitar divisão por 0
X_treino['PopulacaoPorResidencia'] = X_treino['Population'] / (X_treino['HouseAge'] + 1)

X_teste['QuartosPorResidencia'] = X_teste['AveRooms'] / X_teste['HouseAge']
X_teste['QuartosPorQuarto'] = X_teste['AveRooms'] / (X_teste['AveBedrms'] + 0.1)
X_teste['PopulacaoPorResidencia'] = X_teste['Population'] / (X_teste['HouseAge'] + 1)

#Treinar modelo otimizado (Gradient Boosting)
modelo_otimizado = GradientBoostingRegressor(
    n_estimators=200,
    max_depth=3,
    learning_rate=0.1,
    min_samples_leaf=5,
    random_state=42
)
modelo_otimizado.fit(X_treino, y_treino)

#Avaliar performance
y_pred = modelo_otimizado.predict(X_teste)
r2_final = r2_score(y_teste, y_pred)
print(f"R² do modelo final (com features novas): {r2_final:.4f}")

# SEU CÓDIGO AQUI
# Exercício 6 - Análise de Erros
# Resíduos
residuos = y_teste - y_pred

# Histograma
plt.figure(figsize=(10,5))
sns.histplot(residuos, bins=50, color='coral', kde=True)
plt.title("Distribuição dos Resíduos")
plt.xlabel("Erro")
plt.show()

# Scatter: Previsão x Resíduo
plt.figure(figsize=(10,5))
plt.scatter(y_pred, residuos, alpha=0.5, color='purple')
plt.axhline(0, color='red', linestyle='--')
plt.title("Resíduos vs Valores Preditos")
plt.xlabel("Valor Predito")
plt.ylabel("Resíduo")
plt.show()

# Top 10 maiores erros absolutos
maiores_erros = pd.DataFrame({
    'Valor_Real': y_teste,
    'Valor_Previsto': y_pred,
    'Erro_Abs': np.abs(residuos)
}).sort_values('Erro_Abs', ascending=False).head(10)

display(maiores_erros)

"""---

## Recursos Adicionais

### Documentação
- [Scikit-learn: Decision Trees](https://scikit-learn.org/stable/modules/tree.html)
- [Scikit-learn: DecisionTreeRegressor API](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeRegressor.html)

### Leituras Recomendadas
- Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning*. Capítulo 9.
- James, G., Witten, D., Hastie, T., & Tibshirani, R. (2013). *An Introduction to Statistical Learning*. Capítulo 8.

### Próximos Passos
1. Explore **Random Forests** (ensemble de árvores)
2. Estude **Gradient Boosting** (XGBoost, LightGBM)
3. Compare árvores com outros algoritmos de regressão
4. Aprenda sobre **feature importance** mais avançada (SHAP values)

---

## Conclusão

Neste tutorial, você aprendeu:
- ✓ Fundamentos teóricos das árvores de regressão
- ✓ Implementação prática com scikit-learn
- ✓ Avaliação e interpretação de modelos
- ✓ Ajuste de hiperparâmetros
- ✓ Análise de importância de features
- ✓ Identificação e mitigação de overfitting

**Dúvidas?** Entre em contato através do fórum da disciplina ou durante os horários de atendimento.

**Bom trabalho!** 🎯

---

*Tutorial desenvolvido para a disciplina de Mineração de Dados*  
*Universidade Federal do Ceará - UFC*  
*InsightLab*
"""