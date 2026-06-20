# Deep Q-Network (DQN) — Lunar Lander

Implementação **do zero** de um agente DQN para o ambiente `LunarLander-v3` do
[Gymnasium](https://gymnasium.farama.org/). Apenas a rede neural usa um framework de deep
learning (PyTorch); o laço de treinamento, o cálculo do erro de Bellman, o *experience replay*
e a *target network* são escritos à mão — nenhuma biblioteca de RL pronta abstrai o
treinamento. Todo o código executável e as curvas estão em
[`lunar_lander.ipynb`](lunar_lander.ipynb).

---

## 1. Compreensão do ambiente

### (a) Variáveis de estado

O estado é um vetor de **8 dimensões** (`Box`, `float32`). As seis primeiras são contínuas; as
duas últimas, binárias. Os intervalos abaixo são os limites declarados pelo
`observation_space`:

| # | Variável | Significado físico | Intervalo |
|---|----------|--------------------|-----------|
| 0 | `x` | Posição horizontal; `0` é o centro da plataforma de pouso | `[-2.5, 2.5]` |
| 1 | `y` | Posição vertical; `0` ≈ altura da plataforma, positivo para cima | `[-2.5, 2.5]` |
| 2 | `vx` | Velocidade horizontal | `[-10, 10]` |
| 3 | `vy` | Velocidade vertical (negativa = caindo) | `[-10, 10]` |
| 4 | `θ` | Ângulo do módulo em radianos (`0` = nivelado) | `[-2π, 2π]` |
| 5 | `ω` | Velocidade angular | `[-10, 10]` |
| 6 | `leg_L` | Perna esquerda tocando o solo (contato) | `{0, 1}` |
| 7 | `leg_R` | Perna direita tocando o solo (contato) | `{0, 1}` |

Os limites das seis variáveis contínuas são *bounds* de recorte do espaço de observação; na
prática a dinâmica do Box2D mantém os valores típicos bem dentro dessa faixa. As posições são
normalizadas em relação ao tamanho da tela e ao centro da plataforma, que fica sempre em
`(0, 0)`.

### (b) Ações disponíveis

Espaço de ação **discreto com 4 opções** (`Discrete(4)`):

| Ação | Efeito físico |
|------|---------------|
| `0` | Não fazer nada (sem propulsão) |
| `1` | Acionar o motor de orientação **esquerdo** — empurra o módulo para a direita e o gira |
| `2` | Acionar o motor **principal** (inferior) — empuxo para cima, contra a gravidade |
| `3` | Acionar o motor de orientação **direito** — empurra o módulo para a esquerda e o gira |

Apenas um motor é acionado por passo. O motor principal controla a descida; os laterais
controlam horizontal e ângulo.

### (c) Função de recompensa

A recompensa por passo é uma soma de termos de *shaping* mais eventos terminais:

**Geram recompensa positiva**
- Aproximar-se da plataforma (menor distância ao ponto `(0,0)`).
- Reduzir a velocidade (descida e horizontal mais lentas).
- Manter o módulo nivelado (menor `|θ|`).
- Cada perna que toca o solo: **+10**.
- Pousar e ficar em repouso (episódio bem-sucedido): **+100**.

**Geram penalização**
- Afastar-se da plataforma, ganhar velocidade ou inclinar-se.
- Consumo de combustível: **−0,3 por frame** com o motor principal, **−0,03 por frame** com
  um motor lateral. Isso pune voar/pairar indefinidamente.
- Colidir/cair (crash): **−100**.

O *shaping* baseado em distância/velocidade/ângulo dá um gradiente denso de aprendizado a cada
passo, enquanto os eventos de ±100 e os +10 das pernas definem o objetivo final. Um episódio
bem pousado costuma somar entre **+200 e +300**.

### (d) Condições de término

Distinguimos **terminação** (estado terminal do MDP, `terminated=True`) de **truncamento**
(corte por tempo, `truncated=True`):

- **Terminação** quando ocorre qualquer um:
  1. o módulo **colide** (o corpo toca o solo) → recompensa **−100**;
  2. o módulo **sai da tela** (`|x| > 1`) → fim do episódio;
  3. o corpo **fica em repouso** (Box2D "adormecido": não se move e não colide) — caso do
     pouso bem-sucedido.
- **Truncamento**: o episódio atinge o **limite de 1000 passos**.

A distinção importa para o alvo de Bellman: só usamos `(1 − done)` quando o estado é
*terminal de fato* (`terminated`), não quando o episódio é apenas truncado por tempo — caso
contrário descartaríamos indevidamente o valor de continuação de estados não terminais.

### (e) "Pousar com sucesso" e critério de desempenho

Pousar com sucesso = trazer o módulo ao **repouso sobre a plataforma**, com as duas pernas em
contato, gastando pouco combustível e sem colidir; isso rende a recompensa terminal de +100 e
um retorno de episódio tipicamente ≥ 200.

O critério de **aprendizado** adotado é o oficial do ambiente: o agente é considerado treinado
quando atinge **recompensa média ≥ 200 ao longo de 100 episódios consecutivos**
(`reward_threshold = 200`). Uma média sobre 100 episódios — e não um único episódio bom —
garante que o desempenho é consistente, não sorte pontual.

### (f) Por que métodos tabulares não se aplicam

Um método tabular guarda um valor `Q(s, a)` por par estado-ação numa tabela, o que exige um
conjunto de estados **finito e enumerável**. No Lunar Lander seis das oito variáveis são
**contínuas** (`float`): o espaço de estados é incontável e o agente praticamente **nunca
revisita exatamente o mesmo estado**. Uma tabela seria infinita e quase sempre consultaria
células nunca preenchidas.

Discretizar as seis dimensões contínuas esbarra na **maldição da dimensionalidade** (o número
de células cresce exponencialmente com o número de dimensões) e, pior, **destrói a
generalização**: células vizinhas são tratadas como independentes, então o que se aprende num
estado não ajuda em estados parecidos. A **aproximação de função** com uma rede neural resolve
ambos: parametriza `Q(s, a)` por pesos compartilhados que **generalizam** suavemente para
estados nunca vistos — exatamente o que a continuidade do espaço exige.

---

## 2. Implementação do agente DQN

### (a) Arquitetura da rede neural e a seed

A rede é um **perceptron multicamadas (MLP)** que mapeia um estado para um Q-valor por ação:

```
entrada(8)  →  Linear(8, 128)  → ReLU
            →  Linear(128, 128) → ReLU
            →  Linear(128, 4)   → (linear, sem ativação)
```

Decisões e justificativas:

- **Dimensão de entrada = 8** e **de saída = 4**: coerentes com o estado (8 variáveis) e o
  espaço de ações (4) do Lunar Lander. A saída produz **todos** os Q-valores de uma vez, o que
  torna baratos o `argmax` (escolha da ação) e o `max` (alvo de Bellman) — só uma passagem pela
  rede por estado.
- **Duas camadas ocultas de 128 com ReLU**: capacidade suficiente para a relação não trivial
  entre estado e valor, sem exagerar (rede maior treina mais devagar e instabiliza). ReLU dá
  não linearidade barata e bom fluxo de gradiente.
- **Saída linear**: Q-valores são números reais sem limite superior/inferior; qualquer ativação
  saturante (sigmoid/tanh) ou ReLU na saída limitaria indevidamente o alvo de Bellman.
- **Otimizador Adam (`lr = 5e-4`)**, **`γ = 0.99`**, **loss de Huber (`smooth_l1`)** e
  **clip de gradiente em 10**: Adam é robusto a escalas de gradiente; γ alto valoriza o pouso
  futuro; Huber é menos sensível a TD-errors grandes que o erro quadrático, e o clip evita
  passos explosivos — três escolhas que estabilizam o treino.

**Seed fixada (`seed = 0`).** A seed inicializa de forma determinística (i) os pesos da rede,
(ii) a amostragem aleatória do *replay*, (iii) a exploração ε-greedy e (iv) o `reset` do
ambiente. Sem fixá-la, duas execuções da *mesma* configuração produziriam curvas diferentes, e
não seria possível saber se uma diferença de desempenho veio da mudança de configuração ou
apenas do acaso. Fixar a seed (e usar CPU, determinística para esta rede) torna os experimentos
**reproduzíveis** e a comparação da Seção 3 **justa** — todas as configurações partem da mesma
inicialização e veem a mesma sequência de aleatoriedade.

### (b) Loop de treinamento (do zero)

O laço, implementado à mão em `train`, segue o ciclo padrão de DQN:

1. **Interação**: a cada passo, escolher ação ε-greedy, executar no ambiente e observar
   `(s, a, r, s', terminated)`.
2. **Alvo de Bellman**: `y = r + γ · maxₐ' Q̄(s', a') · (1 − terminated)`.
3. **Loss**: erro de Bellman via Huber entre `Q(s, a)` (rede online) e `y`.
4. **Atualização dos pesos**: `optimizer.zero_grad()` → `loss.backward()` → clip de gradiente
   → `optimizer.step()` atualiza **apenas a rede online**.
5. **Target network**: *soft update* `Q̄ ← (1−τ)·Q̄ + τ·Q` (τ = 1e-3).
6. **Exploração**: ε decai multiplicativamente (1.0 → 0.01) a cada episódio.

### (c) Experience replay e target network — por que são necessários

**Experience replay.** Um buffer circular guarda as transições passadas; cada atualização usa
um **minibatch aleatório** dele.
- *O que resolve:* (1) **quebra a correlação temporal** entre passos consecutivos — SGD assume
  amostras aproximadamente i.i.d., e trajetórias sequenciais violam isso fortemente;
  (2) **eficiência amostral** — cada transição é reutilizada em vários updates; (3) **suaviza a
  distribuição** de treino, evitando que a rede esqueça o que aprendeu há pouco.
- *Sem ele:* as atualizações usam amostras altamente correlacionadas e fortemente não
  estacionárias; a rede passa a perseguir a trajetória mais recente, o treino oscila e
  frequentemente **diverge**, além de desperdiçar dados.

**Target network.** Uma cópia da rede (`Q̄`), atualizada lentamente, fornece o alvo de Bellman.
- *O que resolve:* o alvo `r + γ·maxₐ' Q̄(s', a')` deixa de depender da rede que está sendo
  atualizada **no mesmo passo**. Isso **desacopla o alvo do parâmetro otimizado** e quebra o
  laço de realimentação em que mexer nos pesos muda imediatamente o próprio alvo — uma das
  causas centrais da instabilidade (a "tríade mortal": aproximação de função + bootstrapping +
  off-policy).
- *Sem ela:* o alvo é "móvel" e se desloca a cada atualização junto com `Q`; a rede persegue um
  alvo que foge, o que amplifica a superestimação dos Q-valores e leva a **oscilação ou
  divergência**.

A Seção 3 mede esses dois efeitos empiricamente.

---

## 3. Análise comparativa de configurações

Comparamos três configurações, **idênticas em tudo** exceto o componente sob teste, com a
**mesma seed (`0`)** para que qualquer diferença seja atribuível ao componente, não ao acaso:

1. **DQN completo** — *experience replay* + *target network*.
2. **Sem target network** — o alvo de Bellman usa a própria rede online.
3. **Sem experience replay** — aprende apenas da última transição (DQN *online* puro).

As curvas de aprendizado (recompensa por episódio e média móvel de 100) estão no
[notebook](lunar_lander.ipynb), seção 9.

### Resultados (700 episódios por configuração, `seed = 0`)

| Configuração | Resolveu? | Melhor média(100) | Média(100) final |
|--------------|-----------|-------------------|------------------|
| DQN completo (replay + target) | **Sim**, no episódio **580** | **255,6** | 252,9 |
| Sem target network | Sim, no episódio 585 | 213,8 | 189,6 |
| Sem experience replay | **Não** | 21,2 | 6,2 |

Avaliando a política do DQN completo de forma **gulosa** (`ε = 0`) em 10 episódios com seeds
**não vistas no treino**, obtém-se **258,2 ± 38,3** de recompensa média — bem acima do
critério de 200, o que confirma que a rede **generaliza** para estados novos, e não apenas
memorizou as trajetórias de treino.

### Interpretação

**Experience replay é decisivo.** Sem ele o agente **nunca resolve** o ambiente: a média de
100 episódios fica presa em torno de zero (melhor valor 21,2) durante todo o treino. As curvas
mostram episódios bons isolados (alguns acima de 200), mas nenhuma política estável. A causa é
exatamente a prevista na Seção 2(c): aprender de uma transição por vez usa amostras altamente
**correlacionadas** e **não estacionárias** — cada gradiente puxa a rede na direção do último
passo e desfaz o aprendizado anterior, sem nunca reaproveitar experiências. É a diferença entre
treinar e não treinar; o componente é **necessário**, não opcional.

**A target network atua como estabilizador.** Aqui o resultado é mais sutil e vale registrar
com honestidade: a versão *sem* target network **também atinge 200** (episódio 585), quase no
mesmo tempo do DQN completo. Isso acontece porque usamos *soft update* (`τ = 1e-3`), que já
mantém o alvo quase fixo, e porque os demais estabilizadores (replay, loss de Huber, clip de
gradiente, decaimento lento de ε) absorvem boa parte da instabilidade. O papel da target
network aparece na **estabilidade e na manutenção do desempenho**: o DQN completo continua
subindo após resolver e termina em **252,9**, enquanto a versão sem target network atinge o
pico (213,8) e depois **regride para 189,6** — exatamente o tipo de oscilação causado por
perseguir um alvo móvel. Na curva da média móvel, a configuração sem target network tem
variância visivelmente maior e quedas bruscas no meio do treino. Ou seja: para *este* ambiente
e conjunto de estabilizadores ela não é estritamente indispensável, mas **remove robustez** —
sem ela o treino fica mais ruidoso e o agente não sustenta a política convergida.

**Conclusão.** Os dois componentes atacam problemas diferentes da "tríade mortal". O
*experience replay* resolve a **dependência estatística** das amostras e a eficiência de dados
— sem ele, não há convergência. A *target network* resolve o **alvo móvel** do bootstrapping —
sem ela, a convergência ainda pode ocorrer com bons estabilizadores, mas perde estabilidade e
desempenho sustentado. O DQN completo combina os dois e é o único que **converge de forma
estável e mantém o melhor desempenho** (≈ 253 de média ao final).

---

## Como reproduzir

```sh
uv sync
uv run --with jupyter jupyter lab lunar_lander.ipynb   # abrir e executar
# ou executar de ponta a ponta:
uv run --with jupyter jupyter nbconvert --to notebook --execute --inplace lunar_lander.ipynb
```

As dependências (`torch`, `gymnasium[box2d]`, `matplotlib`) estão fixadas em `pyproject.toml`
e `uv.lock`. Todos os experimentos usam `seed = 0` e rodam em CPU, o que torna os resultados
reproduzíveis.
