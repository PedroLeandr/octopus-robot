# Simulador de uma secção de tentáculo

A secção tem seis vértebras, com a primeira fixa à base, e cinco dobradiças passivas. As dobradiças permitem movimento no plano XZ, com a gravidade na direção −Z. Um único atuador de posição desloca a representação linear de um tambor de raio constante. O seu deslocamento equivale ao raio do tambor vezes o ângulo e altera o percurso dos dois tendões espaciais em sentidos opostos. Os cabos transmitem tração acima do comprimento de repouso e ficam frouxos abaixo dele.

## Instalação e execução

Executar a partir da raiz do repositório, no PowerShell, com Python 3.10 ou superior:

```powershell
python -m venv simulation/.venv
simulation/.venv/Scripts/python.exe -m pip install -r simulation/requirements.txt
simulation/.venv/Scripts/python.exe -m simulation.test validate
simulation/.venv/Scripts/python.exe -m simulation.test manual
```

Na janela do MuJoCo, as setas esquerda e direita ajustam a posição do servo. Espaço centra o servo e R repõe a secção e sorteia outro alvo. A esfera laranja é o alvo e o ponto amarelo marca a ponta. Use o rato para rodar e aproximar a vista. Para iniciar com um alvo específico, acrescente `--target X Y Z`, em metros, ao comando manual. Para uma demonstração automática de seis segundos, acrescente `--demo --seconds 6`.

## Treino e comparação

```powershell
simulation/.venv/Scripts/python.exe -m simulation.train --steps 150000
simulation/.venv/Scripts/python.exe -m simulation.test evaluate --episodes 100
simulation/.venv/Scripts/python.exe -m simulation.test evaluate --episodes 100 --model simulation/checkpoints/<execucao>/best_model.zip
simulation/.venv/Scripts/python.exe -m simulation.test play
simulation/.venv/Scripts/tensorboard.exe --logdir simulation/logs --host 127.0.0.1
```

Substitua `<execucao>` pela pasta indicada no fim do treino. Cada execução guarda o melhor modelo por recompensa média de validação, o modelo final e checkpoints periódicos. O modo `play` usa o melhor modelo da execução mais recente por omissão e aceita `--model`. O modo `evaluate` usa as mesmas sementes e alvos para os dois controladores. Acrescente `--output resultados.json` para guardar as métricas.

Abra `http://127.0.0.1:6006` para acompanhar os gráficos de recompensa, duração dos episódios e taxa de sucesso no TensorBoard. O controlador convencional combina uma tabela de posições de equilíbrio com correção proporcional e derivativa do erro lateral. Cada episódio termina com sucesso quando a ponta permanece até 10 mm do alvo durante cinco amostras consecutivas, com um período de controlo de 40 ms. Os alvos são interpolados ao longo da curva de equilíbrio medida do mecanismo de um grau de atuação. O teste termina ao fim de 4 s se o alvo não for alcançado.

## Ajustes físicos e extensões

- Em `models/tentacle.xml`, ajuste a geometria, a posição dos guias e das ancoragens, a densidade, a gravidade, os limites, o atrito e o amortecimento das articulações, assim como o curso, a rigidez de controlo e o limite de força do servo. O valor inicial para a densidade do PLA maciço é 1240 kg/m³.
- Em `mechanics.py`, ajuste `Physics` para alterar a rigidez dos cabos, a pré-tensão e o período de controlo. O Python calcula o comprimento de repouso a partir da pose de referência e da pré-tensão. O XML inclui valores predefinidos para uma abertura direta no MuJoCo.
- `Tentacle` encapsula o estado físico e o acionamento. `TentacleEnv` define os alvos, as observações e a recompensa. Para acrescentar secções ou eixos, estenda a cadeia, o encaminhamento dos tendões e os acionamentos no MJCF. Depois, adapte o vetor de ações e a geração de alvos à nova configuração e treine novos modelos.

O modelo assume vértebras rígidas, cabo elástico linear e guias ideais. A deformação do PLA, o enchimento da impressão e o atrito cabo–guia requerem calibração com o protótipo.

## Usar peças do Fusion 360

1. Exporte cada peça rígida individualmente como STL. No Fusion, mantenha uma referência clara à origem e aos eixos locais. Exporte o pino ou a união em separado se quiser representá-los com outra malha.
2. Copie `models/assembly.example.json` para a pasta das suas peças e altere a cópia. O exemplo funciona sem STL e reproduz a cadeia do protótipo com geometrias simples.
3. Em cada elemento de `parts`, substitua a entrada de `visual` pela malha correspondente. Use cápsulas, caixas ou malhas convexas simplificadas em `collision`. É possível usar vários colisores e várias malhas em cada corpo. Por exemplo, uma vértebra e a metade da união que lhe está presa podem partilhar a mesma entrada em `parts`.

Este excerto substitui a geometria de uma vértebra no ficheiro de montagem:

```json
{
  "name": "vertebra_2",
  "pos": [0, 0, -0.05],
  "mass_kg": 0.018,
  "joint": {
    "pos": [0, 0, 0],
    "axis": [0, 1, 0],
    "range_deg": [-30, 30],
    "damping": 0.0018,
    "frictionloss": 0.00035
  },
  "visual": [
    {"stl": "vertebra-02.stl", "pos": [0, 0, 0]},
    {"stl": "uniao-02.stl", "pos": [0, 0, -0.043]}
  ],
  "collision": [
    {"name": "colisao_v2", "type": "box", "pos": [0, 0, -0.025], "size": [0.010, 0.007, 0.022]}
  ],
  "sites": {
    "left_2": [-0.011, 0, -0.039],
    "right_2": [0.011, 0, -0.039]
  }
}
```

- A lista `parts` vai da base à ponta. Cada `pos` de corpo está no referencial da peça anterior. A posição e o eixo da dobradiça, os guias em `sites` e as poses das malhas usam o referencial do próprio corpo. Um corpo sem `joint` fica rigidamente unido ao anterior. A posição `tip` é local ao último corpo. As rotações opcionais usam `euler_deg`.
- Os caminhos STL são relativos ao JSON. `stl_units` aceita `mm`, `cm` ou `m` e aplica-se às coordenadas dos vértices STL. O `scale` opcional indica três fatores por malha. Posições, dimensões de colisão e percursos de cabo usam metros. O `size` de uma caixa contém as três meias dimensões.
- Com `mass_kg`, a massa é fixada ao valor indicado. Por omissão, o centro de massa e a forma da inércia vêm da geometria de colisão. Para usar valores medidos ou calculados no Fusion, acrescente `inertia` com `pos` e `diagonal_kg_m2` no referencial principal. Use `euler_deg` se os eixos principais estiverem rodados. Sem `mass_kg`, a massa é calculada a partir dos colisores e da densidade.
- Em `cables`, indique a posição mundial de cada `base_guide` e os nomes dos `sites` pela ordem física dos guias até à ancoragem final. Configure raio do tambor, intervalo angular, torque máximo, ganhos e folga das ancoragens em `servo`. A pré-tensão e a rigidez dos cabos ficam em `physics`.
- O MuJoCo usa colisão convexa para cada STL de colisão. Divida peças côncavas em vários colisores se precisar de reproduzir encaixes e batentes. Para testar contactos entre vértebras adjacentes, declare em `contact_pairs` os pares de nomes de colisores. No visualizador, prima C para verificar o ajuste dos colisores.

Valide primeiro o curso e o encaminhamento dos cabos, depois abra o controlo manual e treine com a mesma montagem:

```powershell
$cfg = 'simulation/models/assembly.example.json'
simulation/.venv/Scripts/python.exe -m simulation.test validate --config $cfg
simulation/.venv/Scripts/python.exe -m simulation.test manual --config $cfg
simulation/.venv/Scripts/python.exe -m simulation.train --config $cfg --steps 150000
simulation/.venv/Scripts/python.exe -m simulation.test play --config $cfg
```

O treino corre sem janela e sem esperar pelo relógio da simulação. O terminal e o TensorBoard mostram passos de controlo por segundo e subpassos físicos por segundo. O argumento `--envs` ajusta o número de ambientes de treino. Para retomar, use `simulation.train --config $cfg --resume caminho/para/modelo.zip --steps 50000`. Os checkpoints registam a montagem usada e a aplicação verifica a correspondência do JSON e dos STL ao carregar. Sem `--config`, continua a ser usado o protótipo em `tentacle.xml`.
