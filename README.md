# Jetson

Projeto para experimentar tarefas domésticas no AI2-THOR. O objetivo atual é pegar um copo na cozinha `FloorPlan1`. A MiniCPM propõe subtarefas, o planejador acompanha os objetos observados e o simulador executa as ações. A LAYA avalia as decisões e a interface mostra os objetos na tela.

## Executar

Com Python, as dependências de `requirements.txt`, o Ollama e uma sessão gráfica disponíveis:

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
ollama pull openbmb/minicpm5-2b:q4_K_M
.venv/bin/python agent.py
```

Pressione `q` para sair. O Ollama deve estar ativo em `localhost:11434`. As dependências estão fixadas conforme o ambiente original e podem precisar de ajustes para o Python, CUDA e hardware usados.

Em `settings.py`, altere `goal` e `scene` para mudar a tarefa e o cenário. As flags `USE_YOLO`, `USE_LAYA` e `USE_LLM` ativam cada modelo; YOLO vem desligado. Nesse modo, as coordenadas, nomes e identificadores dos objetos vêm do AI2-THOR e alimentam os indicadores e a HUD. Com YOLO ativo, é necessário fornecer `yolo26n.pt` na raiz do projeto.

## Arquivos

- `agent.py`: ciclo principal, decisões e execução.
- `planner.py`: memória dos objetos, subtarefas e busca por alvos.
- `simulation.py`: cenas, quadros e ações do AI2-THOR.
- `model.py`: contexto e consultas à LAYA.
- `vision.py`: detecção e thread do YOLO.
- `visual.py`, `hud.py` e `rendering.py`: janela, alvos, etiquetas e HUD.
- `state.py`: tipos compartilhados; `settings.py`: opções e caminhos.
- `images/`: imagens da interface; `tests/`: testes automatizados.
- `memory.json`: memória gerada durante a execução, local e não versionada.

A memória guarda descrições e posições dos objetos observados durante o episódio. As descrições vêm dos metadados do simulador. O projeto adapta ideias de [FILM](https://arxiv.org/abs/2110.07342) e [HLSM](https://openreview.net/forum?id=NeGDZeyjcKa); a busca e a navegação ainda são heurísticas e não reproduzem integralmente os métodos ou resultados dos artigos.

Para executar os testes:

```bash
.venv/bin/python -m unittest discover -s tests
```
