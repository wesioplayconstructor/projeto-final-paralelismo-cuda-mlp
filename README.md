# Projeto Final — Paralelismo com CUDA: Inferência de MLP

Trabalho final da disciplina **Arquitetura de Computadores** sobre aceleração de aplicações com GPU usando CUDA.

## Tema

**Tema 7 — Inferência de rede neural densa (MLP forward pass)**

O projeto compara a inferência de uma MLP em diferentes versões:

- CPU sequencial manual;
- CUDA manual naive;
- CUDA manual otimizada com tiling/shared memory;
- PyTorch em GPU como baseline de biblioteca otimizada.

## Objetivo

Investigar como o paralelismo em GPU acelera o forward pass de uma rede neural densa, relacionando os resultados com conceitos de Arquitetura de Computadores, como:

- modelo SIMT;
- threads, blocos, grids e warps;
- hierarquia de memória da GPU;
- compute-bound vs memory-bound;
- Lei de Amdahl;
- Lei de Gustafson.

## Arquitetura planejada da MLP

```text
Entrada: 784 neurônios (imagem 28x28)
Camada oculta 1: 128 neurônios
Camada oculta 2: 64 neurônios
Saída: 10 classes
```

Representação:

```text
784 -> 128 -> 64 -> 10
```

## Como executar no Google Colab

O notebook principal ficará em:

```text
notebooks/mlp_forward_cuda_colab.ipynb
```

Badge do Colab será adicionada após o notebook ser enviado ao GitHub.

## Estrutura do repositório

```text
.
├── README.md
├── LICENSE
├── USO_DE_IA.md
├── notebooks/
├── resultados/
│   ├── tabelas/
│   └── graficos/
├── artigo/
└── slides/
```

## Resultados esperados

Os experimentos devem gerar:

- tabelas de tempo de inferência;
- gráficos de speedup;
- gráficos de throughput;
- comparação CPU vs CUDA vs PyTorch;
- validação numérica entre CPU e CUDA.

## Integrantes

- Wésio Filho
- Integrante 2
- Integrante 3

## Uso de IA

O uso de ferramentas de IA generativa será declarado no arquivo [`USO_DE_IA.md`](USO_DE_IA.md).
