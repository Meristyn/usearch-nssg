# USearch-NSSG

Fork en C++ de [USearch](https://github.com/unum-cloud/USearch) modificado para cambiar su índice HNSW por NSSG (*Navigating Satellite System Graph*).

Del repositorio original solo dejé el núcleo en C++ (cabeceras, pruebas y benchmarks) y quité los bindings de otros lenguajes para trabajar directo sobre el índice en memoria.

## Qué se cambió

USearch arma por defecto un grafo jerárquico tipo HNSW: varios niveles arriba para saltar rápido y un nivel base (`level 0`) con todas las conexiones. Acá aplané la estructura para que todo viva solo en el nivel 0, manteniendo la reserva de memoria en cintas y el motor de búsqueda que ya trae la librería.

La construcción del grafo nuevo quedó en `include/usearch/nssg.hpp` y corre en cuatro pasos antes de volcar los vecinos al índice:

1. Armar un grafo k-NN aproximado con NN-Descent (también dejé una versión exacta por fuerza bruta para validar en datasets chicos).
2. Juntar para cada nodo sus vecinos directos y los vecinos de sus vecinos, ordenarlos por distancia y podarlos por ángulo con ley de cosenos. Esta parte corre en paralelo con OpenMP.
3. Agregar aristas inversas aplicando la misma poda si un nodo supera el grado máximo.
4. Elegir puntos de navegación al azar y pasar un DFS desde el primero para conectar cualquier nodo que haya quedado suelto.

Al buscar, en vez de arrancar siempre del mismo nodo, se elige el punto de navegación más cercano a la consulta y se llama al `search()` de USearch sobre el nivel 0. Los cambios dentro de los archivos originales (`index.hpp` e `index_dense.hpp`) están marcados con `@author Meristyn` para ubicarlos rápido.

## Archivos principales

```text
.
├── CMakeLists.txt
├── include/usearch/
│   ├── index.hpp            # motor del grafo modificado para nivel 0 y carga manual
│   ├── index_dense.hpp      # envoltorio para vectores densos e inserción por lotes
│   ├── index_plugins.hpp    # métricas y utilidades originales de USearch
│   ├── nssg.hpp             # NN-Descent, poda angular, inversas, DFS e integración
│   └── dataset_io.hpp       # lector binario para los archivos de pruebas
├── cpp/
│   ├── nssg_playground.cpp  # pruebas locales de cada parte del pipeline
│   ├── nssg_benchmark.cpp   # benchmark comparativo (HNSW vs NSSG y barrido de ángulo)
│   ├── test.cpp
│   └── bench.cpp
├── scripts/
│   ├── prepare_dataset.py   # pasa HDF5 de ann-benchmarks a binario y calcula ground truth
│   └── plot_results.py      # genera las gráficas PNG a partir de los CSV
└── results/                 # CSVs y figuras generadas

```

## Requisitos

- Compilador con soporte C++11 (`g++` o `clang++`) y OpenMP.
- Python 3 con `numpy`, `h5py` y `matplotlib` (solo para preparar datasets y sacar gráficas).
- CMake 3.11+ si se quiere compilar la suite original (`test_cpp` / `bench_cpp`).

Si se habilitan los submódulos originales (`numkong` o `stringzilla`):

```bash
git submodule update --init --recursive

```

## Compilar y correr los experimentos

Los archivos de pruebas y benchmarks se compilan directo porque el motor es *header-only*. Para el playground:

```bash
g++ -std=c++11 -O3 -fopenmp -I./include -pthread cpp/nssg_playground.cpp -o playground
./playground

```

Para comparar contra el HNSW original de USearch sin modificaciones, primero hay que sacar las cabeceras del commit base en una carpeta aparte y compilar los dos binarios:

```bash
mkdir -p data/upstream_usearch/usearch
git show 1e8a192:include/usearch/index.hpp > data/upstream_usearch/usearch/index.hpp
git show 1e8a192:include/usearch/index_dense.hpp > data/upstream_usearch/usearch/index_dense.hpp
git show 1e8a192:include/usearch/index_plugins.hpp > data/upstream_usearch/usearch/index_plugins.hpp

g++ -std=c++11 -O3 -march=native -DBENCH_HNSW -Idata/upstream_usearch -I./include -pthread \
    cpp/nssg_benchmark.cpp -o bench_hnsw
g++ -std=c++11 -O3 -march=native -fopenmp -I./include -pthread \
    cpp/nssg_benchmark.cpp -o bench_nssg

```

Preparar SIFT-1M (128D, desde el HDF5 de `ann-benchmarks`) y correr el benchmark:

```bash
python3 scripts/prepare_dataset.py data/sift-128-euclidean.hdf5 \
    --out-dir data/sift_1m --max-base 1000000 --max-queries 10000

./bench_hnsw data/sift_1m results/benchmark_sift1m.csv
./bench_nssg data/sift_1m results/benchmark_sift1m.csv 60

```

Para el barrido de sensibilidad del ángulo en SIFT-1M:

```bash
for a in 50 55 60 65 70; do
    ./bench_nssg data/sift_1m results/alpha_sift1m.csv $a
done

```

El mismo flujo se evaluó sobre Fashion-MNIST (784D, `fashion-mnist-784-euclidean.hdf5`, 60 000 vectores base y 10 000 consultas en `data/fmnist`), guardando los resultados en `results/benchmark_fmnist.csv` y `results/alpha_fmnist.csv`. Para generar las figuras de ambos datasets:

```bash
python3 scripts/plot_results.py

```

Si se quiere compilar la suite CMake original del repo:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DUSEARCH_BUILD_TEST_CPP=ON -DUSEARCH_USE_OPENMP=ON
cmake --build build -j

```

## Referencias

- C. Fu, C. Wang, D. Cai, *"High Dimensional Similarity Search With Satellite System Graph: Efficiency, Scalability, and Unindexed Query Compatibility,"* IEEE TPAMI, vol. 44, no. 8, pp. 4139-4150, 2022.
- Y. A. Malkov, D. A. Yashunin, *"Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs,"* IEEE TPAMI, vol. 42, no. 4, pp. 824-836, 2020.
- A. Vardanian, *"USearch: Smaller & Faster Single-File Vector Search Engine,"* [github.com/unum-cloud/USearch](https://github.com/unum-cloud/USearch).

## Licencia

Apache 2.0 (ver [LICENSE](LICENSE)).
