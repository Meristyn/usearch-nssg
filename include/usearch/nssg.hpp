#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace nssg {

/**
 * @brief Par (id de nodo, distancia al cuadrado) para ordenar candidatos
 */
struct Neighbor {
    std::size_t id;
    float dist;

    bool operator<(Neighbor const& other) const {
        return dist < other.dist;
    }
};

/**
 * @brief Distancia Euclidiana al cuadrado (L2^2) entre dos vectores f32
 */
inline float l2_squared(float const* a, float const* b, std::size_t dim) {
    float suma = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) {
        float diff = a[i] - b[i];
        suma += diff * diff;
    }
    return suma;
}

/**
 * @brief Construye un grafo k-NN exacto por fuerza bruta (atajo seguro para validar NSSG)
 */
inline std::vector<std::vector<std::size_t>> build_knn_exact(
    float const* vectors,
    std::size_t n,
    std::size_t dim,
    std::size_t k
) {
    std::vector<std::vector<std::size_t>> knn_graph(n);
    if (n <= 1 || k == 0) return knn_graph;

    std::size_t k_real = std::min(k, n - 1);
    std::vector<Neighbor> candidatos;
    candidatos.reserve(n - 1);

    for (std::size_t i = 0; i < n; ++i) {
        candidatos.clear();
        float const* vec_i = vectors + (i * dim);

        for (std::size_t j = 0; j < n; ++j) {
            if (i == j) continue;
            float d = l2_squared(vec_i, vectors + (j * dim), dim);
            candidatos.push_back({j, d});
        }

        // Ordenar solo los k más cercanos en vez de ordenar todo el vector
        std::partial_sort(candidatos.begin(), candidatos.begin() + k_real, candidatos.end());

        knn_graph[i].resize(k_real);
        for (std::size_t m = 0; m < k_real; ++m) {
            knn_graph[i][m] = candidatos[m].id;
        }
    }

    return knn_graph;
}

} // namespace nssg