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

/**
 * @author Meristyn
 * @brief Recolecta candidatos a 1 y 2 saltos desde el grafo k-NN sin duplicados hasta tamaño l
 */
inline std::vector<std::size_t> get_2hop_candidates(
    std::size_t base_id,
    std::vector<std::vector<std::size_t>> const& knn_graph,
    std::size_t l
) {
    std::vector<std::size_t> candidatos;
    candidatos.reserve(l);

    auto ya_esta = [&](std::size_t id) {
        if (id == base_id) return true;
        return std::find(candidatos.begin(), candidatos.end(), id) != candidatos.end();
    };

    // Paso 1: agregar vecinos directos (1-hop)
    for (std::size_t i = 0; i < knn_graph[base_id].size() && candidatos.size() < l; ++i) {
        std::size_t vecino = knn_graph[base_id][i];
        if (!ya_esta(vecino)) {
            candidatos.push_back(vecino);
        }
    }

    // Paso 2: expandir con vecinos de vecinos (2-hop) hasta llenar l
    for (std::size_t i = 0; i < knn_graph[base_id].size() && candidatos.size() < l; ++i) {
        std::size_t vecino_1hop = knn_graph[base_id][i];
        auto const& lista_2hop = knn_graph[vecino_1hop];

        for (std::size_t j = 0; j < lista_2hop.size() && candidatos.size() < l; ++j) {
            std::size_t vecino_2hop = lista_2hop[j];
            if (!ya_esta(vecino_2hop)) {
                candidatos.push_back(vecino_2hop);
            }
        }
    }

    return candidatos;
}

/**
 * @author Meristyn
 * @brief Calcula distancias al nodo base y ordena el conjunto candidato P de menor a mayor
 */
inline std::vector<Neighbor> sort_candidates_by_distance(
    std::size_t base_id,
    std::vector<std::size_t> const& candidate_ids,
    float const* vectors,
    std::size_t dim
) {
    std::vector<Neighbor> P;
    P.reserve(candidate_ids.size());

    float const* vec_base = vectors + (base_id * dim);
    for (std::size_t i = 0; i < candidate_ids.size(); ++i) {
        std::size_t id = candidate_ids[i];
        float d = l2_squared(vec_base, vectors + (id * dim), dim);
        P.push_back({id, d});
    }

    std::sort(P.begin(), P.end());
    return P;
}

/**
 * @author Meristyn
 * @brief Convierte el ángulo de poda alpha (en grados) a su coseno
 */
inline float degrees_to_cos(float alpha_deg) {
    float rad = alpha_deg * (3.14159265358979323846f / 180.0f);
    return std::cos(rad);
}

/**
 * @author Meristyn
 * @brief Verifica por Ley de Cosenos si el candidato j queda ocluido por el vecino k (< alpha)
 */
inline bool is_occluded_by_angle(
    float d_ij_sq,
    float d_ik_sq,
    float d_jk_sq,
    float cos_alpha
) {
    float denom = 2.0f * std::sqrt(d_ij_sq * d_ik_sq);
    if (denom <= 1e-12f) return false;

    float cos_theta = (d_ij_sq + d_ik_sq - d_jk_sq) / denom;
    return cos_theta > cos_alpha;
}

/**
 * @author Meristyn
 * @brief Aplica la poda angular SSG sobre el conjunto ordenado P hasta grado máximo r
 */
inline std::vector<std::size_t> prune_neighbors_ssg(
    std::vector<Neighbor> const& P,
    float const* vectors,
    std::size_t dim,
    std::size_t r,
    float cos_alpha
) {
    std::vector<Neighbor> seleccionados;
    seleccionados.reserve(r);

    for (std::size_t idx = 0; idx < P.size() && seleccionados.size() < r; ++idx) {
        Neighbor const& cand = P[idx];
        float const* vec_cand = vectors + (cand.id * dim);
        bool ocluido = false;

        // Revisar si algún vecino ya aceptado forma un ángulo menor a alpha con este candidato
        for (std::size_t s = 0; s < seleccionados.size(); ++s) {
            Neighbor const& aceptado = seleccionados[s];
            float d_jk_sq = l2_squared(vec_cand, vectors + (aceptado.id * dim), dim);

            if (is_occluded_by_angle(cand.dist, aceptado.dist, d_jk_sq, cos_alpha)) {
                ocluido = true;
                break;
            }
        }

        if (!ocluido) {
            seleccionados.push_back(cand);
        }
    }

    // Devolver solo los IDs finales
    std::vector<std::size_t> resultado;
    resultado.reserve(seleccionados.size());
    for (std::size_t i = 0; i < seleccionados.size(); ++i) {
        resultado.push_back(seleccionados[i].id);
    }
    return resultado;
}

} // namespace nssg