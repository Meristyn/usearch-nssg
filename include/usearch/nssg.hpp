#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

namespace nssg {

struct Neighbor {
    std::size_t id;
    float dist;

    bool operator<(Neighbor const& other) const {
        return dist < other.dist;
    }
};

inline float l2_squared(float const* a, float const* b, std::size_t dim) {
    float suma = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) {
        float diff = a[i] - b[i];
        suma += diff * diff;
    }
    return suma;
}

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

        // solo ordeno los vecinos que necesito en vez de ordenar todo
        std::partial_sort(candidatos.begin(), candidatos.begin() + k_real, candidatos.end());

        knn_graph[i].resize(k_real);
        for (std::size_t m = 0; m < k_real; ++m) {
            knn_graph[i][m] = candidatos[m].id;
        }
    }

    return knn_graph;
}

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

    for (std::size_t i = 0; i < knn_graph[base_id].size() && candidatos.size() < l; ++i) {
        std::size_t vecino = knn_graph[base_id][i];
        if (!ya_esta(vecino)) {
            candidatos.push_back(vecino);
        }
    }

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

inline float degrees_to_cos(float alpha_deg) {
    float rad = alpha_deg * (3.14159265358979323846f / 180.0f);
    return std::cos(rad);
}

// ley de cosenos con distancias al cuadrado, si supera el umbral el angulo es muy cerrado y se descarta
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

    std::vector<std::size_t> resultado;
    resultado.reserve(seleccionados.size());
    for (std::size_t i = 0; i < seleccionados.size(); ++i) {
        resultado.push_back(seleccionados[i].id);
    }
    return resultado;
}

inline void add_reverse_edges(
    std::vector<std::vector<std::size_t>>& graph,
    float const* vectors,
    std::size_t dim,
    std::size_t r,
    float cos_alpha
) {
    std::size_t n = graph.size();
    // guardo una copia antes para no recorrer las aristas que voy metiendo
    auto original_edges = graph;

    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t idx = 0; idx < original_edges[i].size(); ++idx) {
            std::size_t j = original_edges[i][idx];

            if (std::find(graph[j].begin(), graph[j].end(), i) != graph[j].end()) {
                continue;
            }

            if (graph[j].size() < r) {
                graph[j].push_back(i);
            } else {
                std::vector<std::size_t> cand_ids = graph[j];
                cand_ids.push_back(i);
                auto P_j = sort_candidates_by_distance(j, cand_ids, vectors, dim);
                graph[j] = prune_neighbors_ssg(P_j, vectors, dim, r, cos_alpha);
            }
        }
    }
}

inline std::vector<std::size_t> select_navigating_nodes(
    std::size_t n,
    std::size_t s = 10,
    unsigned int seed = 42
) {
    std::size_t cantidad = std::min(s, n);
    std::vector<std::size_t> navegadores;
    navegadores.reserve(cantidad);

    std::mt19937 rng(seed);
    std::uniform_int_distribution<std::size_t> dist(0, n - 1);

    while (navegadores.size() < cantidad) {
        std::size_t id = dist(rng);
        if (std::find(navegadores.begin(), navegadores.end(), id) == navegadores.end()) {
            navegadores.push_back(id);
        }
    }
    return navegadores;
}

inline std::size_t count_reachable_dfs(
    std::size_t start_node,
    std::vector<std::vector<std::size_t>> const& graph
) {
    std::size_t n = graph.size();
    if (start_node >= n) return 0;

    std::vector<char> visitado(n, 0);
    std::vector<std::size_t> pila;
    pila.push_back(start_node);
    visitado[start_node] = 1;
    std::size_t cont = 0;

    while (!pila.empty()) {
        std::size_t actual = pila.back();
        pila.pop_back();
        ++cont;

        for (std::size_t i = 0; i < graph[actual].size(); ++i) {
            std::size_t vecino = graph[actual][i];
            if (!visitado[vecino]) {
                visitado[vecino] = 1;
                pila.push_back(vecino);
            }
        }
    }
    return cont;
}

inline std::size_t ensure_connectivity_dfs(
    std::vector<std::vector<std::size_t>>& graph,
    std::vector<std::vector<std::size_t>> const& knn_graph,
    std::vector<std::size_t> const& navigating_nodes,
    std::size_t r
) {
    std::size_t n = graph.size();
    if (n == 0 || navigating_nodes.empty()) return 0;

    std::vector<char> visitado(n, 0);
    std::vector<std::size_t> pila;
    std::size_t aristas_puente = 0;

    auto marcar_componente = [&](std::size_t inicio) {
        pila.push_back(inicio);
        visitado[inicio] = 1;
        while (!pila.empty()) {
            std::size_t actual = pila.back();
            pila.pop_back();
            for (std::size_t i = 0; i < graph[actual].size(); ++i) {
                std::size_t vecino = graph[actual][i];
                if (!visitado[vecino]) {
                    visitado[vecino] = 1;
                    pila.push_back(vecino);
                }
            }
        }
    };

    marcar_componente(navigating_nodes[0]);

    for (std::size_t u = 0; u < n; ++u) {
        if (visitado[u]) continue;

        // primero intento conectar con algun vecino cercano que todavia tenga espacio
        std::size_t puente = n;
        for (std::size_t i = 0; i < knn_graph[u].size(); ++i) {
            std::size_t cand = knn_graph[u][i];
            if (visitado[cand] && graph[cand].size() < r) {
                puente = cand;
                break;
            }
        }

        if (puente == n) {
            for (std::size_t v = 0; v < n; ++v) {
                if (visitado[v] && graph[v].size() < r) {
                    puente = v;
                    break;
                }
            }
        }

        if (puente < n) {
            graph[puente].push_back(u);
        } else {
            graph[navigating_nodes[0]].back() = u;
        }
        ++aristas_puente;

        marcar_componente(u);
    }

    return aristas_puente;
}

struct NSSGConfig {
    std::size_t k = 20;
    std::size_t l = 100;
    std::size_t r = 32;
    float alpha_deg = 60.0f;
    std::size_t s_navigators = 10;
    unsigned int seed = 42;
};

inline std::size_t find_best_navigator(
    float const* query,
    float const* vectors,
    std::size_t dim,
    std::vector<std::size_t> const& navigating_nodes
) {
    std::size_t mejor_id = navigating_nodes[0];
    float mejor_dist = l2_squared(query, vectors + (mejor_id * dim), dim);

    for (std::size_t i = 1; i < navigating_nodes.size(); ++i) {
        std::size_t id = navigating_nodes[i];
        float d = l2_squared(query, vectors + (id * dim), dim);
        if (d < mejor_dist) {
            mejor_dist = d;
            mejor_id = id;
        }
    }
    return mejor_id;
}

template <typename index_at>
inline void load_nssg_into_usearch(
    index_at& index,
    float const* vectors,
    std::size_t n,
    std::vector<std::vector<std::size_t>> const& nssg_graph,
    std::vector<std::size_t> const& navigating_nodes
) {
    index.add_raw_batch(vectors, n);

    for (std::size_t i = 0; i < n; ++i) {
        index.set_neighbors_level0(i, nssg_graph[i]);
    }

    if (!navigating_nodes.empty()) {
        index.set_entry_slot(navigating_nodes[0]);
    }
}

template <typename index_at>
inline auto search_nssg(
    index_at& index,
    float const* query,
    std::size_t wanted,
    float const* vectors,
    std::size_t dim,
    std::vector<std::size_t> const& navigating_nodes
) -> decltype(index.search(query, wanted)) {
    if (!navigating_nodes.empty()) {
        std::size_t mejor_nav = find_best_navigator(query, vectors, dim, navigating_nodes);
        index.set_entry_slot(mejor_nav);
    }
    return index.search(query, wanted);
}

struct NNEntry {
    std::size_t id;
    float dist;
    bool is_new;

    bool operator<(NNEntry const& other) const {
        return dist < other.dist;
    }
};

inline bool try_insert_neighbor(
    std::vector<NNEntry>& lista,
    std::size_t id,
    float dist,
    std::size_t k
) {
    if (lista.size() >= k && dist >= lista.back().dist) {
        return false;
    }
    for (std::size_t i = 0; i < lista.size(); ++i) {
        if (lista[i].id == id) return false;
    }

    if (lista.size() < k) {
        lista.push_back({id, dist, true});
    } else {
        lista.back() = {id, dist, true};
    }

    std::size_t pos = lista.size() - 1;
    while (pos > 0 && lista[pos].dist < lista[pos - 1].dist) {
        std::swap(lista[pos], lista[pos - 1]);
        --pos;
    }
    return true;
}

inline std::vector<std::vector<std::size_t>> build_knn_nndescent(
    float const* vectors,
    std::size_t n,
    std::size_t dim,
    std::size_t k,
    std::size_t max_iter = 15,
    float delta = 0.001f,
    unsigned int seed = 42
) {
    std::vector<std::vector<std::size_t>> knn_graph(n);
    if (n <= 1 || k == 0) return knn_graph;

    std::size_t k_real = std::min(k, n - 1);
    std::vector<std::vector<NNEntry>> graph(n);

    std::mt19937 rng(seed);
    std::uniform_int_distribution<std::size_t> dist_id(0, n - 1);

    for (std::size_t i = 0; i < n; ++i) {
        graph[i].reserve(k_real);
        float const* vec_i = vectors + (i * dim);

        while (graph[i].size() < k_real) {
            std::size_t cand = dist_id(rng);
            if (cand == i) continue;

            bool repetido = false;
            for (std::size_t j = 0; j < graph[i].size(); ++j) {
                if (graph[i][j].id == cand) {
                    repetido = true;
                    break;
                }
            }
            if (repetido) continue;

            float d = l2_squared(vec_i, vectors + (cand * dim), dim);
            graph[i].push_back({cand, d, true});
        }
        std::sort(graph[i].begin(), graph[i].end());
    }

    std::size_t umbral = static_cast<std::size_t>(delta * static_cast<float>(n * k_real));

    for (std::size_t iter = 0; iter < max_iter; ++iter) {
        std::vector<std::vector<std::size_t>> new_pool(n);
        std::vector<std::vector<std::size_t>> old_pool(n);
        std::vector<std::vector<std::size_t>> new_rev(n);
        std::vector<std::vector<std::size_t>> old_rev(n);

        for (std::size_t u = 0; u < n; ++u) {
            for (std::size_t i = 0; i < graph[u].size(); ++i) {
                std::size_t v = graph[u][i].id;
                if (graph[u][i].is_new) {
                    new_pool[u].push_back(v);
                    new_rev[v].push_back(u);
                    graph[u][i].is_new = false;
                } else {
                    old_pool[u].push_back(v);
                    old_rev[v].push_back(u);
                }
            }
        }

        // limito cuantas inversas entran porque si un nodo acumula demasiadas se vuelve muy lento
        for (std::size_t u = 0; u < n; ++u) {
            std::size_t lim_new = std::min(new_rev[u].size(), k_real);
            for (std::size_t i = 0; i < lim_new; ++i) {
                new_pool[u].push_back(new_rev[u][i]);
            }
            std::size_t lim_old = std::min(old_rev[u].size(), k_real);
            for (std::size_t i = 0; i < lim_old; ++i) {
                old_pool[u].push_back(old_rev[u][i]);
            }
        }

        // solo cruzo nuevos con nuevos y nuevos con viejos porque los viejos ya se compararon antes
        std::size_t updates = 0;
        for (std::size_t u = 0; u < n; ++u) {
            auto const& nuevos = new_pool[u];
            auto const& viejos = old_pool[u];

            for (std::size_t i = 0; i < nuevos.size(); ++i) {
                std::size_t a = nuevos[i];
                float const* vec_a = vectors + (a * dim);

                for (std::size_t j = i + 1; j < nuevos.size(); ++j) {
                    std::size_t b = nuevos[j];
                    if (a == b) continue;
                    float d = l2_squared(vec_a, vectors + (b * dim), dim);
                    if (try_insert_neighbor(graph[a], b, d, k_real)) ++updates;
                    if (try_insert_neighbor(graph[b], a, d, k_real)) ++updates;
                }

                for (std::size_t j = 0; j < viejos.size(); ++j) {
                    std::size_t b = viejos[j];
                    if (a == b) continue;
                    float d = l2_squared(vec_a, vectors + (b * dim), dim);
                    if (try_insert_neighbor(graph[a], b, d, k_real)) ++updates;
                    if (try_insert_neighbor(graph[b], a, d, k_real)) ++updates;
                }
            }
        }

        if (updates <= umbral) {
            break;
        }
    }

    for (std::size_t i = 0; i < n; ++i) {
        knn_graph[i].resize(graph[i].size());
        for (std::size_t j = 0; j < graph[i].size(); ++j) {
            knn_graph[i][j] = graph[i][j].id;
        }
    }

    return knn_graph;
}

struct NSSGBuildResult {
    std::vector<std::vector<std::size_t>> graph;
    std::vector<std::size_t> navigating_nodes;
    double aod = 0.0;
    std::size_t bridges_added = 0;
};

inline NSSGBuildResult build_nssg(
    float const* vectors,
    std::size_t n,
    std::size_t dim,
    NSSGConfig const& cfg = NSSGConfig{},
    bool use_nndescent = true
) {
    NSSGBuildResult res;
    res.graph.resize(n);
    if (n == 0) return res;

    auto knn_graph = use_nndescent
        ? build_knn_nndescent(vectors, n, dim, cfg.k, 15, 0.001f, cfg.seed)
        : build_knn_exact(vectors, n, dim, cfg.k);

    float cos_alpha = degrees_to_cos(cfg.alpha_deg);
    // cada fila escribe solo en su propia lista asi que corre en paralelo sin bloqueos
    #pragma omp parallel for schedule(dynamic, 64)
    for (std::size_t i = 0; i < n; ++i) {
        auto cands = get_2hop_candidates(i, knn_graph, cfg.l);
        auto P_i = sort_candidates_by_distance(i, cands, vectors, dim);
        res.graph[i] = prune_neighbors_ssg(P_i, vectors, dim, cfg.r, cos_alpha);
    }

    add_reverse_edges(res.graph, vectors, dim, cfg.r, cos_alpha);
    res.navigating_nodes = select_navigating_nodes(n, cfg.s_navigators, cfg.seed);
    res.bridges_added = ensure_connectivity_dfs(res.graph, knn_graph, res.navigating_nodes, cfg.r);

    std::size_t total_aristas = 0;
    for (std::size_t i = 0; i < n; ++i) {
        total_aristas += res.graph[i].size();
    }
    res.aod = static_cast<double>(total_aristas) / static_cast<double>(n);

    return res;
}

} // namespace nssg