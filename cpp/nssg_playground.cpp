#include <usearch/index_dense.hpp>
#include <iostream>
#include <vector>
#include <random>
#include <cassert>

//Ahora sí lo bueno

#include <usearch/nssg.hpp>
#include <chrono>
#include <omp.h>

/*
Prueba#1 del issue2: Que ejecute aplanando HNSW
Prueba#2 del issue2: Eliminar código obsoleto con max_level = 0
Prueba#1 del issue5: Cambiar el nodo de entrada a 42 y buscar

Código para correr: g++ -std=c++11 -O2 -I./include -pthread cpp/nssg_playground.cpp -o playground && ./playground

Para correr con OpenMP: g++ -std=c++11 -O2 -fopenmp -I./include -pthread cpp/nssg_playground.cpp -o playground && ./playground
*/

#define N_VECTORES 10000
#define DIM 32
#define K_KNN 20
#define L_CANDIDATOS 100
#define R_MAX_DEGREE 32
#define ALPHA_DEG 60.0f

int main() {
    unum::usearch::metric_punned_t metric(
        DIM, 
        unum::usearch::metric_kind_t::l2sq_k, 
        unum::usearch::scalar_kind_t::f32_k
    );

    auto index_result = unum::usearch::index_dense_t::make(metric);
    if (!index_result) {
        std::cerr << "error al crear el indice: " << index_result.error.what() << "\n";
        return 1;
    }
    auto index = std::move(index_result.index);

    index.reserve(N_VECTORES);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);

    /* Inserción normal de issues anteriores
    for (int i = 0; i < N_VECTORES; ++i) {
        std::vector<float> vector_data = { dist(rng), dist(rng), dist(rng), dist(rng) };
        index.add(i, vector_data.data());
    }
    */


    /* Issue#1
    std::vector<float> query = { 0.5f, 0.5f, 0.5f, 0.5f };
    auto results = index.search(query.data(), 5);

    
    for (std::size_t j = 0; j < results.size(); ++j) {
        std::cout << "Vecino ID: " << results[j].member.key 
                  << " - Distancia: " << results[j].distance << std::endl;
    }
    */

    /* Issue#4
    
    assert(index.max_level() == 0);
    index.set_neighbors_level0(0, {5});
    index.print_neighbors(0);

    std::cout << "\nIndex.max_level(): " << index.max_level() << "\n";

    */

    /* Issue#5: cambiar el nodo de entrada a 42 y buscar
    index.set_entry_slot(42);
    assert(index.entry_slot() == 42);

    std::vector<float> query = { 0.5f, 0.5f, 0.5f, 0.5f };
    auto results = index.search(query.data(), 5);
    std::cout << "Entry slot: " << index.entry_slot() << " | Resultados: " << results.size() << "\n";
    */

    
    std::vector<float> lote(N_VECTORES * DIM);
    for (std::size_t i = 0; i < lote.size(); ++i) {
        lote[i] = dist(rng);
    }
    /* /* Prueba Issue#6: insertar lote crudo sin conexiones HNSW
    std::size_t insertados = index.add_raw_batch(lote.data(), N_VECTORES);
    assert(insertados == N_VECTORES);
    assert(index.size() == N_VECTORES);
    assert(index.max_level() == 0);

    // Debe imprimir 0 vecinos
    index.print_neighbors(0);

    // Conectar 0 -> 1 manualmente para comprobar que los vectores sí se guardaron y search() los lee
    index.set_neighbors_level0(0, {1});
    auto results = index.search(lote.data(), 2);
    std::cout << "Insertados: " << insertados
              << " | Top-1 ID: " << results[0].member.key
              << " | Distancia: " << results[0].distance << "\n";
    */

    // grafo knn exacto para comparar
    auto t_inicio = std::chrono::high_resolution_clock::now();
    auto knn_graph = nssg::build_knn_exact(lote.data(), N_VECTORES, DIM, K_KNN);
    auto t_fin = std::chrono::high_resolution_clock::now();

    double ms = std::chrono::duration<double, std::milli>(t_fin - t_inicio).count();

    assert(knn_graph.size() == N_VECTORES);
    assert(knn_graph[0].size() == K_KNN);

    std::cout << "knn exacto (" << N_VECTORES << " vectores, k=" << K_KNN << ") en " << ms << " ms\n";
    std::cout << "primeros 5 vecinos del nodo 0:\n";
    for (std::size_t m = 0; m < 5; ++m) {
        std::size_t id = knn_graph[0][m];
        assert(id != 0);
        float d = nssg::l2_squared(lote.data(), lote.data() + id * DIM, DIM);
        std::cout << "  " << m << ": id=" << id << " dist=" << d << "\n";
    }

    // candidatos a 2 saltos para el nodo 0
    auto cand_ids = nssg::get_2hop_candidates(0, knn_graph, L_CANDIDATOS);
    auto P = nssg::sort_candidates_by_distance(0, cand_ids, lote.data(), DIM);

    assert(P.size() <= L_CANDIDATOS);
    assert(P.size() > K_KNN);

    for (std::size_t i = 0; i < P.size(); ++i) {
        assert(P[i].id != 0);
        if (i > 0) {
            assert(P[i - 1].dist <= P[i].dist);
            assert(P[i - 1].id != P[i].id);
        }
    }

    std::cout << "\ncandidatos 2-hop nodo 0: " << P.size() << "\n";
    std::cout << "mas cercano: " << P.front().id << " (dist " << P.front().dist << ")\n";
    std::cout << "mas lejano: " << P.back().id << " (dist " << P.back().dist << ")\n";

    // chequeo basico de oclusion por angulo
    float cos_alpha = nssg::degrees_to_cos(ALPHA_DEG);
    // angulo cerrado, deberia descartarse
    assert(nssg::is_occluded_by_angle(1.0f, 1.0f, 0.2f, cos_alpha) == true);
    // angulo abierto, no deberia descartarse
    assert(nssg::is_occluded_by_angle(1.0f, 1.0f, 2.0f, cos_alpha) == false);

    // poda angular sobre todos los vectores
    auto t_poda_ini = std::chrono::high_resolution_clock::now();
    std::vector<std::vector<std::size_t>> nssg_graph(N_VECTORES);
    std::size_t total_aristas = 0;

    for (std::size_t i = 0; i < N_VECTORES; ++i) {
        auto cands = nssg::get_2hop_candidates(i, knn_graph, L_CANDIDATOS);
        auto P_i = nssg::sort_candidates_by_distance(i, cands, lote.data(), DIM);
        nssg_graph[i] = nssg::prune_neighbors_ssg(P_i, lote.data(), DIM, R_MAX_DEGREE, cos_alpha);
        assert(nssg_graph[i].size() <= R_MAX_DEGREE);
        total_aristas += nssg_graph[i].size();
    }
    auto t_poda_fin = std::chrono::high_resolution_clock::now();

    double ms_poda = std::chrono::duration<double, std::milli>(t_poda_fin - t_poda_ini).count();
    double grado_promedio = static_cast<double>(total_aristas) / N_VECTORES;

    std::cout << "\npoda angular en " << ms_poda << " ms (alpha=" << ALPHA_DEG << ", r=" << R_MAX_DEGREE << ")\n";
    std::cout << "grado promedio: " << grado_promedio << ", vecinos del nodo 0: " << nssg_graph[0].size() << "\n";

    // aristas inversas
    nssg::add_reverse_edges(nssg_graph, lote.data(), DIM, R_MAX_DEGREE, cos_alpha);

    std::size_t total_aristas_inv = 0;
    for (std::size_t i = 0; i < N_VECTORES; ++i) {
        assert(nssg_graph[i].size() <= R_MAX_DEGREE);
        total_aristas_inv += nssg_graph[i].size();
    }
    std::cout << "grado promedio despues de inversas: "
              << (static_cast<double>(total_aristas_inv) / N_VECTORES) << "\n";

    // navegadores y conectividad con dfs
    auto navegadores = nssg::select_navigating_nodes(N_VECTORES, 10, 42);
    assert(navegadores.size() == 10);

    std::size_t antes_dfs = nssg::count_reachable_dfs(navegadores[0], nssg_graph);
    std::size_t puentes = nssg::ensure_connectivity_dfs(nssg_graph, knn_graph, navegadores, R_MAX_DEGREE);
    std::size_t despues_dfs = nssg::count_reachable_dfs(navegadores[0], nssg_graph);

    assert(despues_dfs == N_VECTORES);
    std::cout << "dfs desde nodo " << navegadores[0] << ": antes " << antes_dfs
              << ", despues " << despues_dfs << " de " << N_VECTORES
              << " (" << puentes << " puentes)\n";

    // cargar el grafo en usearch y medir recall con consultas aleatorias
    nssg::load_nssg_into_usearch(index, lote.data(), N_VECTORES, nssg_graph, navegadores);
    assert(index.size() == N_VECTORES);
    assert(index.max_level() == 0);

    const std::size_t N_QUERIES = 100;
    const std::size_t TOP_K = 10;
    std::vector<float> queries(N_QUERIES * DIM);
    for (std::size_t i = 0; i < queries.size(); ++i) {
        queries[i] = dist(rng);
    }

    std::size_t aciertos_totales = 0;
    auto t_busq_ini = std::chrono::high_resolution_clock::now();

    for (std::size_t q = 0; q < N_QUERIES; ++q) {
        float const* q_vec = queries.data() + (q * DIM);

        auto results = nssg::search_nssg(index, q_vec, TOP_K, lote.data(), DIM, navegadores);

        // vecinos exactos por fuerza bruta
        std::vector<nssg::Neighbor> exacto(N_VECTORES);
        for (std::size_t i = 0; i < N_VECTORES; ++i) {
            exacto[i] = {i, nssg::l2_squared(q_vec, lote.data() + (i * DIM), DIM)};
        }
        std::partial_sort(exacto.begin(), exacto.begin() + TOP_K, exacto.end());

        for (std::size_t r = 0; r < results.size(); ++r) {
            std::size_t pred_id = static_cast<std::size_t>(results[r].member.key);
            for (std::size_t g = 0; g < TOP_K; ++g) {
                if (pred_id == exacto[g].id) {
                    ++aciertos_totales;
                    break;
                }
            }
        }
    }

    auto t_busq_fin = std::chrono::high_resolution_clock::now();
    double ms_busq = std::chrono::duration<double, std::milli>(t_busq_fin - t_busq_ini).count();
    double recall_10 = (static_cast<double>(aciertos_totales) / (N_QUERIES * TOP_K)) * 100.0;

    std::cout << "\nbusqueda con nssg en usearch (nivel " << index.max_level() << ", " << index.size() << " nodos)\n";
    std::cout << "recall@10 en " << N_QUERIES << " queries: " << recall_10 << "%, tiempo: " << ms_busq << " ms\n";

    // probar nn-descent contra el knn exacto
    auto t_nnd_ini = std::chrono::high_resolution_clock::now();
    auto knn_nnd = nssg::build_knn_nndescent(lote.data(), N_VECTORES, DIM, K_KNN);
    auto t_nnd_fin = std::chrono::high_resolution_clock::now();
    double ms_nnd = std::chrono::duration<double, std::milli>(t_nnd_fin - t_nnd_ini).count();

    std::size_t coincidencias_knn = 0;
    for (std::size_t i = 0; i < N_VECTORES; ++i) {
        for (std::size_t a = 0; a < knn_nnd[i].size(); ++a) {
            for (std::size_t b = 0; b < knn_graph[i].size(); ++b) {
                if (knn_nnd[i][a] == knn_graph[i][b]) {
                    ++coincidencias_knn;
                    break;
                }
            }
        }
    }
    double knn_recall = (static_cast<double>(coincidencias_knn) / (N_VECTORES * K_KNN)) * 100.0;
    std::cout << "\nnn-descent: " << ms_nnd << " ms, recall contra exacto " << knn_recall << "%\n";
    assert(knn_recall >= 90.0);


    // tiempos de construccion variando hilos
    nssg::NSSGConfig cfg;
    double tiempo_1 = 0.0;
    for (int hilos : {1, 2, 4, 8}) {
        omp_set_num_threads(hilos);
        auto t0 = std::chrono::high_resolution_clock::now();
        auto res = nssg::build_nssg(lote.data(), N_VECTORES, DIM, cfg, true);
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (hilos == 1) tiempo_1 = ms;
        std::cout << hilos << " hilos: " << ms << " ms, speedup " << (tiempo_1 / ms) << "x, aod " << res.aod << "\n";
    }

    return 0;
}