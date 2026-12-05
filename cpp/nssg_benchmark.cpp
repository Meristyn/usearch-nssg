/**
 * @file nssg_benchmark.cpp
 * @brief Benchmark comparativo entre USearch-HNSW y USearch-NSSG.
 *
 * Compilar con -DBENCH_HNSW e incluir los headers originales de USearch mide
 * el baseline multicapa; sin esa macro mide la versión plana con NSSG.
 */
#include <usearch/dataset_io.hpp>
#include <usearch/index_dense.hpp>
#ifndef BENCH_HNSW
#include <usearch/nssg.hpp>
#endif

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

/**
 * @brief Métricas fijas de un índice ya construido para registrar en el CSV.
 */
struct BuildMetrics {
    std::string algo;
    float alpha_deg = 0.0f;
    double build_ms = 0.0;
    double mem_mb = 0.0;
    double aod = 0.0;
};

/**
 * @brief Calcula Recall@k promedio sobre todas las consultas.
 * @param found Matriz aplanada (gt.n * k) con los IDs devueltos por el índice.
 * @param gt Ground truth exacto precalculado (al menos k vecinos por fila).
 */
static double compute_recall(
    std::vector<std::size_t> const& found,
    nssg::IntDataset const& gt,
    std::size_t k
) {
    std::size_t hits = 0;
    std::size_t missing = std::numeric_limits<std::size_t>::max();

    for (std::size_t q = 0; q < gt.n; ++q) {
        int32_t const* truth = gt.data.data() + q * gt.dim;
        for (std::size_t r = 0; r < k; ++r) {
            std::size_t pred = found[q * k + r];
            if (pred == missing) continue;
            for (std::size_t g = 0; g < k; ++g) {
                if (pred == static_cast<std::size_t>(truth[g])) {
                    ++hits;
                    break;
                }
            }
        }
    }
    return static_cast<double>(hits) / static_cast<double>(gt.n * k);
}

/**
 * @brief Evalúa el mismo índice variando ef_search y agrega los resultados al CSV.
 *
 * Reutilizar el índice cambiando solo expansion_search genera la curva
 * Recall vs QPS sin reconstruir el grafo en cada punto.
 */
template <typename index_at, typename search_fn_at>
static void run_sweep(
    index_at& index,
    search_fn_at&& search_fn,
    nssg::FloatDataset const& queries,
    nssg::IntDataset const& gt,
    std::size_t k,
    std::vector<std::size_t> const& ef_values,
    BuildMetrics const& meta,
    std::ostream& csv
) {
    std::size_t missing = std::numeric_limits<std::size_t>::max();
    std::vector<std::size_t> found(queries.n * k, missing);

    for (std::size_t ef : ef_values) {
        index.change_expansion_search(ef);
        std::fill(found.begin(), found.end(), missing);

        // Calentamiento breve para estabilizar caché antes de medir latencia.
        std::size_t warmup = std::min<std::size_t>(10, queries.n);
        for (std::size_t q = 0; q < warmup; ++q) {
            search_fn(queries.data.data() + q * queries.dim, k);
        }

        auto t0 = std::chrono::high_resolution_clock::now();
        for (std::size_t q = 0; q < queries.n; ++q) {
            auto res = search_fn(queries.data.data() + q * queries.dim, k);
            for (std::size_t r = 0; r < res.size() && r < k; ++r) {
                found[q * k + r] = static_cast<std::size_t>(res[r].member.key);
            }
        }
        auto t1 = std::chrono::high_resolution_clock::now();

        double sec = std::chrono::duration<double>(t1 - t0).count();
        double qps = static_cast<double>(queries.n) / sec;
        double recall = compute_recall(found, gt, k);

        std::cout << meta.algo
                  << " | k=" << k
                  << " | ef=" << ef
                  << " | recall=" << std::fixed << std::setprecision(4) << recall
                  << " | qps=" << std::setprecision(1) << qps
                  << " | build_ms=" << meta.build_ms
                  << " | mem_mb=" << std::setprecision(2) << meta.mem_mb << "\n";

        csv << meta.algo << ","
            << meta.alpha_deg << ","
            << k << ","
            << ef << ","
            << std::fixed << std::setprecision(6) << recall << ","
            << std::setprecision(2) << qps << ","
            << meta.build_ms << ","
            << meta.mem_mb << ","
            << meta.aod << ","
            << index.max_level() << "\n";
    }
}

/**
 * @brief Abre el CSV en modo append y escribe la cabecera solo si está vacío.
 *
 * Permite acumular corridas de HNSW y distintos valores de alpha en un solo archivo.
 */
static std::ofstream open_csv(std::string const& path) {
    bool is_empty = true;
    std::ifstream check(path);
    if (check.good() && check.peek() != std::ifstream::traits_type::eof()) {
        is_empty = false;
    }

    std::ofstream out(path, std::ios::app);
    if (out && is_empty) {
        out << "algo,alpha,k,ef_search,recall,qps,build_ms,mem_mb,aod,max_level\n";
    }
    return out;
}

int main(int argc, char** argv) {
    std::string data_dir = argc > 1 ? argv[1] : "data/sift_20k";
    std::string csv_path = argc > 2 ? argv[2] : "results/benchmark_sift20k.csv";
    float alpha_deg = argc > 3 ? std::stof(argv[3]) : 60.0f;

    auto base = nssg::load_fbin(data_dir + "/base.fbin");
    auto queries = nssg::load_fbin(data_dir + "/queries.fbin");
    auto gt = nssg::load_ibin(data_dir + "/gt.ibin");

    unum::usearch::metric_punned_t metric(
        base.dim,
        unum::usearch::metric_kind_t::l2sq_k,
        unum::usearch::scalar_kind_t::f32_k
    );

    // connectivity=16 fija connectivity_base=32 en nivel 0, igualando el r=32 de NSSG.
    unum::usearch::index_dense_config_t index_cfg(16, 128, 64);
    auto made = unum::usearch::index_dense_t::make(metric, index_cfg);
    if (!made) {
        std::cerr << "Error al crear el índice: " << made.error.what() << "\n";
        return 1;
    }
    auto index = std::move(made.index);
    index.reserve(base.n);

    std::ofstream csv = open_csv(csv_path);
    if (!csv) {
        std::cerr << "No se pudo escribir en " << csv_path << "\n";
        return 1;
    }

    std::vector<std::size_t> ef_k10 = {16, 32, 64, 128, 256};
    std::vector<std::size_t> ef_k100 = {100, 150, 256};

#ifdef BENCH_HNSW
    auto t0 = std::chrono::high_resolution_clock::now();
    for (std::size_t i = 0; i < base.n; ++i) {
        index.add(
            static_cast<unum::usearch::default_key_t>(i),
            base.data.data() + i * base.dim
        );
    }
    auto t1 = std::chrono::high_resolution_clock::now();

    BuildMetrics meta;
    meta.algo = "HNSW";
    meta.build_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    meta.mem_mb = static_cast<double>(index.memory_usage()) / (1024.0 * 1024.0);

    auto search_fn = [&](float const* q, std::size_t k) {
        return index.search(q, k);
    };

    std::cout << "HNSW construido en " << meta.build_ms << " ms | max_level="
              << index.max_level() << " | mem=" << meta.mem_mb << " MB\n";
    run_sweep(index, search_fn, queries, gt, 10, ef_k10, meta, csv);
    run_sweep(index, search_fn, queries, gt, 100, ef_k100, meta, csv);
#else
    nssg::NSSGConfig nssg_cfg;
    // k=50 y l=200 dan un grafo k-NN inicial más denso para 128D antes de podar a r=32.
    nssg_cfg.k = 50;
    nssg_cfg.l = 200;
    nssg_cfg.r = 32;
    nssg_cfg.alpha_deg = alpha_deg;
    nssg_cfg.s_navigators = 10;

    
    auto t0 = std::chrono::high_resolution_clock::now();
    auto built = nssg::build_nssg(base.data.data(), base.n, base.dim, nssg_cfg, true);
    nssg::load_nssg_into_usearch(index, base.data.data(), base.n, built.graph, built.navigating_nodes);
    auto t1 = std::chrono::high_resolution_clock::now();

    BuildMetrics meta;
    meta.algo = "NSSG";
    meta.alpha_deg = alpha_deg;
    meta.build_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    meta.mem_mb = static_cast<double>(index.memory_usage()) / (1024.0 * 1024.0);
    meta.aod = built.aod;

    auto search_fn = [&](float const* q, std::size_t k) {
        return nssg::search_nssg(index, q, k, base.data.data(), base.dim, built.navigating_nodes);
    };

    std::cout << "NSSG (alpha=" << alpha_deg << ") construido en " << meta.build_ms
              << " ms | max_level=" << index.max_level()
              << " | aod=" << meta.aod
              << " | puentes=" << built.bridges_added
              << " | mem=" << meta.mem_mb << " MB\n";
    run_sweep(index, search_fn, queries, gt, 10, ef_k10, meta, csv);
    run_sweep(index, search_fn, queries, gt, 100, ef_k100, meta, csv);
#endif

    return 0;
}