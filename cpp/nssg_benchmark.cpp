// Benchmark runner for USearch-HNSW vs USearch-NSSG on binary ann-benchmarks datasets.

/*
g++ -std=c++11 -O2 -I./include cpp/nssg_benchmark.cpp -o benchmark && ./benchmark
*/
#include <usearch/dataset_io.hpp>
#include <usearch/nssg.hpp>

#include <cassert>
#include <iostream>

int main() {
    auto base = nssg::load_fbin("data/sift_20k/base.fbin");
    auto queries = nssg::load_fbin("data/sift_20k/queries.fbin");
    auto gt = nssg::load_ibin("data/sift_20k/gt.ibin");

    assert(base.dim == queries.dim);
    assert(queries.n == gt.n);

    std::cout << "base: " << base.n << "x" << base.dim
              << " | queries: " << queries.n << "x" << queries.dim
              << " | gt: " << gt.n << "x" << gt.dim << "\n";

    float const* q0 = queries.data.data();
    for (int i = 0; i < 3; ++i) {
        std::size_t id = static_cast<std::size_t>(gt.data[i]);
        float d = nssg::l2_squared(q0, base.data.data() + id * base.dim, base.dim);
        std::cout << "q0 gt[" << i << "] id=" << id << " dist2=" << d << "\n";
    }
    return 0;
}