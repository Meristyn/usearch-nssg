#pragma once

#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace nssg {

struct FloatDataset {
    std::size_t n = 0;
    std::size_t dim = 0;
    std::vector<float> data;
};

struct IntDataset {
    std::size_t n = 0;
    std::size_t dim = 0;
    std::vector<int32_t> data;
};

inline FloatDataset load_fbin(std::string const& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("No se pudo abrir: " + path);

    uint32_t n = 0, dim = 0;
    in.read(reinterpret_cast<char*>(&n), sizeof(uint32_t));
    in.read(reinterpret_cast<char*>(&dim), sizeof(uint32_t));

    FloatDataset ds;
    ds.n = n;
    ds.dim = dim;
    ds.data.resize(ds.n * ds.dim);
    in.read(reinterpret_cast<char*>(ds.data.data()), ds.data.size() * sizeof(float));
    return ds;
}

inline IntDataset load_ibin(std::string const& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("No se pudo abrir: " + path);

    uint32_t n = 0, dim = 0;
    in.read(reinterpret_cast<char*>(&n), sizeof(uint32_t));
    in.read(reinterpret_cast<char*>(&dim), sizeof(uint32_t));

    IntDataset ds;
    ds.n = n;
    ds.dim = dim;
    ds.data.resize(ds.n * ds.dim);
    in.read(reinterpret_cast<char*>(ds.data.data()), ds.data.size() * sizeof(int32_t));
    return ds;
}

} // namespace nssg