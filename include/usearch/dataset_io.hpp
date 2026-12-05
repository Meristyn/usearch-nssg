#pragma once

#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace nssg {

template <typename T>
struct MatrixDataset {
    std::size_t n = 0;
    std::size_t dim = 0;
    std::vector<T> data;
};

using FloatDataset = MatrixDataset<float>;
using IntDataset = MatrixDataset<int32_t>;

// el archivo empieza con cantidad y dimension y luego vienen todos los datos seguidos
template <typename T>
inline MatrixDataset<T> load_bin(std::string const& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("No se pudo abrir: " + path);

    uint32_t n = 0;
    uint32_t dim = 0;
    in.read(reinterpret_cast<char*>(&n), sizeof(uint32_t));
    in.read(reinterpret_cast<char*>(&dim), sizeof(uint32_t));

    MatrixDataset<T> ds;
    ds.n = n;
    ds.dim = dim;
    ds.data.resize(ds.n * ds.dim);
    in.read(reinterpret_cast<char*>(ds.data.data()), ds.data.size() * sizeof(T));
    return ds;
}

inline FloatDataset load_fbin(std::string const& path) {
    return load_bin<float>(path);
}

inline IntDataset load_ibin(std::string const& path) {
    return load_bin<int32_t>(path);
}

} // namespace nssg