/**
 * @file dataset_io.hpp
 * @brief Carga de datasets vectoriales en formato binario (.fbin / .ibin).
 *
 * Cada archivo empieza con dos uint32 (cantidad de vectores y dimensión)
 * seguidos de la matriz contigua en memoria (row-major). Convertir desde HDF5
 * a este formato evita enlazar librerías de HDF5 en C++.
 */
#pragma once

#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace nssg {

/**
 * @brief Matriz densa contigua en memoria de n filas y dim columnas.
 */
template <typename T>
struct MatrixDataset {
    std::size_t n = 0;
    std::size_t dim = 0;
    std::vector<T> data;
};

using FloatDataset = MatrixDataset<float>;
using IntDataset = MatrixDataset<int32_t>;

/**
 * @brief Lee una matriz binaria con cabecera [uint32 n, uint32 dim].
 * @throws std::runtime_error si el archivo no se puede abrir.
 */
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

/** @brief Carga vectores float32 desde un archivo .fbin. */
inline FloatDataset load_fbin(std::string const& path) {
    return load_bin<float>(path);
}

/** @brief Carga índices int32 (ground truth) desde un archivo .ibin. */
inline IntDataset load_ibin(std::string const& path) {
    return load_bin<int32_t>(path);
}

} // namespace nssg