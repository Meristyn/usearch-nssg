import argparse
import os
import h5py
import numpy as np


def save_bin(path, arr):
    arr = np.ascontiguousarray(arr)
    n, d = arr.shape
    with open(path, "wb") as f:
        np.array([n, d], dtype=np.uint32).tofile(f)
        arr.tofile(f)


def compute_exact_gt(base, queries, k=100, batch_size=256):
    # Distancias L2^2 exactas por lotes usando ||q - x||^2 = ||q||^2 + ||x||^2 - 2 q·x
    base_norm = np.sum(base * base, axis=1)
    n_queries = queries.shape[0]
    gt = np.empty((n_queries, k), dtype=np.int32)

    for start in range(0, n_queries, batch_size):
        end = min(start + batch_size, n_queries)
        q = queries[start:end]
        q_norm = np.sum(q * q, axis=1)
        dists = q_norm[:, None] + base_norm[None, :] - 2.0 * (q @ base.T)

        top_idx = np.argpartition(dists, k, axis=1)[:, :k]
        top_dists = np.take_along_axis(dists, top_idx, axis=1)
        order = np.argsort(top_dists, axis=1)
        gt[start:end] = np.take_along_axis(top_idx, order, axis=1).astype(np.int32)

    return gt


def main():
    parser = argparse.ArgumentParser(description="Convierte HDF5 de ann-benchmarks a .fbin/.ibin")
    parser.add_argument("hdf5_path", help="Ruta al archivo .hdf5")
    parser.add_argument("--out-dir", default="data/sift_20k", help="Carpeta de salida")
    parser.add_argument("--max-base", type=int, default=20000, help="0 para usar todos los vectores base")
    parser.add_argument("--max-queries", type=int, default=1000, help="0 para usar todas las queries")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    with h5py.File(args.hdf5_path, "r") as f:
        total_base = f["train"].shape[0]
        n_base = total_base if args.max_base <= 0 else min(args.max_base, total_base)
        n_queries = f["test"].shape[0] if args.max_queries <= 0 else min(args.max_queries, f["test"].shape[0])

        base = np.array(f["train"][:n_base], dtype=np.float32)
        queries = np.array(f["test"][:n_queries], dtype=np.float32)

        if n_base == total_base:
            gt = np.array(f["neighbors"][:n_queries], dtype=np.int32)
            print("Usando ground truth oficial del HDF5.")
        else:
            print(f"Calculando ground truth exacto para subconjunto de {n_base} vectores...")
            gt = compute_exact_gt(base, queries, k=100)

    save_bin(os.path.join(args.out_dir, "base.fbin"), base)
    save_bin(os.path.join(args.out_dir, "queries.fbin"), queries)
    save_bin(os.path.join(args.out_dir, "gt.ibin"), gt)

    print(f"Listo en {args.out_dir}/")
    print(f"  base.fbin:    {base.shape}")
    print(f"  queries.fbin: {queries.shape}")
    print(f"  gt.ibin:      {gt.shape}")


if __name__ == "__main__":
    main()