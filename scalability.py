import csv
import time
import numpy as np
import argparse
from tqdm import tqdm
from hypersplit import *


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", type=str, required=True, choices=["overlap", "size"], 
                        help="Scalability experiment type: 'overlap' (vary overlap ratio) or 'size' (vary table size).")
    return parser.parse_args()


def generate_tables(rows, cols, overlap_ratio, seed=0):
    """ Generate two tables of size (rows x cols) with a given overlap ratio """
    
    rng = np.random.default_rng(seed)
    total_cells = rows * cols
    overlap_cells = int(round(total_cells * overlap_ratio))

    # value pool
    values = np.arange(total_cells * 3)
    rng.shuffle(values)

    # partition values into three disjoint sets
    overlap_vals  = values[:overlap_cells]
    x_unique_vals = values[overlap_cells:overlap_cells + (total_cells - overlap_cells)]
    y_unique_vals = values[overlap_cells + (total_cells - overlap_cells):
                            overlap_cells + 2 * (total_cells - overlap_cells)]

    # randomly pick overlap positions
    overlap_idx = rng.choice(total_cells, overlap_cells, replace=False)
    nonoverlap_idx = np.setdiff1d(np.arange(total_cells), overlap_idx)

    # construct flattened tables
    x_tab_flat = np.empty(total_cells, dtype=object)
    y_tab_flat = np.empty(total_cells, dtype=object)

    x_tab_flat[overlap_idx] = [str(v) for v in overlap_vals]
    y_tab_flat[overlap_idx] = [str(v) for v in overlap_vals]

    x_tab_flat[nonoverlap_idx] = [str(v) for v in x_unique_vals]
    y_tab_flat[nonoverlap_idx] = [str(v) for v in y_unique_vals]

    # reshape into tables
    x_tab = x_tab_flat.reshape(rows, cols)
    y_tab = y_tab_flat.reshape(rows, cols)

    # convert to list-of-columns
    x_tab_cols = [x_tab[:, j].tolist() for j in range(cols)]
    y_tab_cols = [y_tab[:, j].tolist() for j in range(cols)]

    return x_tab_cols, y_tab_cols


def experiment_vary_overlap(filename):
    rows, cols = 1000, 50 
    results = []

    with open(filename, "a", newline="") as f:
        writer = csv.writer(f)
        if f.tell() == 0:
            writer.writerow(["overlap", "runtime"])

        for overlap in tqdm(np.arange(0, 1.1, 0.1), desc="Varying overlap"):
            x_tab, y_tab = generate_tables(rows, cols, overlap, seed=42)
            start = time.time()

            common_values = get_common_values(x_tab, y_tab)
            x_hpg = construct_hypergraph_nodes(common_values, x_tab)
            y_hpg = construct_hypergraph_nodes(common_values, y_tab)
            x_hpg.sort(key=lambda n: -n.deg)
            y_hpg.sort(key=lambda n: -n.deg)
            best_node_maps = []
            
            find_max_common_subhypergraph_iterative.__wrapped__(x_hpg, y_hpg, common_values, best_node_maps, delta=None, level=None)

            runtime = time.time() - start
            results.append((overlap, runtime))
            writer.writerow([overlap, runtime])
            print(f"Overlap {overlap:.1f}: Time used: {runtime:.4f} sec")

    return results


def experiment_vary_size(filename):
    overlap = 0.5
    rows, cols = 100, 10
    results = []

    growth_factor = 1.3

    with open(filename, "a", newline="") as f:
        writer = csv.writer(f)
        if f.tell() == 0:
            writer.writerow(["rows", "cols", "total_cells", "runtime"])

        for i in tqdm(range(10), desc="Varying size"):
            x_tab, y_tab = generate_tables(rows, cols, overlap, seed=42 + i)
            start = time.time()
            
            common_values = get_common_values(x_tab, y_tab)
            x_hpg = construct_hypergraph_nodes(common_values, x_tab)
            y_hpg = construct_hypergraph_nodes(common_values, y_tab)
            x_hpg.sort(key=lambda n: -n.deg)
            y_hpg.sort(key=lambda n: -n.deg)
            best_node_maps = []

            find_max_common_subhypergraph_iterative.__wrapped__(x_hpg, y_hpg, common_values, best_node_maps, delta=None, level=None)

            runtime = time.time() - start
            results.append(((rows, cols), runtime))
            writer.writerow([rows, cols, rows * cols, runtime])
            print(f"Size {rows}x{cols}: Time used: {runtime:.4f} sec")

            rows = int(rows * growth_factor)
            cols = int(cols * growth_factor)

    return results


def main(args):
    output_filename = f"exp_{args.exp}.csv"
    
    print(f"Running varying {args.exp} experiment, saving results to {output_filename}")
    if args.exp == "overlap":
        experiment_vary_overlap(output_filename)
    elif args.exp == "size":
        experiment_vary_size(output_filename)


if __name__ == "__main__":
    args = parse_args()
    main(args)