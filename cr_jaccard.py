import time
import argparse
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--x", type=str, required=True, help="CSV filename for table x")
    parser.add_argument("--y", type=str, required=True, help="CSV filename for table y")
    parser.add_argument("--xh", type=int, default=0, help="Number of header rows to skip in table x")
    parser.add_argument("--yh", type=int, default=0, help="Number of header rows to skip in table y")
    return parser.parse_args()


def jaccard_similarity(set_x, set_y):
    if not set_x and not set_y:
        return 1.0
    if not set_x or not set_y:
        return 0.0
    return len(set_x & set_y) / len(set_x | set_y)


def greedy_column_matching(x_tab, y_tab):
    """
    Greedily match columns between x_tab and y_tab using Jaccard similarity.
    Returns dict: col_index_in_x -> col_index_in_y
    """

    x_col, y_col = len(x_tab), len(y_tab)
    
    col_match = {}
    used_y_cols = set()
    for c_x in range(x_col):
        best_sim, best_y_col = -1, None
        for c_y in range(y_col):
            if c_y in used_y_cols:
                continue
            
            sim = jaccard_similarity(set(x_tab[c_x]), set(y_tab[c_y]))
            if sim > best_sim:
                best_sim, best_y_col = sim, c_y
        
        if best_y_col is not None:
            col_match[c_x] = best_y_col
            used_y_cols.add(best_y_col)
    return col_match


def greedy_row_matching(x_tab, y_tab, col_match):
    """
    Greedily match rows between x_tab and y_tab using Jaccard similarity on aligned columns.
    Returns dict: row_index_in_x -> row_index_in_y
    """

    row_match = {}
    used_y_rows = set()
    
    for r_x, x_row_vals in enumerate(zip(*x_tab)):
        aligned_x = {(c_x, x_row_vals[c_x]) for c_x in col_match.keys()}
        
        best_sim, best_y_row = -1, None
        for r_y, y_row_vals in enumerate(zip(*y_tab)):
            if r_y in used_y_rows:
                continue
            
            aligned_y = {(c_x, y_row_vals[c_y]) for c_x, c_y in col_match.items()}
            
            sim = jaccard_similarity(aligned_x, aligned_y)
            if sim > best_sim:
                best_sim, best_y_row = sim, r_y
                
        if best_y_row is not None:
            row_match[r_x] = best_y_row
            used_y_rows.add(best_y_row)
    return row_match


def count_overlapping_cells(x_tab, y_tab, col_match, row_match):
    """ Count exact overlapping cells given matched rows and columns """

    overlap = 0
    for r_x, r_y in row_match.items():
        for c_x, c_y in col_match.items():
            if x_tab[c_x][r_x] == y_tab[c_y][r_y]:
                overlap += 1
    return overlap


def main(args):
    x_filepath = f"{args.x}.csv"
    y_filepath = f"{args.y}.csv"

    # load raw tables, skip specified header rows
    x_raw_tab_df = pd.read_csv(x_filepath, skiprows=args.xh, header=None)
    y_raw_tab_df = pd.read_csv(y_filepath, skiprows=args.yh, header=None)
    
    # convert df to lists of lists (columns)
    x_tab = x_raw_tab_df.where(pd.notna(x_raw_tab_df), "").astype(str).values.T.tolist()
    y_tab = y_raw_tab_df.where(pd.notna(y_raw_tab_df), "").astype(str).values.T.tolist()

    # solve
    start_time = time.time()
    col_match = greedy_column_matching(x_tab, y_tab)
    row_match = greedy_row_matching(x_tab, y_tab, col_match)
    overlap_size = count_overlapping_cells(x_tab, y_tab, col_match, row_match)
    end_time = time.time()
    
    # results
    x_row, x_col = len(x_tab[0]), len(x_tab)
    y_row, y_col = len(y_tab[0]), len(y_tab)

    x_area = x_row * x_col
    y_area = y_row * y_col
    smaller_area = min(x_area, y_area)
    overlap_ratio = overlap_size / smaller_area if smaller_area > 0 else 0.0
    
    total_time = end_time - start_time

    print("===== Results (CR-Jaccard) =====")
    print(f"X Table Size   : {x_area} ({x_row} rows x {x_col} cols)")
    print(f"Y Table Size   : {y_area} ({y_row} rows x {y_col} cols)")
    print(f"Overlap Size   : {overlap_size}")
    print(f"Overlap Ratio  : {overlap_ratio:.4f}")
    print(f"Total Time (s) : {total_time:.4f}")

    row_map = row_match
    col_map = col_match

    # sort matched indices by index order
    matched_x_rows = sorted(row_map.keys())
    matched_x_cols = sorted(col_map.keys())
    matched_y_rows = [row_map[r] for r in matched_x_rows]
    matched_y_cols = [col_map[c] for c in matched_x_cols]

    # fill unmatched rows/columns to complete permutations
    all_x_rows = list(range(x_row))
    all_x_cols = list(range(x_col))
    all_y_rows = list(range(y_row))
    all_y_cols = list(range(y_col))

    unmatched_x_rows = [r for r in all_x_rows if r not in matched_x_rows]
    unmatched_x_cols = [c for c in all_x_cols if c not in matched_x_cols]
    unmatched_y_rows = [r for r in all_y_rows if r not in matched_y_rows]
    unmatched_y_cols = [c for c in all_y_cols if c not in matched_y_cols]

    # final permutations
    x_row_perm = matched_x_rows + unmatched_x_rows
    x_col_perm = matched_x_cols + unmatched_x_cols
    y_row_perm = matched_y_rows + unmatched_y_rows
    y_col_perm = matched_y_cols + unmatched_y_cols

    print("\n===== Permutations =====")
    print("X rows:", x_row_perm)
    print("X cols:", x_col_perm)
    print("Y rows:", y_row_perm)
    print("Y cols:", y_col_perm)


if __name__ == "__main__":
    args = parse_args()
    main(args)