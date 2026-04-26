import os
import argparse
import pandas as pd
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
import json
import time
import ast


api_key = os.environ.get("OPENAI_API_KEY")
if not api_key:
    raise ValueError("OPENAI_API_KEY environment variable is not set. Run: export OPENAI_API_KEY=<your_key_here>")
base_url = 'https://api.openai.com/v1'
model = 'gpt-4.1'


llm = ChatOpenAI(
    model=model,
    openai_api_base=base_url,
    openai_api_key=api_key,
    temperature=0
)

overlap_detection_prompt = PromptTemplate.from_template("""
You are a combinatorial-optimization expert.

# Goal:
Given two rectangular tables of cell values (strings or numbers) you must find row and column permutations for each table that maximise the number of cells whose values match exactly in the same (row, column) position after the permutations.                                                        

Return:
a. The maximum overlap size (i.e., number of overlapping cells).
b. The four permutations (row and column for each table) that achieve this.  

Think step-by-step internally, but output only the final JSON object described in "Output format". Do not reveal intermediate reasoning.

# Input Format:
Each table is given as rows of values, with each row represented using pipes "|" to separate columns. 
                                                        
## Input Example:

Table 1: 
| A | B |
| C | D |
| E | F |

Table 2: 
| F | E |
| B | A |
| D | C |

# Output Format:
Please output only the raw JSON object without any explanation or formatting — do not wrap the output in triple backticks or add a language label. Format:
{{
  "max_overlap_size": int, // total number of matching cells after optimal permutation
  "row_perm_table1": list of int, // new row order for table1 (0-based indices)
  "col_perm_table1": list of int, // new column order for table1
  "row_perm_table2": list of int, // new row order for table2
  "col_perm_table2": list of int, // new column order for table2
}}

## Output Example:
{{
  "max_overlap_size": 5,
  "row_perm_table1": [2, 0, 1],
  "col_perm_table1": [0, 1],
  "row_perm_table2": [0, 1, 2],
  "col_perm_table2": [1, 0],
}}

# Step-by-step Example:

Starting with the example tables:
                                                        
Table 1:
| A | B |
| C | D |
| E | F |

Table 2:
| F | E |
| X | A |
| D | C |

## Step 1: Apply row permutation to Table 1: [2, 0, 1]

Table 1 rows reordered:
| E | F |  (row 2)
| A | B |  (row 0)
| C | D |  (row 1)

## Step 2: Apply column permutation to Table 1: [0, 1] (no change)

Table 1 columns stay the same:
| E | F |
| A | B |
| C | D |

## Step 3: Apply row permutation to Table 2: [0, 1, 2] (no change)

Table 2 rows stay the same:
| F | E |
| X | A |
| D | C |

## Step 4: Apply column permutation to Table 2: [1, 0]

Table 2 columns reordered:
| E | F |
| A | X |
| C | D |

## Step 5: Compare the tables cell-by-cell:

Both tables now look like:
                                               
Table 1:
| E | F |
| A | B |
| C | D |

Table 2:
| E | F |
| A | X |
| C | D |

All 5 cells (E, F, A, C, D) match exactly at same position, which is the maximum overlap size.

## Step 6: Output the results:
{{
  "max_overlap_size": 5,
  "row_perm_table1": [2, 0, 1],
  "col_perm_table1": [0, 1],
  "row_perm_table2": [0, 1, 2],
  "col_perm_table2": [1, 0],
}}

# Input:
Table 1:
{table1}

Table 2: 
{table2}

# Output:
""")
overlap_detection_prompt = overlap_detection_prompt | llm


def overlap_detect(x_tab_str, y_tab_str):
    """Invokes the LLM with the serialized table strings."""
    response = overlap_detection_prompt.invoke({"table1": x_tab_str, "table2": y_tab_str})
    return response.content.strip()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--x", type=str, required=True, help="CSV filename for table x")
    parser.add_argument("--y", type=str, required=True, help="CSV filename for table y")
    parser.add_argument("--xh", type=int, default=0, help="Number of header rows to skip in table x")
    parser.add_argument("--yh", type=int, default=0, help="Number of header rows to skip in table y")
    return parser.parse_args()


def serialize_table(input_table_rows):
    serialize_str = ""
    for row in input_table_rows:
        row = [str(_) for _ in row]
        serialize_str += "| " + " | ".join(row) + " |" + "\n"
    return serialize_str


def main(args):
    x_filepath = f"{args.x}.csv"
    y_filepath = f"{args.y}.csv"
    
    # load raw tables, skip specified header rows
    x_raw_tab_df = pd.read_csv(x_filepath, skiprows=args.xh, header=None)
    y_raw_tab_df = pd.read_csv(y_filepath, skiprows=args.yh, header=None)
    
    # convert df to lists of lists (rows, for serialize_table)
    x_tab_rows = x_raw_tab_df.where(pd.notna(x_raw_tab_df), "").astype(str).values.tolist()
    y_tab_rows = y_raw_tab_df.where(pd.notna(y_raw_tab_df), "").astype(str).values.tolist()
    
    # Get table dims
    x_row, x_col = len(x_tab_rows), len(x_tab_rows[0])
    y_row, y_col = len(y_tab_rows), len(y_tab_rows[0])
    
    # serialize for LLM
    x_tab_str = serialize_table(x_tab_rows)
    y_tab_str = serialize_table(y_tab_rows)

    # solve
    start_time = time.time()
    output_str = ""
    output_object = {}
    output_str = overlap_detect(x_tab_str, y_tab_str)
    try:
        output_object = json.loads(output_str)
    except Exception:
        output_object = ast.literal_eval(output_str)
    end_time = time.time()
    
    # results
    overlap_size = output_object.get("max_overlap_size", 0)
    x_row_perm   = output_object.get("row_perm_table1", [])
    x_col_perm   = output_object.get("col_perm_table1", [])
    y_row_perm   = output_object.get("row_perm_table2", [])
    y_col_perm   = output_object.get("col_perm_table2", [])
    
    x_area = x_row * x_col
    y_area = y_row * y_col
    smaller_area = min(x_area, y_area)
    overlap_ratio = overlap_size / smaller_area if smaller_area > 0 else 0.0
    
    total_time = end_time - start_time

    print("===== Results (LLM) =====")
    print(f"X Table Size   : {x_area} ({x_row} rows x {x_col} cols)")
    print(f"Y Table Size   : {y_area} ({y_row} rows x {y_col} cols)")
    print(f"Overlap Size   : {overlap_size}")
    print(f"Overlap Ratio  : {overlap_ratio:.4f}")
    print(f"Total Time (s) : {total_time:.4f}")
    
    print("\n===== Permutations (LLM) =====")
    print("X rows:", x_row_perm)
    print("X cols:", x_col_perm)
    print("Y rows:", y_row_perm)
    print("Y cols:", y_col_perm)
    
    print("\n===== Raw LLM Output =====")
    print(output_str)


if __name__ == "__main__":
    args = parse_args()
    main(args)
