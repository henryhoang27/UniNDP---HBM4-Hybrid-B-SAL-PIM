import os
import pandas as pd
import matplotlib.pyplot as plt

csv_dir = "./csv"
output_file = "summary_results.txt"
plot_dir = "./plots"
os.makedirs(plot_dir, exist_ok=True)

csv_files = [f for f in os.listdir(csv_dir) if f.endswith(".csv")]

def is_compute_layer(filename):
    lower_name = filename.lower()
    keywords_skip = ["bn", "add", "shortcut", "elewise"]
    return not any(k in lower_name for k in keywords_skip)

with open(output_file, "w") as out_f:
    if not csv_files:
        out_f.write(f"No CSV files found in {csv_dir}\n")
    else:
        for csv_file in csv_files:
            file_path = os.path.join(csv_dir, csv_file)

            if not is_compute_layer(csv_file):
                out_f.write(f"\n=== Skipping {csv_file} (non-compute layer) ===\n")
                continue

            out_f.write(f"\n=== Summary for {csv_file} ===\n")

            try:
                with open(file_path, "r") as f:
                    line = f.readline().strip()
                    if not line:
                        out_f.write("Empty CSV. Skipping.\n")
                        continue

                    # Split by comma
                    fields = line.split(",")
                    layer_name = fields[0]
                    layer_type = fields[1]
                    numbers = []
                    for val in fields[2:]:
                        try:
                            numbers.append(float(val))
                        except:
                            continue

                    if not numbers:
                        out_f.write("No numeric data found.\n")
                        continue

                    # Summary stats
                    series = pd.Series(numbers)
                    out_f.write(f"Layer: {layer_name}, Type: {layer_type}\n")
                    out_f.write(f"Values: {numbers}\n")
                    out_f.write(f"Min: {series.min()}, Mean: {series.mean():.3f}, Max: {series.max()}\n")

                    # Plot
                    plt.figure(figsize=(8,3))
                    plt.bar(range(len(numbers)), numbers)
                    plt.title(f"{layer_name} ({layer_type})")
                    plt.xlabel("Metric index")
                    plt.ylabel("Value")
                    plt.tight_layout()
                    plt.savefig(os.path.join(plot_dir, csv_file.replace(".csv",".png")))
                    plt.close()

            except Exception as e:
                out_f.write(f"Error reading CSV: {e}\n")