import os
import csv
import math

def find_csv_files(directory):
    """Finds all CSVs in the current directory, excluding the output file."""
    csv_files = []
    for file in os.listdir(directory):
        if file.endswith('.csv') and 'combined' not in file:
            csv_files.append(file)
    csv_files.sort()
    return csv_files

def safe_to_int(val):
    """Converts string to int, handling 'inf', 'nan', and floats safely."""
    try:
        f_val = float(val)
        if math.isinf(f_val) or math.isnan(f_val):
            return 0
        return int(f_val)
    except (ValueError, TypeError):
        return 0

if __name__ == "__main__":
    current_directory = os.path.dirname(os.path.abspath(__file__))
    csv_files = find_csv_files(current_directory)
    result_csv = 'combined_results.csv'
    
    with open(result_csv, mode='w', newline='') as result_file:
        csv_writer = csv.writer(result_file)
        # Standard UniNDP header
        csv_writer.writerow(['workload_architecture', 'lat_optimal', 'cmd_optimal', 'pu_dram_access_optimal', 
                             'host_dram_access_optimal', 'row_change_optimal', 'lat_baseline', 'cmd_baseline', 
                             'pu_dram_access_baseline', 'host_dram_access_baseline', 'row_change_baseline'])

        for csv_file in csv_files:
            # Initialize with 10 slots (matching the header)
            csv_total_data = [0 for _ in range(10)]
            csv_file_path = os.path.join(current_directory, csv_file)
            csv_name = csv_file.split('.')[0]
            
            with open(csv_file_path, mode='r') as file:
                csv_reader = csv.reader(file)
                next(csv_reader, None)  # Skip header row
                
                for row in csv_reader:
                    if not row or len(row) < 3:
                        continue # Skip empty or malformed rows
                    
                    layer_name = row[0]
                    layer_type = row[1]
                    layer_data = row[2:] # Data starts at index 2
                    
                    # Logic for Multipliers (ResNet/VGG batch size handling)
                    multiplier = 1
                    if 'llama2' in csv_file:
                        if 'final' not in layer_name:
                            multiplier = 32 if '7B' in csv_file else 40
                    elif 'resnet' in csv_file:
                        if layer_type == 'mm' and layer_name != 'fc':
                            multiplier = 32
                    elif 'vgg' in csv_file:
                        if layer_type == 'mm':
                            multiplier = 32
                    
                    # Safely add the data columns
                    for i in range(min(len(layer_data), 10)):
                        val = safe_to_int(layer_data[i])
                        csv_total_data[i] += val * multiplier
            
            # Write final summed row for this file
            csv_writer.writerow([csv_name] + csv_total_data)

print("Done! Combined results written to combined_results.csv")
