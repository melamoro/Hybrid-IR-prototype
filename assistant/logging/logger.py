import csv

def append_data_to_file(data):
    file_path = '/Users/melamoro/concierge_assistant/data/logs.csv'
    with open(file_path, mode='a', newline='') as file:
        writer_object = csv.writer(file)
        # Write the new row
        writer_object.writerow(data)