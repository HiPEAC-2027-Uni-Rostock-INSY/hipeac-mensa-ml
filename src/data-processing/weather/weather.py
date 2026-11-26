import json

schema_version = "v1"
location = "warnemuende"
file_dir = "../../../data/raw/weather/"
filepaths = ["produkt_klima_tag_19470101_20251231_04271.txt",
             "produkt_klima_tag_20250416_20261017_04271.txt"]

json_struct = {"schema_version": schema_version}
data_list = []

start_date = 20230101
end_date = 20260930

for filepath in filepaths:
    with open(file_dir + filepath, 'r') as file:
        print(f"processing {filepath}...", end="\r")
        for line in file:
            if line.startswith("STATIONS_ID"):
                continue
            row = line.split(";")
            if start_date <= int(row[1]) <= end_date:
                date = row[1][0:4] + "-" + row[1][4:6] + "-" + row[1][6:8]
                prec = float(row[6])
                if prec < -900:
                    prec = None
                temp = float(row[13])
                data_list.append(
                    {
                        "date": date,
                        "location": location,
                        "precipitation_mm": prec,
                        "temperature_c": temp,
                    }
                )

print("")  # newline

json_struct["data"] = data_list
with open("output.json", 'w') as output_file:
    output_file.write(json.dumps(json_struct))
