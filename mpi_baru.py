from mpi4py import MPI
import pandas as pd
import random

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

start_time = MPI.Wtime()

if rank == 0:
    df = pd.read_csv("tourism_dataset_1juta.csv", sep=";",nrows=1000000)

    df.columns = df.columns.str.strip().str.lower()

    df = df.rename(columns={
        "accommodation_available": "accommodation_availability"
    })

    df["accommodation_availability"] = df["accommodation_availability"].map({
        "Yes": 1,
        "No": 0
    })

   

    df["distance"] = [random.randint(1, 50) for _ in range(len(df))]
    df["ticket_price"] = [random.randint(10000, 100000) for _ in range(len(df))]

    data = df[[
        "visitors",
        "rating",
        "revenue",
        "accommodation_availability",
        "distance",
        "ticket_price"
    ]].values.tolist()

    alternatif = (
    df["location"] + 
    " (" + df["country"] + ")" + 
    " - " + df["category"]
).tolist()

else:
    data = None
    alternatif = None

data = comm.bcast(data, root=0)
alternatif = comm.bcast(alternatif, root=0)

w = [0.25, 0.2, 0.2, 0.15, 0.1, 0.1]
kriteria = ["benefit", "benefit", "benefit", "benefit", "cost", "cost"]

kolom_data = list(zip(*data))
normalisasi = []

for j in range(len(kolom_data)):
    kolom = kolom_data[j]
    
    if kriteria[j] == "benefit":
        max_val = max(kolom)
        normalisasi.append([data[i][j] / max_val for i in range(len(data))])
    else:
        min_val = min(kolom)
        normalisasi.append([min_val / data[i][j] for i in range(len(data))])

normalisasi = list(zip(*normalisasi))

rows = len(normalisasi)
chunk = rows // size

start = rank * chunk
end = start + chunk if rank != size - 1 else rows

local_data = normalisasi[start:end]

info_proses = comm.gather((rank, len(local_data)), root=0)

local_pref = []

for row in local_data:
    nilai = 0
    for j in range(len(w)):
        nilai += w[j] * row[j]
    local_pref.append(nilai)

all_pref = comm.gather(local_pref, root=0)

if rank == 0:
    preferensi = []
    for part in all_pref:
        preferensi.extend(part)

    hasil = list(zip(alternatif, preferensi))
    hasil.sort(key=lambda x: x[1], reverse=True)

    print("\n=== RANKING SEMUA DATA ===\n")
    for i, (nama, nilai) in enumerate(hasil[:10], start=1):  # tampil 10 teratas 
        print(f"{i}. {nama} -> {nilai:.4f}")

    end_time = MPI.Wtime()

    print("\nWaktu eksekusi:", end_time - start_time, "detik")
    print("Total data:", len(data))

    print("\nDistribusi proses:")
    for r, jumlah in sorted(info_proses):
        print(f"Proses {r} mengerjakan {jumlah} data")