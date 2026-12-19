import os, json, gzip, shutil, tarfile, urllib.request, concurrent.futures

os.makedirs(r"C:\NOAA_Survey\kmall", exist_ok=True)
os.makedirs(r"C:\NOAA_Survey\svp", exist_ok=True)

with open(r"C:\NOAA_Survey\manifest.json", "r") as f:
    manifest = json.load(f)

def download_and_gunzip(item):
    url = item["url"]
    out_kmall = os.path.join(r"C:\NOAA_Survey\kmall", item["kmall_filename"])
    if os.path.exists(out_kmall) and os.path.getsize(out_kmall) > 10_000_000:
        return (item["kmall_filename"], os.path.getsize(out_kmall), "cached")
    tmp_gz = out_kmall + ".gz"
    urllib.request.urlretrieve(url, tmp_gz)
    with gzip.open(tmp_gz, "rb") as f_in, open(out_kmall, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out, length=4*1024*1024)
    os.remove(tmp_gz)
    return (item["kmall_filename"], os.path.getsize(out_kmall), "downloaded")

# Download & extract SVP archive
svp_tar = r"C:\NOAA_Survey\svp\FH2402T_SVP.tar.gz"
if not os.path.exists(svp_tar):
    urllib.request.urlretrieve(manifest["svp_archive_url"], svp_tar)
with tarfile.open(svp_tar, "r:gz") as tf:
    tf.extractall(r"C:\NOAA_Survey\svp")

print("SVP archive extracted. Starting parallel download of", len(manifest["kmall_files"]), "NOAA .kmall.gz files...")
total_bytes = 0
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
    for name, sz, status in ex.map(download_and_gunzip, manifest["kmall_files"]):
        total_bytes += sz
        print(f"  [{status}] {name}: {sz/1e6:.1f} MB")

print(f"TOTAL UNCOMPRESSED: {total_bytes/1e9:.3f} GB across {len(manifest['kmall_files'])} files")
