#@title 12 · Pack the results
zip_path = os.path.join(ROOT, 'DQ_Twin_Bench_v3_results' + ('_smoke' if SMOKE else '') + '.zip')
with zipfile.ZipFile(_tmp(zip_path), 'w', zipfile.ZIP_DEFLATED) as z:
    for f in sorted(glob.glob(os.path.join(ROOT, 'results', '**', '*'), recursive=True)) + [os.path.join(ROOT, 'config.json')]:
        if os.path.isfile(f):
            z.write(f, os.path.relpath(f, ROOT))
os.replace(_tmp(zip_path), zip_path)
log('results packed:', zip_path, f'({os.path.getsize(zip_path) / 1e6:.1f} MB)')
log('datasets included:', DATASETS, '| battery dataset', 'included' if BATT_OK else 'NOT included')
if IN_COLAB and not SMOKE:
    from google.colab import files
    files.download(zip_path)
