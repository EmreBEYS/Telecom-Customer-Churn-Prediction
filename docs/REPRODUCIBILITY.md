# Tekrar üretme

Python 3.12 ile `pip install -e . -r requirements.txt`, `python scripts/download_data.py`, `python main.py --stage evaluate` çalıştırın. Kayıtlı sonuçlarda test yenilenmez. `python main.py --stage optimize` aramayı yerel model yoksa çalıştırır. Tohum 42 olsa da SQLite üzerinden devam edildiğinde TPE örnekleme sırası değişebilir.
