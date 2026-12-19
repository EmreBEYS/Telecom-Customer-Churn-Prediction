"""Download the public IBM sample data copy and record provenance."""

from __future__ import annotations

import json
import urllib.request
from datetime import datetime, timezone

from telecom_churn.data_loader import default_data_path, load_data, sha256

URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/WA_Fn-UseC_-Telco-Customer-Churn.csv"


def main() -> None:
    target = default_data_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(URL, target)  # noqa: S310
    frame = load_data(target)
    metadata = {
        "source": URL,
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "rows": len(frame),
        "columns": len(frame.columns),
        "sha256": sha256(target),
        "license_note": "Kaynak depo koşulları nedeniyle ham veri Git'e dahil edilmez.",
    }
    (target.parent / "dataset_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

