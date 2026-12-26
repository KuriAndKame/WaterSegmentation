
from pathlib import Path
import rasterio

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

for band in ("B2", "B3", "B4", "B8", "B11", "B12"):
    path = DATA_DIR / f"{band}.tiff"

    with rasterio.open(path) as src:
        print(f"\n{band}")
        print("CRS:", src.crs)
        print("Resolution:", src.res)
        print("Shape:", src.shape)
        print("Dtype:", src.dtypes)
        print("NoData:", src.nodata)
        print("Scales:", src.scales)
        print("Offsets:", src.offsets)
