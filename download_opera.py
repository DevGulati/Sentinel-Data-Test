"""
Download NASA OPERA DISP-S1 displacement data for the SF Bay Area.
Uses earthaccess for auth + CMR search, then downloads only .nc files.
"""

import sys
import earthaccess
from pathlib import Path

BBOX = (-122.8, 37.2, -121.5, 38.2)
DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
MAX_RESULTS = 10


def get_nc_urls(granules: list) -> list[tuple[str, str]]:
    """Return list of (url, filename) for .nc files only."""
    pairs = []
    for g in granules:
        for link in g.data_links(access="external"):
            if ".nc" in link and ".zarr" not in link and ".json" not in link:
                fname = link.split("/")[-1].split("?")[0]
                if not fname.endswith(".nc"):
                    fname += ".nc"
                pairs.append((link, fname))
                break  # one .nc per granule is enough
    return pairs


def main():
    print("Authenticating with NASA Earthdata ...")
    earthaccess.login(strategy="netrc")
    print("Authenticated.\n")

    print(f"Searching for OPERA DISP-S1 granules over bbox {BBOX} ...")
    results = earthaccess.search_data(
        short_name="OPERA_L3_DISP-S1_V1",
        bounding_box=BBOX,
        count=MAX_RESULTS,
    )
    if not results:
        print("No granules found.")
        sys.exit(1)
    print(f"Found {len(results)} granule(s).\n")

    nc_pairs = get_nc_urls(results)
    if not nc_pairs:
        print("No .nc download URLs found in granule links.")
        print("Available links for first granule:")
        for link in results[0].data_links():
            print(" ", link)
        sys.exit(1)

    print(f"Downloading {len(nc_pairs)} .nc file(s) ...")
    session = earthaccess.get_requests_https_session()

    for url, fname in nc_pairs:
        dest = DATA_DIR / fname
        if dest.exists():
            print(f"  Already exists: {fname}")
            continue
        print(f"  {fname} ...")
        with session.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with dest.open("wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
        print(f"    {dest.stat().st_size / 1e6:.1f} MB saved.")

    nc_files = list(DATA_DIR.glob("*.nc"))
    print(f"\nDone. {len(nc_files)} .nc file(s) in {DATA_DIR}/")
    if nc_files:
        print("Next step: run  python make_heatmap.py")


if __name__ == "__main__":
    main()
