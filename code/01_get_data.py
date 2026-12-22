"""Fetch the five raw files of the Winterthur rent-gap project into data/raw/.

    python code/01_get_data.py            # fetch only the files that are missing
    python code/01_get_data.py --force    # fetch all five again, replacing the copies

The repository already contains the files as fetched on 21 October 2026. The providers revise
their data (the city revised its sitting-tenant rents on 3 November 2026), so fetching again
with --force can change the results.

Sources, all public and free, no key needed:
  - City of Winterthur, published in the Canton of Zurich open-data catalogue
    (daten.statistik.zh.ch, also listed on opendata.swiss): asking vs. sitting-tenant rents;
    asking rents and prices from listings; vacant flats since 1984.
  - Swiss National Bank data portal (data.snb.ch): cubes zikrepro (mortgage rates on new
    loans) and rendoblim (Confederation bond yields).

Written with Claude Code (Anthropic); see the declaration in the paper's appendix.
"""

import argparse
from datetime import date
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

DATA_RAW = Path(__file__).resolve().parent.parent / "data" / "raw"

CANTON_OGD = "https://daten.statistik.zh.ch/ogd/daten/ressourcen/"
SNB_CUBE = "https://data.snb.ch/api/cube/{}/data/csv/en"
FILES = {
    "winterthur_asking_vs_existing_rents.csv": CANTON_OGD + "KTZH_00003156_00006770.csv",
    "winterthur_listings_rent_price.csv": CANTON_OGD + "KTZH_00003153_00006764.csv",
    "winterthur_vacancy.csv": CANTON_OGD + "KTZH_00002582_00005283.csv",
    "snb_zikrepro.csv": SNB_CUBE.format("zikrepro"),
    "snb_rendoblim.csv": SNB_CUBE.format("rendoblim"),
}


def session_with_retries():
    """A requests session that retries failed connections and server errors three times,
    waiting longer each time."""
    retry = Retry(total=3, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504])
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.headers["User-Agent"] = "winterthur-rent-gap (student project)"
    return session


def fetch(force=False):
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    session = session_with_retries()
    fetched = []
    for name, url in FILES.items():
        target = DATA_RAW / name
        if target.exists() and not force:
            print(f"{name}: already there, kept")
            continue
        response = session.get(url, timeout=120)
        response.raise_for_status()
        target.write_bytes(response.content)
        fetched.append(name)
        print(f"{name}: {len(response.content):,} bytes from {url}")
    if fetched:
        log = [f"Downloaded on {date.today():%Y-%m-%d}"] + [f"{n}: {FILES[n]}" for n in fetched]
        (DATA_RAW / "download_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="replace files already in data/raw")
    fetch(force=parser.parse_args().force)
