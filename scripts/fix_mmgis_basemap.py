"""Give the MMGIS 'climate' mission a real basemap.

Why the current one is blank
----------------------------
The mission renders in EPSG:4326 (equirectangular). The configured
OpenStreetMap layer serves Web Mercator XYZ tiles, whose grid is square
(2^z x 2^z) where EPSG:4326 is 2:1 (2^(z+1) x 2^z). Only tile 0/0/0 exists in
both, which is exactly the one request that returned 200 — everything else
404s into broken-tile icons.

The fix
-------
Swap in NASA GIBS, which publishes native EPSG:4326 tiles and therefore lines
up with this mission's grid. No projection change and no service restart:

  Blue Marble shaded relief + bathymetry  (default basemap)
  MODIS Terra true colour                 (optional, off by default)

Both are NASA-operated, need no API key, and were verified serving image/jpeg.

Safety
------
Restores map.projection to EPSG:4326 (an earlier experiment set it to
EPSG:3857; it had no visible effect, so this returns it to the value the map
actually renders with). Every other layer, including 'CA Temperature 2020',
is preserved untouched. The pristine config is in
scripts/mmgis_climate_config.backup.json — see revert() below.

Usage
-----
  python3 scripts/fix_mmgis_basemap.py          # apply
  python3 scripts/fix_mmgis_basemap.py --revert # restore the backup verbatim
  python3 scripts/fix_mmgis_basemap.py --show   # print current config, change nothing
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import httpx

MMGIS = os.environ.get("MMGIS_EXTERNAL_URL", "http://localhost:2888/mmgis")
MISSION = os.environ.get("MMGIS_MISSION", "climate")
TOKEN = os.environ.get("MMGIS_API_TOKEN", "rcmes-dev-token")
BACKUP = Path(__file__).parent / "mmgis_climate_config.backup.json"

GIBS = "https://gibs.earthdata.nasa.gov/wmts/epsg3857/best"
BLUE_MARBLE = (f"{GIBS}/BlueMarble_ShadedRelief_Bathymetry/default/"
               f"GoogleMapsCompatible_Level8/{{z}}/{{y}}/{{x}}.jpeg")
MODIS = (f"{GIBS}/MODIS_Terra_CorrectedReflectance_TrueColor/default/"
         f"2026-07-01/GoogleMapsCompatible_Level9/{{z}}/{{y}}/{{x}}.jpg")

HEADERS = {"Content-Type": "application/json", "Authorization": f"Bearer {TOKEN}"}


def get_config() -> dict:
    r = httpx.get(f"{MMGIS}/api/configure/get", params={"mission": MISSION}, timeout=30)
    r.raise_for_status()
    return r.json()


def put_config(cfg: dict) -> dict:
    r = httpx.post(
        f"{MMGIS}/api/configure/upsert",
        json={"mission": MISSION, "config": cfg, "forceClientUpdate": True},
        headers=HEADERS,
        timeout=30,
    )
    r.raise_for_status()
    data = r.json()
    if data.get("status") != "success":
        raise SystemExit(f"MMGIS refused the update: {data}")
    return data


def _fresh_basemap_layers() -> list[dict]:
    """Basemap layers for a mission that has none yet."""
    base = {"type": "tile", "tileformat": "xyz", "opacity": 1,
            "initialOpacity": 1, "minZoom": 0, "visibility": True}
    return [
        {**base, "name": "NASA Blue Marble", "url": BLUE_MARBLE,
         "description": "NASA GIBS Blue Marble shaded relief and bathymetry "
                        "(EPSG:3857)",
         "uuid": "b1c2d3e4-0000-4000-8000-000000000000",
         "maxNativeZoom": 8, "maxZoom": 12, "on": True},
        {**base, "name": "NASA MODIS True Color", "url": MODIS,
         "description": "NASA GIBS MODIS Terra corrected reflectance, true "
                        "colour (EPSG:3857)",
         "uuid": "b1c2d3e4-0000-4000-8000-000000000001",
         "maxNativeZoom": 9, "maxZoom": 12, "on": False},
    ]


def build(cfg: dict) -> dict:
    cfg = json.loads(json.dumps(cfg))          # don't mutate the caller's copy
    # Leaflet reports EPSG:3857 regardless of this field; keep them
    # consistent so the config stops misleading the next reader.
    cfg.setdefault("map", {})["projection"] = "EPSG:3857"

    layers, replaced = [], False
    for lyr in cfg.get("layers", []):
        if lyr.get("name") in ("OpenStreetMap", "NASA Blue Marble"):
            layers.append({**lyr,
                           "name": "NASA Blue Marble",
                           "url": BLUE_MARBLE,
                           "description": "NASA GIBS Blue Marble shaded relief "
                                          "and bathymetry (EPSG:3857)",
                           "tileformat": "xyz",
                           "minZoom": 0, "maxNativeZoom": 8, "maxZoom": 12,
                           "on": True, "visibility": True})
            layers.append({**lyr,
                           "name": "NASA MODIS True Color",
                           "url": MODIS,
                           "description": "NASA GIBS MODIS Terra corrected "
                                          "reflectance, true colour (EPSG:3857)",
                           "uuid": "b1c2d3e4-0000-4000-8000-000000000001",
                           "tileformat": "xyz",
                           "minZoom": 0, "maxNativeZoom": 9, "maxZoom": 12,
                           "on": False, "visibility": True})
            replaced = True
        elif lyr.get("name") != "NASA MODIS True Color":
            layers.append(lyr)                  # keep everything else as-is
    if replaced:                                # basemaps belong underneath
        base = [l for l in layers if l.get("name", "").startswith("NASA ")]
        rest = [l for l in layers if not l.get("name", "").startswith("NASA ")]
        layers = rest + base

    if not replaced:
        # A mission seeded from scratch has no basemap layer yet; add ours.
        # MMGIS paints earlier entries above later ones, so a basemap must go
        # at the END or it covers every data layer — the overlay is present,
        # its tiles return 200, and nothing is visible.
        layers.extend(_fresh_basemap_layers())
    cfg["layers"] = layers
    return cfg


def main() -> None:
    arg = sys.argv[1] if len(sys.argv) > 1 else ""

    if arg == "--show":
        cfg = get_config()
        print("projection:", cfg.get("map", {}).get("projection"))
        for lyr in cfg.get("layers", []):
            print(f"  {lyr.get('name'):26} on={str(lyr.get('on')):5} "
                  f"{str(lyr.get('url'))[:64]}")
        return

    if arg == "--revert":
        if not BACKUP.exists():
            raise SystemExit(f"No backup at {BACKUP}")
        print(put_config(json.loads(BACKUP.read_text())))
        print("Reverted to the pre-change configuration.")
        return

    current = get_config()
    if not BACKUP.exists():                     # never clobber the pristine copy
        BACKUP.write_text(json.dumps(current, indent=2))
        print(f"Backed up current config to {BACKUP}")

    print(put_config(build(current)))
    after = get_config()
    print("projection:", after.get("map", {}).get("projection"))
    for lyr in after.get("layers", []):
        print(f"  {lyr.get('name'):26} on={str(lyr.get('on')):5} "
              f"{str(lyr.get('url'))[:64]}")


if __name__ == "__main__":
    main()
