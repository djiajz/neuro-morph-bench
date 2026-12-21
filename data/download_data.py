"""Download public 3D neuron morphology (.swc) data from Allen Cell Types Database.

Supports two backends:
1. ``rest`` (default): Direct Allen Brain Atlas API v2 HTTP queries using Python's
   standard library (no ``allensdk`` installation required).
2. ``allensdk``: Uses ``allensdk.core.cell_types_cache.CellTypesCache`` when installed.

Example
-------
    python data/download_data.py --output-dir data/allen_swc --limit 30 --species "Mus musculus"
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ALLEN_RMA_URL = "https://api.brain-map.org/api/v2/data/query.json"
ALLEN_DOWNLOAD_URL = "https://api.brain-map.org/api/v2/well_known_file_download/{file_id}"
RECONSTRUCTION_FILE_TYPE = "3DNeuronReconstruction"

METADATA_FIELDS = [
    "neuron_id",
    "specimen_id",
    "specimen_name",
    "species",
    "structure_acronym",
    "structure_layer",
    "dendrite_type",
    "apical",
    "reconstruction_type",
    "well_known_file_id",
    "swc_file",
]


def _http_get_bytes(url: str, timeout: float = 30.0, retries: int = 3) -> bytes:
    """Fetch raw bytes from a URL with exponential backoff retries."""
    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "neuro-morph-bench/0.1.0"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except (urllib.error.URLError, TimeoutError) as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed to download {url} after {retries} attempts: {last_err}")


def _http_get_json(url: str, timeout: float = 30.0, retries: int = 3) -> dict[str, Any]:
    """Fetch and parse JSON from an Allen Brain Atlas API endpoint."""
    payload = _http_get_bytes(url, timeout=timeout, retries=retries)
    data = json.loads(payload.decode("utf-8"))
    if not data.get("success", False):
        raise RuntimeError(f"Allen API query failed for {url}: {data.get('msg')}")
    return data


def _query_allen_specimens_rest(
    limit: int,
    species: str | None = None,
    timeout: float = 30.0,
) -> list[dict[str, Any]]:
    """Query specimen metadata for cells that have a 3D morphology reconstruction."""
    filters = "[nr__reconstruction_type$ne'null']"
    if species:
        safe_species = species.replace("'", "")
        filters += f"[donor__species$eq'{safe_species}']"

    criteria = (
        f"model::ApiCellTypesSpecimenDetail,"
        f"rma::criteria{filters},"
        f"rma::options[num_rows$eq{limit}][order$eq'specimen__id']"
    )
    query_url = f"{ALLEN_RMA_URL}?{urllib.parse.urlencode({'criteria': criteria})}"
    data = _http_get_json(query_url, timeout=timeout)
    return list(data.get("msg", []))


def _query_reconstruction_files_rest(
    specimen_ids: list[int],
    timeout: float = 30.0,
) -> dict[int, int]:
    """Resolve specimen IDs to Allen WellKnownFile IDs for 3D SWC reconstructions."""
    if not specimen_ids:
        return {}

    id_list = ",".join(str(sid) for sid in specimen_ids)
    criteria = (
        f"model::NeuronReconstruction,"
        f"rma::criteria[specimen_id$in{id_list}][superseded$eqfalse],"
        f"rma::include,well_known_files(well_known_file_type),"
        f"rma::options[num_rows$eqall]"
    )
    query_url = f"{ALLEN_RMA_URL}?{urllib.parse.urlencode({'criteria': criteria})}"
    data = _http_get_json(query_url, timeout=timeout)

    mapping: dict[int, int] = {}
    for rec in data.get("msg", []):
        sid = rec.get("specimen_id")
        if sid is None or sid in mapping:
            continue
        for wkf in rec.get("well_known_files", []):
            wkf_type = (wkf.get("well_known_file_type") or {}).get("name", "")
            wkf_path = str(wkf.get("path", "")).lower()
            if wkf_type == RECONSTRUCTION_FILE_TYPE and wkf_path.endswith(".swc"):
                mapping[int(sid)] = int(wkf["id"])
                break
    return mapping


def download_via_rest(
    output_dir: Path,
    limit: int = 30,
    species: str | None = "Mus musculus",
    overwrite: bool = False,
    validate: bool = True,
    timeout: float = 30.0,
) -> Path:
    """Download public SWC reconstructions and metadata CSV via Allen REST API."""
    output_dir.mkdir(parents=True, exist_ok=True)
    specimens = _query_allen_specimens_rest(limit=limit, species=species, timeout=timeout)
    if not specimens:
        raise RuntimeError("No Allen Cell Types specimens matched the requested filters.")

    specimen_ids = [int(row["specimen__id"]) for row in specimens]
    file_id_map = _query_reconstruction_files_rest(specimen_ids, timeout=timeout)

    metadata_rows: list[dict[str, Any]] = []
    for row in specimens:
        sid = int(row["specimen__id"])
        wkf_id = file_id_map.get(sid)
        if wkf_id is None:
            continue

        neuron_id = f"allen_{sid}"
        swc_path = output_dir / f"{neuron_id}.swc"
        if overwrite or not swc_path.exists():
            dl_url = ALLEN_DOWNLOAD_URL.format(file_id=wkf_id)
            swc_bytes = _http_get_bytes(dl_url, timeout=timeout)
            swc_path.write_bytes(swc_bytes)

        if validate:
            _validate_downloaded_swc(swc_path)

        metadata_rows.append(
            {
                "neuron_id": neuron_id,
                "specimen_id": sid,
                "specimen_name": row.get("specimen__name", ""),
                "species": row.get("donor__species", ""),
                "structure_acronym": row.get("structure__acronym", ""),
                "structure_layer": row.get("structure__layer", ""),
                "dendrite_type": row.get("dendrite_type", ""),
                "apical": row.get("apical", ""),
                "reconstruction_type": row.get("nr__reconstruction_type", ""),
                "well_known_file_id": wkf_id,
                "swc_file": swc_path.name,
            }
        )

    metadata_path = output_dir / "metadata.csv"
    _write_metadata_csv(metadata_path, metadata_rows)
    return metadata_path


def download_via_allensdk(
    output_dir: Path,
    limit: int = 30,
    species: str | None = "Mus musculus",
    overwrite: bool = False,
    validate: bool = True,
) -> Path:
    """Download public SWC reconstructions and metadata CSV using ``allensdk``."""
    try:
        from allensdk.core.cell_types_cache import CellTypesCache
    except ImportError as exc:
        raise ImportError(
            "allensdk is not installed. Run with '--backend rest' (default) or install allensdk."
        ) from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_file = output_dir / "allensdk_manifest.json"
    ctc = CellTypesCache(manifest_file=str(manifest_file))

    cells = ctc.get_cells(species=[species] if species else None)
    reconstructed = [c for c in cells if c.get("reconstruction_type")]
    selected = sorted(reconstructed, key=lambda c: int(c["id"]))[:limit]

    metadata_rows: list[dict[str, Any]] = []
    for cell in selected:
        sid = int(cell["id"])
        neuron_id = f"allen_{sid}"
        swc_path = output_dir / f"{neuron_id}.swc"
        if overwrite or not swc_path.exists():
            ctc.get_reconstruction(sid, file_name=str(swc_path))

        if validate:
            _validate_downloaded_swc(swc_path)

        metadata_rows.append(
            {
                "neuron_id": neuron_id,
                "specimen_id": sid,
                "specimen_name": cell.get("name", ""),
                "species": cell.get("species", ""),
                "structure_acronym": cell.get("structure_area_abbrev", ""),
                "structure_layer": cell.get("structure_layer_name", ""),
                "dendrite_type": cell.get("dendrite_type", ""),
                "apical": cell.get("apical", ""),
                "reconstruction_type": cell.get("reconstruction_type", ""),
                "well_known_file_id": "",
                "swc_file": swc_path.name,
            }
        )

    metadata_path = output_dir / "metadata.csv"
    _write_metadata_csv(metadata_path, metadata_rows)
    return metadata_path


def _validate_downloaded_swc(swc_path: Path) -> None:
    """Optionally validate a downloaded SWC file using neuro_morph_bench.io_utils."""
    src_root = Path(__file__).resolve().parents[1] / "src"
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))

    from neuro_morph_bench.io_utils import load_swc, validate_tree

    df = load_swc(swc_path)
    summary = validate_tree(df)
    if summary["has_cycle"] or summary["n_roots"] < 1:
        raise ValueError(f"Downloaded SWC failed tree sanity check ({swc_path}): {summary}")


def _write_metadata_csv(metadata_path: Path, rows: list[dict[str, Any]]) -> None:
    """Write aligned neuron metadata CSV with a canonical ``neuron_id`` column."""
    with metadata_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=METADATA_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the Allen Cell Types SWC downloader."""
    parser = argparse.ArgumentParser(
        description="Download public 3D neuron morphology (.swc) files from Allen Cell Types."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/allen_swc"),
        help="Destination directory for downloaded .swc files and metadata.csv.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=30,
        help="Maximum number of reconstructed neurons to download (default: 30).",
    )
    parser.add_argument(
        "--species",
        type=str,
        default="Mus musculus",
        help="Species filter (e.g. 'Mus musculus', 'Homo sapiens', or '' for all).",
    )
    parser.add_argument(
        "--backend",
        choices=("rest", "allensdk"),
        default="rest",
        help="Download backend: direct Allen REST API ('rest') or 'allensdk'.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-download files even if they already exist locally.",
    )
    parser.add_argument(
        "--no-validate",
        action="store_true",
        help="Skip load_swc / validate_tree validation after downloading.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    species = args.species.strip() or None
    validate = not args.no_validate

    if args.backend == "allensdk":
        metadata_path = download_via_allensdk(
            output_dir=args.output_dir,
            limit=args.limit,
            species=species,
            overwrite=args.overwrite,
            validate=validate,
        )
    else:
        metadata_path = download_via_rest(
            output_dir=args.output_dir,
            limit=args.limit,
            species=species,
            overwrite=args.overwrite,
            validate=validate,
        )

    print(f"Downloaded Allen Cell Types SWC dataset to {args.output_dir}")
    print(f"Metadata written to {metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
