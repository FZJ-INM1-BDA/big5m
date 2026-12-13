"""Where a volume comes from.

A source answers two questions: which resolutions it can deliver, and how to
fetch one. The widgets only ever see this interface, so adding a backend —
EBRAINS, a data proxy, a published siibra dataset — does not touch them.

No Qt, no napari, so sources are testable on their own.
"""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

import nibabel as nib
import numpy as np

logger = logging.getLogger(__name__)

__all__ = [
    "BIGBRAIN_EXTENT_MM",
    "BackgroundTask",
    "CACHE_DIR",
    "DATA_PROXY_BUCKET",
    "DATA_PROXY_PREFIX",
    "HISTOLOGY_PREFIX",
    "DATA_PROXY_SCOPES",
    "DATA_PROXY_URL",
    "DataProxySource",
    "DEFAULT_THRESHOLD",
    "STATISTICAL_PARCELLATIONS",
    "parcellation_names",
    "DeviceLogin",
    "IAM_CLIENT_ID",
    "IAM_REALM_URL",
    "BIGBRAIN_SCALES_MM",
    "MNI_EXTENT_MM",
    "MAX_VOXELS",
    "LocalNiftiSource",
    "describe_token",
    "ebrains_token",
    "encode_url",
    "list_bucket",
    "list_catalog",
    "cached_index",
    "fetch_index",
    "index_cache_path",
    "NotInBucket",
    "NotSignedIn",
    "EbrainsSession",
    "with_fresh_token",
    "listing_cache_path",
    "listing_sizes",
    "indexed_sizes",
    "to_canonical",
    "SiibraTemplateSource",
    "VolumeSource",
    "affordable_resolutions",
    "cached_listing",
    "CORTEX_TYPES_PATH",
    "CortexType",
    "LAMINAR_ORDER",
    "NETWORKS_PARCELLATION",
    "NETWORKS_PATH",
    "NETWORK_ORDER",
    "area_networks",
    "cortex_types",
    "parcellation_sides",
]

MAX_VOXELS = 1_000_000_000
"""Largest volume to fetch without a region of interest.

BigBrain at 80 um is 4.3 GVoxel and at 20 um 278 GVoxel; offering those as a
whole-brain download only invites a swap death.
"""

BIGBRAIN_SCALES_MM = (1.3547, 0.6773, 0.3387, 0.1693, 0.0847, 0.0423, 0.0212)
"""Fallback scale list, matching the store, used when it is unreachable."""

BIGBRAIN_EXTENT_MM = (138.0, 155.5, 119.9)
"""Field of view of the BigBrain volume, from its finest scale."""

MNI_EXTENT_MM = (193.0, 229.0, 193.0)
"""Field of view of an MNI-sized brain at 1 mm."""


def to_canonical(image: nib.Nifti1Image) -> nib.Nifti1Image:
    """Reorient so that the affine is diagonal.

    siibra hands back BigBrain with a permuted, anti-diagonal affine. That
    matrix is invertible, but vispy still fails on it with "Singular matrix"
    while rendering, so every source normalizes before returning.

    Already-canonical volumes, such as the MNI NIfTI files, pass through
    unchanged.
    """
    return nib.as_closest_canonical(image)


@runtime_checkable
class VolumeSource(Protocol):
    """A volume that can be fetched, possibly at several resolutions."""

    name: str
    extent_mm: tuple[float, float, float]

    @property
    def resolutions_mm(self) -> tuple[float, ...]:
        """Resolutions this source offers, finest last."""
        ...

    def fetch(self, resolution_mm: float | None = None) -> nib.Nifti1Image:
        """Return the volume, at ``resolution_mm`` where the source allows it."""
        ...


def affordable_resolutions(
    resolutions_mm: tuple[float, ...],
    extent_mm: tuple[float, float, float] = MNI_EXTENT_MM,
    max_voxels: int = MAX_VOXELS,
) -> tuple[float, ...]:
    """Drop resolutions whose whole-brain volume would not fit in memory.

    Parameters
    ----------
    resolutions_mm : tuple of float
        Candidate resolutions.
    extent_mm : tuple of float, optional
        Field of view in millimetres, defaulting to an MNI-sized brain.
        Pass the source's own extent; BigBrain's is notably smaller.
    max_voxels : int, optional
        Upper bound on the voxel count.

    Returns
    -------
    tuple of float
        The affordable subset, in the input order.
    """
    extent = float(np.prod(extent_mm))
    return tuple(r for r in resolutions_mm if extent / r**3 <= max_voxels)


@dataclass
class LocalNiftiSource:
    """A NIfTI file on disk.

    Its resolution is whatever the header says; ``resolution_mm`` is accepted
    for interface compatibility and ignored.
    """

    path: Path | str
    name: str = ""
    extent_mm: tuple[float, float, float] = MNI_EXTENT_MM

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        if not self.name:
            self.name = self.path.name

    @property
    def resolutions_mm(self) -> tuple[float, ...]:
        zooms = nib.load(self.path).header.get_zooms()[:3]
        return (round(float(np.mean(zooms)), 4),)

    def fetch(self, resolution_mm: float | None = None) -> nib.Nifti1Image:
        return to_canonical(nib.load(self.path))


STATISTICAL_PARCELLATIONS = (
    "julich 3.1",
    "julich 3.0.3",
    "julich 2.9",
    "difumo 64",
    "difumo 128",
)
"""Parcellations offering probability maps in MNI152, coarsest first.

Kept as a list rather than discovered at run time: enumerating every
parcellation and asking each for a map takes minutes.
"""

DEFAULT_THRESHOLD = 0.2
"""Probability above which a voxel counts as part of the region."""


def parcellation_names(keys=STATISTICAL_PARCELLATIONS) -> dict[str, tuple[str, str]]:
    """Short and full name of each parcellation, as siibra records them.

    The keys are what siibra is asked with ("julich 3.1"); a person reads
    "Julich-Brain v3.1", and the full name says what it is
    ("Julich-Brain Cytoarchitectonic Atlas (v3.1)").

    Parameters
    ----------
    keys : iterable of str, optional
        siibra lookup keys.

    Returns
    -------
    dict
        ``{key: (short name, full name)}``. A key siibra does not know -
        or every key, without siibra or its configuration - is left out,
        and the caller keeps showing the key.
    """
    try:
        import siibra
    except ImportError:
        return {}
    names = {}
    for key in keys:
        try:
            found = siibra.parcellations.get(key)
        except Exception as error:  # noqa: BLE001 - offline, renamed, ...
            logger.warning("No siibra name for %s: %s", key, error)
            continue
        full = str(found.name)
        names[key] = (str(getattr(found, "shortname", "") or full), full)
    return names


def _ignore_siibra_sform_warning() -> None:
    """Silence nilearn's "no sform" warning, for siibra's own resampling.

    siibra resamples some of its labelled maps internally, from files
    whose header carries only a qform; nilearn then warns on every start.
    The maps are siibra's and so is the resampling, so the warning tells
    the user nothing they could act on. Only that message, only from
    siibra. A filter, not ``catch_warnings``: this runs in worker threads,
    and ``catch_warnings`` swaps the process-wide filter list.
    """
    import warnings

    warnings.filterwarnings(
        "ignore",
        message="The provided image has no sform",
        category=UserWarning,
        module=r"siibra\.",
    )


def parcellation_labels(parcellation: str) -> tuple:
    """A parcellation as one labelled volume, with a name per label.

    Left and right carry the same label in siibra's maps - they are
    told apart by fragment, which a merged volume no longer has - so
    each label stands for an area on both sides. That suits the use:
    mirrored areas are not independent samples of anything.

    Parameters
    ----------
    parcellation : str
        As keyed in :data:`STATISTICAL_PARCELLATIONS`.

    Returns
    -------
    tuple of (nibabel.Nifti1Image, dict)
        The labelled volume and ``{label: name}``.

    Raises
    ------
    RuntimeError
        If siibra has no labelled map for it.
    """
    import siibra

    _ignore_siibra_sform_warning()
    found = siibra.get_map(
        parcellation=parcellation, space="mni152", maptype="labelled"
    )
    image = found.fetch()
    if image is None:
        raise RuntimeError(f"siibra returned no labelled map for {parcellation}.")

    names = {}
    for region in found.regions:
        try:
            label = int(found.get_index(region).label)
        except (AttributeError, TypeError, ValueError):
            continue
        names.setdefault(label, _without_side(str(region)))
    return to_canonical(image), names


def parcellation_sides(parcellation: str) -> nib.Nifti1Image | None:
    """Which hemisphere each voxel of the labelled map belongs to.

    siibra keeps left and right as separate fragments of the labelled map;
    merged, the labels no longer say which side they are on.

    Parameters
    ----------
    parcellation : str
        As keyed in :data:`STATISTICAL_PARCELLATIONS`.

    Returns
    -------
    nibabel.Nifti1Image or None
        ``spatial.LEFT`` / ``spatial.RIGHT`` per voxel, zero elsewhere, on
        the grid of :func:`parcellation_labels`; ``None`` if the map has no
        hemisphere fragments.
    """
    import siibra

    from .spatial import LEFT, RIGHT

    _ignore_siibra_sform_warning()
    found = siibra.get_map(
        parcellation=parcellation, space="mni152", maptype="labelled"
    )
    fragments = {str(f).lower() for f in (getattr(found, "fragments", None) or ())}
    if not ({"left hemisphere", "right hemisphere"} <= fragments):
        return None
    sides = None
    for fragment, value in (("left", LEFT), ("right", RIGHT)):
        image = to_canonical(found.fetch(fragment=fragment))
        data = np.asarray(image.dataobj) > 0
        if sides is None:
            sides = np.zeros(data.shape, dtype=np.uint8)
            affine = image.affine
        sides[data] = value
    return nib.Nifti1Image(sides, affine)


def _without_side(name: str) -> str:
    """Drop a trailing hemisphere, which the merged volume cannot keep."""
    for side in (" left", " right"):
        if name.endswith(side):
            return name[: -len(side)]
    return name


CORTEX_TYPES_PATH = Path(__file__).parent / "resources" / "cortex_types_julich3.1.csv"
"""Draft typing of the Julich-Brain 3.1 areas; see resources/PROVENANCE.md."""

LAMINAR_ORDER = ("agranular", "dysgranular", "eulaminate", "koniocortex")
"""Isocortical classes from least to most granular. Anything else in the
table (allocortex, periallocortex, proisocortex, exclude) is not on this
scale."""


@dataclass(frozen=True)
class CortexType:
    """How an area is typed: by von Economo, and by its layer IV."""

    economo: int | None
    laminar: str


def cortex_types(path: Path | str = CORTEX_TYPES_PATH) -> dict[str, CortexType]:
    """Read the area-to-type table.

    A reviewer's entry, where there is one, wins over the draft's, so the
    anatomists' corrections take effect as soon as they are in the file.

    Parameters
    ----------
    path : Path or str, optional
        CSV with the columns ``area``, ``economo_type``, ``laminar_class``
        and, optionally, ``review_economo_type`` and ``review_laminar_class``.

    Returns
    -------
    dict
        ``{area name: CortexType}``, names without hemisphere.
    """
    import csv

    types = {}
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            economo = (row.get("review_economo_type") or row["economo_type"]).strip()
            laminar = (row.get("review_laminar_class") or row["laminar_class"]).strip()
            types[row["area"].strip()] = CortexType(
                economo=int(economo) if economo else None, laminar=laminar
            )
    return types


NETWORKS_PATH = Path(__file__).parent / "resources" / "networks_julich3.1.csv"
"""Draft Yeo network per Julich-Brain 3.1 area; see the PROVENANCE note
beside it and tools/network_assignment.py in big5-tools."""

NETWORKS_PARCELLATION = "julich 3.1"
"""The atlas whose areas :data:`NETWORKS_PATH` assigns. Names in other
Julich versions match only by name, not by extent, so the table does not
carry over to them."""

NETWORK_ORDER = (
    "Visual",
    "Somatomotor",
    "Dorsal attention",
    "Salience / ventral attention",
    "Limbic",
    "Frontoparietal control",
    "Default mode",
)
"""Yeo's seven networks, in Yeo's order. The table also says ``mixed``, or
nothing for an area outside every network."""


def area_networks(path: Path | str = NETWORKS_PATH) -> dict[str, str]:
    """Read the area-to-network table.

    A reviewer's entry, where there is one, wins over the draft's.

    Parameters
    ----------
    path : Path or str, optional
        CSV with the columns ``area``, ``network`` and, optionally,
        ``review_network``.

    Returns
    -------
    dict
        ``{area name: network}``, names without hemisphere; the network is
        one of :data:`NETWORK_ORDER`, ``mixed``, or empty.
    """
    import csv

    with open(path, newline="", encoding="utf-8") as handle:
        return {
            row["area"].strip(): (row.get("review_network") or row["network"]).strip()
            for row in csv.DictReader(handle)
        }


@dataclass
class SiibraTemplateSource:
    """A siibra reference template, fetched at a chosen resolution.

    The volume arrives in the template's own space — for BigBrain that is the
    histological space, not MNI. See docs/data_access.md.
    """

    template: str = "bigbrain"
    name: str = "BigBrain (siibra)"
    extent_mm: tuple[float, float, float] = BIGBRAIN_EXTENT_MM
    _scales: tuple[float, ...] | None = field(default=None, init=False, repr=False)

    def _template(self):
        try:
            import siibra
        except ImportError as error:  # pragma: no cover - depends on install
            raise RuntimeError(
                "siibra is required for this source; install the 'siibra' extra."
            ) from error
        return siibra.get_template(self.template)

    @property
    def resolutions_mm(self) -> tuple[float, ...]:
        """Scales of the precomputed store, coarsest first.

        Read from the store's ``info`` once. If that cannot be reached, the
        documented BigBrain scales are used so the UI still has a list.
        """
        if self._scales is None:
            self._scales = self._read_scales()
        return self._scales

    def _read_scales(self) -> tuple[float, ...]:
        import json
        import urllib.request

        try:
            provider = self._template()._providers["neuroglancer/precomputed"]
            url = provider._url
            if not isinstance(url, str):
                url = next(iter(url.values()))
            with urllib.request.urlopen(f"{url.rstrip('/')}/info") as response:
                info = json.load(response)
            scales = sorted(
                round(scale["resolution"][0] / 1e6, 4) for scale in info["scales"]
            )
            return tuple(reversed(scales))
        except Exception:  # noqa: BLE001 - any failure falls back to the list
            logger.warning("Could not read scales for %s", self.template)
            return BIGBRAIN_SCALES_MM

    def fetch(self, resolution_mm: float | None = None) -> nib.Nifti1Image:
        """Fetch the template, turning a silent miss into an error.

        ``NeuroglancerScale.fetch`` swallows failed chunk downloads and
        returns ``None`` once none of them succeeded. Passing that on gives a
        singular-matrix crash deep inside napari instead of a usable message.
        """
        image = self._template().fetch(resolution_mm=resolution_mm)
        if image is None:
            raise RuntimeError(
                "siibra returned no data — the precomputed store was likely "
                "unreachable. Retrying usually works, since fetched chunks "
                "are cached."
            )
        return to_canonical(image)


DATA_PROXY_URL = "https://data-proxy.ebrains.eu/api/v1"
"""Base URL of the EBRAINS Data Proxy."""

DATA_PROXY_BUCKET = "big5-toolbox"
"""Bucket holding the pre-release volumes."""

DATA_PROXY_PREFIX = "5m/"
"""Folder holding the 5M maps."""

HISTOLOGY_PREFIX = "histology/"
"""Folder holding BigBrain variants already warped into ICBM space."""

VOLUME_SUFFIXES = (".nii", ".nii.gz")
"""What a listing offers. A folder holds its own notes and licences
alongside the data, and a dropdown that offers a README is offering to
open something it cannot read."""


DATA_PROXY_SCOPES = ["openid", "profile", "email", "roles", "group", "team"]
"""Scopes needed for the proxy to see the collab Team membership.

A siibra token carries ``profile roles email openid group`` but not ``team``,
although ``team`` does appear in its audience: the client may request it, but
only as an optional scope, and ``device_flow()`` asks for none unless told
to. Bucket rights are defined by the collab's Team, so without that scope the
membership is simply absent from the token and the proxy answers 403.
"""

CACHE_DIR = Path(
    os.environ.get("BIG5_CACHE_DIR", Path.home() / ".cache" / "big5-napari")
)
"""Where downloaded volumes are kept. Override with ``$BIG5_CACHE_DIR``."""


def ebrains_token(explicit: str | None = None) -> str | None:
    """Find an EBRAINS token without triggering an interactive login.

    Checked in order: the argument, a token siibra already holds, then the
    environment variables ``HBP_AUTH_TOKEN`` and ``EBRAINS_TOKEN``. Reusing
    siibra's token means one login covers both the atlas queries and the data
    proxy.

    Parameters
    ----------
    explicit : str, optional
        Token supplied by the caller, which wins over everything else.

    Returns
    -------
    str or None
        The token, or ``None`` if none is configured.
    """
    if explicit:
        return explicit
    try:
        from siibra.retrieval.requests import EbrainsRequest
    except ImportError:
        pass
    else:
        stored = EbrainsRequest._KG_API_TOKEN
        if stored:
            return stored
    return os.environ.get("HBP_AUTH_TOKEN") or os.environ.get("EBRAINS_TOKEN")


URL_SAFE_CHARACTERS = "/:?#[]@!$&'()*+,;=%~"
"""Characters a URL may carry literally; everything else gets encoded.

``%`` is safe so that already-encoded sequences are not encoded twice.
"""


def encode_url(url: str) -> str:
    """Percent-encode what a signed URL left literal.

    Swift signs download URLs with a ``response-content-disposition`` of
    ``attachment; filename=...`` - a literal space, which urllib rejects as a
    control character.
    """
    import urllib.parse

    return urllib.parse.quote(url, safe=URL_SAFE_CHARACTERS)


def _request(url: str, token: str | None = None):
    """Open ``url``, adding a bearer token when one is available."""
    import urllib.request

    request = urllib.request.Request(encode_url(url))
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    return urllib.request.urlopen(request, timeout=60)


def listing_cache_path(bucket: str, prefix: str) -> Path:
    """Local file holding the last successful listing of ``prefix``."""
    import hashlib

    digest = hashlib.sha256(f"{bucket}/{prefix}".encode()).hexdigest()[:16]
    return CACHE_DIR / f"listing-{digest}.json"


def cached_listing(
    bucket: str = DATA_PROXY_BUCKET, prefix: str = DATA_PROXY_PREFIX
) -> tuple[str, ...]:
    """Return the stored listing, or an empty tuple if there is none.

    Lets the plugin offer the maps it already knows without a token: the
    bucket is private, but a cached volume needs no further permission.
    In the order of the folder's index where there was one, else sorted.
    """
    indexed = cached_index(prefix, bucket)
    if indexed:
        return tuple(prefix + info.file for info in indexed)
    return tuple(sorted(listing_sizes(bucket, prefix)))


def _store_listing(bucket: str, prefix: str, entries: dict) -> None:
    """Keep a listing for the next start, ``{object name: bytes}``."""
    import json

    path = listing_cache_path(bucket, prefix)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(entries))
    except OSError:
        logger.warning("Could not cache the listing")


def index_cache_path(bucket: str, prefix: str) -> Path:
    """Local copy of the last index read for ``prefix``."""
    import hashlib

    digest = hashlib.sha256(f"{bucket}/{prefix}".encode()).hexdigest()[:16]
    return CACHE_DIR / f"index-{digest}.yaml"


def cached_index(
    prefix: str = DATA_PROXY_PREFIX, bucket: str = DATA_PROXY_BUCKET
) -> tuple:
    """The folder's index as last read, or an empty tuple.

    Returns
    -------
    tuple of MapInfo
    """
    from .catalog import INDEX_NAME, parse_index

    try:
        text = index_cache_path(bucket, prefix).read_text(encoding="utf-8")
    except OSError:
        return ()
    try:
        return parse_index(text, f"{prefix}{INDEX_NAME}")
    except ValueError as error:
        logger.warning("Ignoring the cached index: %s", error)
        return ()


def fetch_index(
    prefix: str = DATA_PROXY_PREFIX,
    bucket: str = DATA_PROXY_BUCKET,
    token: str | None = None,
) -> str | None:
    """Download the folder's ``index.yaml``, or None if it has none.

    Raises
    ------
    RuntimeError
        If the data proxy cannot be reached or refuses, other than by
        saying the file is not there.
    """
    from .catalog import INDEX_NAME

    source = DataProxySource(prefix + INDEX_NAME, bucket=bucket, token=token)
    try:
        return source.download().decode("utf-8")
    except NotInBucket:
        return None


def list_catalog(
    prefix: str = DATA_PROXY_PREFIX,
    bucket: str = DATA_PROXY_BUCKET,
    token: str | None = None,
) -> tuple[str, ...]:
    """The maps a folder offers: its index if it has one, else a listing.

    With an index, exactly the maps it lists, in its order; the index is
    kept for display and for the next start without a token. Without
    one, the folder is listed as before.

    Parameters
    ----------
    prefix : str, optional
        Folder within the bucket, with its trailing slash.
    bucket : str, optional
        Bucket name.
    token : str, optional
        EBRAINS bearer token.

    Returns
    -------
    tuple of str
        Object names.

    Raises
    ------
    RuntimeError
        If the folder can be neither read nor listed.
    ValueError
        If the index is there but not one the plugin can read.
    """
    from .catalog import INDEX_NAME, parse_index

    text = fetch_index(prefix, bucket, token)
    cached = index_cache_path(bucket, prefix)
    if text is None:
        cached.unlink(missing_ok=True)
        return list_bucket(bucket, prefix, token)
    maps = parse_index(text, f"{prefix}{INDEX_NAME}")
    names = tuple(prefix + info.file for info in maps)
    try:
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_text(text, encoding="utf-8")
    except OSError:
        logger.warning("Could not cache the index")
    _store_listing(bucket, prefix, indexed_sizes(names, bucket, prefix, token))
    return names


def indexed_sizes(
    names: tuple[str, ...], bucket: str, prefix: str, token: str | None = None
) -> dict:
    """Bucket sizes of the indexed maps, 0 where unknown.

    The index alone decides what is offered; the listing is read only for
    the sizes. They are how a map replaced in the bucket under the same
    name is noticed: the cached copy no longer has the listed size and is
    downloaded again (:meth:`DataProxySource.cache_is_sound`).

    Returns
    -------
    dict
        ``{object name: bytes}``; 0 skips the size check.
    """
    try:
        list_bucket(bucket, prefix, token)
    except RuntimeError as error:
        logger.warning("Cached maps in %s go unchecked: %s", prefix, error)
        return dict.fromkeys(names, 0)
    listed = listing_sizes(bucket, prefix)
    return {name: listed.get(name, 0) for name in names}


def listing_sizes(
    bucket: str = DATA_PROXY_BUCKET, prefix: str = DATA_PROXY_PREFIX
) -> dict:
    """Object sizes from the stored listing, for checking cached files."""
    import json

    path = listing_cache_path(bucket, prefix)
    try:
        stored = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    if isinstance(stored, list):  # listings written before sizes were kept
        return dict.fromkeys(stored, 0)
    return stored


def is_volume(name: str) -> bool:
    """Whether an object in the bucket is a volume rather than a note."""
    return not name.endswith("/") and name.lower().endswith(VOLUME_SUFFIXES)


def list_bucket(
    bucket: str = DATA_PROXY_BUCKET,
    prefix: str = DATA_PROXY_PREFIX,
    token: str | None = None,
    limit: int = 200,
) -> tuple[str, ...]:
    """List the object names under ``prefix``.

    Uses the public endpoint when no token is available, which works only for
    a bucket shared from a public collab. See :func:`ebrains_token` for where
    a token is looked up.

    Parameters
    ----------
    bucket : str, optional
        Bucket name.
    prefix : str, optional
        Folder within the bucket.
    token : str, optional
        EBRAINS bearer token.
    limit : int, optional
        Maximum number of objects to return.

    Returns
    -------
    tuple of str
        Object names, sorted.

    Raises
    ------
    RuntimeError
        If the bucket cannot be listed, with the HTTP status spelled out.
    """
    import json
    import urllib.error
    import urllib.parse

    token = ebrains_token(token)
    scope = "buckets" if token else "public/buckets"
    query = urllib.parse.urlencode({"prefix": prefix, "limit": limit})
    url = f"{DATA_PROXY_URL}/{scope}/{bucket}?{query}"

    try:
        with _request(url, token) as response:
            payload = json.load(response)
    except urllib.error.HTTPError as error:
        hint = (
            " The bucket is not publicly readable. Authenticate with"
            " Sign in to EBRAINS, or set $HBP_AUTH_TOKEN."
            if error.code == 401
            else ""
        )
        kind = NotSignedIn if error.code == 401 else RuntimeError
        raise kind(f"Could not list {bucket}: HTTP {error.code}.{hint}") from error
    except OSError as error:
        raise RuntimeError(f"Could not reach the data proxy: {error}") from error

    entries = {
        entry["name"]: int(entry.get("bytes", 0))
        for entry in payload.get("objects", [])
        if "name" in entry and is_volume(entry["name"])
    }
    _store_listing(bucket, prefix, entries)
    return tuple(sorted(entries))


class NotInBucket(RuntimeError):
    """The data proxy says the object is not there (HTTP 404)."""


class NotSignedIn(RuntimeError):
    """The data proxy wants a valid EBRAINS token (HTTP 401).

    None was sent, or the one sent has expired.
    """


SIGN_IN_AGAIN = "The EBRAINS sign-in has expired; sign in again with the cloud button."
"""What a user is told when a token could not be renewed."""


@dataclass
class DataProxySource:
    """A NIfTI object in an EBRAINS Data Proxy bucket.

    The volume is downloaded whole; the bucket holds plain NIfTI files
    rather than a multiresolution store, so there is one resolution.
    """

    object_name: str
    bucket: str = DATA_PROXY_BUCKET
    token: str | None = None
    name: str = ""
    extent_mm: tuple[float, float, float] = MNI_EXTENT_MM

    def __post_init__(self) -> None:
        if not self.name:
            self.name = Path(self.object_name).name

    @property
    def url(self) -> str:
        """The API URL for this object.

        ``redirect`` only works for public resources, so an authenticated
        request asks for a temporary URL instead and follows it.
        """
        import urllib.parse

        token = self._token()
        scope = "buckets" if token else "public/buckets"
        quoted = urllib.parse.quote(self.object_name)
        redirect = "false" if token else "true"
        return f"{DATA_PROXY_URL}/{scope}/{self.bucket}/{quoted}?redirect={redirect}"

    def _token(self) -> str | None:
        return ebrains_token(self.token)

    @property
    def resolutions_mm(self) -> tuple[float, ...]:
        """Unknown before downloading, so nothing is offered."""
        return ()

    @property
    def cache_path(self) -> Path:
        """Local file for this object, whether or not it exists yet."""
        import hashlib

        key = f"{self.bucket}/{self.object_name}".encode()
        digest = hashlib.sha256(key).hexdigest()[:16]
        suffix = "".join(Path(self.object_name).suffixes[-2:]) or ".nii.gz"
        return CACHE_DIR / f"{digest}{suffix}"

    def fetch(self, resolution_mm: float | None = None) -> nib.Nifti1Image:
        """Return the volume, downloading it only if it is not cached yet."""
        path = self.cache_path
        if path.exists() and not self.cache_is_sound(path):
            logger.warning("Discarding %s: unexpected size", path.name)
            path.unlink()
        if not path.exists():
            payload = self.download()
            path.parent.mkdir(parents=True, exist_ok=True)
            # Write beside the target and rename: an interrupted download
            # must not leave a half file that later looks like a cache hit.
            partial = path.with_name(path.name + ".part")
            partial.write_bytes(payload)
            partial.replace(path)
        return to_canonical(nib.load(path))

    def cache_is_sound(self, path: Path) -> bool:
        """Whether the cached file has the size the listing reported.

        Catches a truncated download, a replaced object - and a stray file
        written by something else, which is how a 12-voxel test volume once
        ended up being served as an FA map.
        """
        folder = self.object_name.rpartition("/")[0]
        prefix = f"{folder}/" if folder else ""
        expected = listing_sizes(self.bucket, prefix).get(self.object_name, 0)
        if not expected:
            return True
        try:
            return path.stat().st_size == expected
        except OSError:
            return False

    def download(self) -> bytes:
        """Fetch the bytes, following a signed URL when authenticated."""
        import json
        import urllib.error

        token = self._token()
        try:
            with _request(self.url, token) as response:
                payload = response.read()
            if token:
                # The authenticated endpoint answers with a signed URL, not
                # the bytes; that URL carries its own credentials.
                target = json.loads(payload)["url"]
                with _request(target) as response:
                    payload = response.read()
        except urllib.error.HTTPError as error:
            kind = {404: NotInBucket, 401: NotSignedIn}.get(error.code, RuntimeError)
            raise kind(
                f"Could not download {self.object_name}: HTTP {error.code}."
            ) from error
        except (OSError, KeyError, ValueError) as error:
            raise RuntimeError(f"Could not reach the data proxy: {error}") from error
        return payload


def describe_token(token: str | None = None) -> dict:
    """Decode an EBRAINS JWT's payload without verifying it.

    A 403 from the data proxy means the token was accepted but did not carry
    the rights the bucket needs. Reading the claims says which, where the
    status code alone does not.

    Parameters
    ----------
    token : str, optional
        The token; by default whatever :func:`ebrains_token` finds.

    Returns
    -------
    dict
        The decoded claims, or ``{"error": ...}`` if it cannot be read.
    """
    import base64
    import json

    token = token or ebrains_token()
    if not token:
        return {"error": "no token"}
    parts = token.split(".")
    if len(parts) != 3:
        return {"error": "not a JWT"}
    payload = parts[1] + "=" * (-len(parts[1]) % 4)
    try:
        return json.loads(base64.urlsafe_b64decode(payload))
    except Exception as error:  # noqa: BLE001 - diagnostic helper
        return {"error": f"{type(error).__name__}: {error}"}


IAM_REALM_URL = "https://iam.ebrains.eu/auth/realms/hbp"
"""EBRAINS Keycloak realm."""

IAM_CLIENT_ID = "siibra"
"""OIDC client used for the device flow."""


def share_token_with_siibra(token: str | None) -> None:
    """Hand ``token`` to siibra, where :func:`ebrains_token` finds it.

    One login then covers the atlas queries and the data proxy. ``None``
    takes a dead token back, so the session counts as signed out.
    """
    try:
        from siibra.retrieval.requests import EbrainsRequest
    except ImportError:
        return
    # Directly rather than through set_token, which logs the token.
    EbrainsRequest._KG_API_TOKEN = token


@dataclass
class EbrainsSession:
    """A signed-in session that can renew its access token.

    EBRAINS access tokens are short-lived; the refresh token that comes
    with them lasts as long as the Keycloak session. Renewing with it
    needs no browser.
    """

    token: str
    refresh_token: str | None = None
    token_endpoint: str = ""
    client_id: str = IAM_CLIENT_ID

    def refresh(self) -> bool:
        """Swap the refresh token for a new access token.

        Returns
        -------
        bool
            Whether a new token was obtained and handed to siibra.
        """
        if not (self.refresh_token and self.token_endpoint):
            return False
        try:
            status, payload = post_form(
                self.token_endpoint,
                {
                    "grant_type": "refresh_token",
                    "client_id": self.client_id,
                    "refresh_token": self.refresh_token,
                },
            )
        except OSError as error:
            logger.warning("Could not renew the EBRAINS token: %s", error)
            return False
        token = payload.get("access_token") if status == 200 else None
        if not token:
            logger.warning("EBRAINS refused to renew the token (HTTP %s)", status)
            return False
        self.token = token
        self.refresh_token = payload.get("refresh_token") or self.refresh_token
        share_token_with_siibra(token)
        logger.info("Renewed the EBRAINS token")
        return True


def with_fresh_token(work, session: EbrainsSession | None):
    """Run ``work``; on an expired token renew it once and run it again.

    Parameters
    ----------
    work : callable
        Something that talks to the data proxy.
    session : EbrainsSession or None
        Where a new token comes from; ``None`` if nobody signed in here.

    Returns
    -------
    object
        What ``work`` returns.

    Raises
    ------
    NotSignedIn
        If the token could not be renewed. The dead token is dropped, so
        the session reads as signed out and offers to sign in again.
    """
    try:
        return work()
    except NotSignedIn:
        if session is not None and session.refresh():
            return work()
        if session is not None:
            share_token_with_siibra(None)
        raise NotSignedIn(SIGN_IN_AGAIN) from None


def post_form(url: str, data: dict) -> tuple[int, dict]:
    """POST form data to ``url``; the status and the decoded JSON body."""
    import json
    import urllib.error
    import urllib.parse
    import urllib.request

    request = urllib.request.Request(url, data=urllib.parse.urlencode(data).encode())
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        try:
            return error.code, json.loads(error.read())
        except ValueError:
            return error.code, {}


class DeviceLogin:
    """Run the EBRAINS device flow off the calling thread.

    This talks to Keycloak directly instead of going through
    ``EbrainsRequest.device_flow``, which joins the requested scopes with
    ``+``. requests then percent-encodes that plus, so Keycloak receives one
    unknown scope named ``openid+team`` and silently grants none of them --
    which is why a token kept arriving without ``team``.

    Doing it here also removes the need to capture stdout for the
    verification URL and to set SIIBRA_ENABLE_DEVICE_FLOW, since neither the
    printing nor the tty check are ours.

    The token is handed to siibra on success, so one login serves both.
    """

    def __init__(
        self, scope: list[str] | None = None, client_id: str = IAM_CLIENT_ID
    ) -> None:
        self.scope = list(scope) if scope else list(DATA_PROXY_SCOPES)
        self.client_id = client_id
        self.verification_url: str | None = None
        self.token: str | None = None
        self.session: EbrainsSession | None = None
        """The signed-in session, for renewing the token; set on success."""
        self.error: str | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Begin the flow in a daemon thread."""
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _post(self, url: str, data: dict) -> tuple[int, dict]:
        """POST form data, returning the status and decoded body."""
        return post_form(url, data)

    def _endpoints(self) -> tuple[str, str]:
        """Discover the device and token endpoints."""
        import json
        import urllib.request

        url = f"{IAM_REALM_URL}/.well-known/openid-configuration"
        with urllib.request.urlopen(url, timeout=30) as response:
            config = json.load(response)
        return config["device_authorization_endpoint"], config["token_endpoint"]

    def _run(self) -> None:
        import time

        try:
            device_endpoint, token_endpoint = self._endpoints()
            status, payload = self._post(
                device_endpoint,
                {"client_id": self.client_id, "scope": " ".join(self.scope)},
            )
            if status != 200 or "device_code" not in payload:
                self.error = (
                    f"Device authorization failed (HTTP {status}): "
                    f"{payload.get('error_description') or payload.get('error')}"
                )
                return

            self.verification_url = payload.get(
                "verification_uri_complete"
            ) or payload.get("verification_uri")
            device_code = payload["device_code"]
            interval = max(int(payload.get("interval", 5)), 1)
            deadline = time.time() + int(payload.get("expires_in", 600))

            while time.time() < deadline:
                time.sleep(interval)
                status, payload = self._post(
                    token_endpoint,
                    {
                        "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                        "client_id": self.client_id,
                        "device_code": device_code,
                    },
                )
                if status == 200:
                    self.token = payload.get("access_token")
                    if self.token:
                        self.session = EbrainsSession(
                            self.token,
                            payload.get("refresh_token"),
                            token_endpoint,
                            self.client_id,
                        )
                    self._share_with_siibra()
                    return
                error = payload.get("error")
                if error == "authorization_pending":
                    continue
                if error == "slow_down":
                    interval += 1
                    continue
                self.error = payload.get("error_description") or error or "denied"
                return
            self.error = "Timed out waiting for the browser confirmation."
        except Exception as error:  # noqa: BLE001 - reported to the user
            self.error = f"{type(error).__name__}: {error}"

    def _share_with_siibra(self) -> None:
        """Let siibra use the same token, so one login covers both."""
        if self.token:
            share_token_with_siibra(self.token)


class BackgroundTask:
    """Run a callable in a daemon thread and keep its outcome.

    The same shape as :class:`DeviceLogin`: start it, poll ``running``, then
    read ``result`` or ``error``. Qt stays out of here so the work itself
    remains testable without a GUI.
    """

    def __init__(self, work, label: str = "") -> None:
        self._work = work
        self.label = label
        self.result = None
        self.error: str | None = None
        self.failure: Exception | None = None
        """The exception behind :attr:`error`, for telling kinds apart."""
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            self.result = self._work()
        except Exception as error:  # noqa: BLE001 - reported to the user
            self.failure = error
            self.error = str(error) or type(error).__name__

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def wait(self, timeout: float = 30) -> None:
        """Block until the work finishes. For tests and scripts, not the GUI."""
        if self._thread is not None:
            self._thread.join(timeout)
