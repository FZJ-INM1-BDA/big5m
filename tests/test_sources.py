"""Volume sources, exercised without Qt, napari or the network."""

import nibabel as nib
import numpy as np
import pytest

from big5_napari import sources
from big5_napari.sources import (
    BIGBRAIN_EXTENT_MM,
    BIGBRAIN_SCALES_MM,
    DATA_PROXY_SCOPES,
    BackgroundTask,
    DataProxySource,
    DeviceLogin,
    LocalNiftiSource,
    SiibraTemplateSource,
    VolumeSource,
    affordable_resolutions,
    describe_token,
    ebrains_token,
    encode_url,
    list_bucket,
    to_canonical,
)


def test_local_source_satisfies_the_protocol(write_nifti, volumes):
    source = LocalNiftiSource(write_nifti(volumes[0]))

    assert isinstance(source, VolumeSource)


def test_local_source_returns_the_file(write_nifti, volumes, affine):
    path = write_nifti(volumes[0], "bigbrain.nii.gz")
    source = LocalNiftiSource(path)

    image = source.fetch()

    np.testing.assert_allclose(image.get_fdata(), volumes[0], rtol=1e-6)
    np.testing.assert_allclose(image.affine, affine)


def test_local_source_names_itself_after_the_file(write_nifti, volumes):
    source = LocalNiftiSource(write_nifti(volumes[0], "bigbrain.nii.gz"))

    assert source.name == "bigbrain.nii.gz"


def test_local_source_reports_the_header_resolution(write_nifti, volumes):
    """The fixture affine is 2 mm isotropic."""
    source = LocalNiftiSource(write_nifti(volumes[0]))

    assert source.resolutions_mm == (2.0,)


def test_local_source_ignores_a_requested_resolution(write_nifti, volumes):
    """A file has the resolution it has; the argument exists for the interface."""
    source = LocalNiftiSource(write_nifti(volumes[0]))

    image = source.fetch(resolution_mm=0.32)

    assert image.shape == volumes[0].shape


def test_siibra_source_satisfies_the_protocol():
    assert isinstance(SiibraTemplateSource(), VolumeSource)


def test_siibra_source_falls_back_when_the_store_is_unreachable(monkeypatch):
    source = SiibraTemplateSource()
    monkeypatch.setattr(
        SiibraTemplateSource,
        "_template",
        lambda self: 1 / 0,  # raises
    )

    assert source.resolutions_mm == BIGBRAIN_SCALES_MM


def test_siibra_source_caches_the_scales(monkeypatch):
    source = SiibraTemplateSource()
    calls = []
    monkeypatch.setattr(
        SiibraTemplateSource,
        "_read_scales",
        lambda self: calls.append(1) or (1.0, 0.5),
    )

    assert source.resolutions_mm == source.resolutions_mm
    assert len(calls) == 1


class TestAffordableResolutions:
    """Whole-brain fetches must stay within memory."""

    def test_bigbrain_fine_scales_are_rejected(self):
        """Thresholds match the real store: 80 um is 4.3 G, 160 um is 0.54 G."""
        affordable = affordable_resolutions(BIGBRAIN_SCALES_MM, BIGBRAIN_EXTENT_MM)

        assert 0.0212 not in affordable  # 278 GVoxel
        assert 0.0847 not in affordable  # 4.3 GVoxel
        assert 0.1693 in affordable  # 0.54 GVoxel
        assert 1.3547 in affordable

    def test_order_is_preserved(self):
        affordable = affordable_resolutions((1.0, 0.5, 0.25))

        assert affordable == (1.0, 0.5, 0.25)

    def test_a_larger_budget_admits_more(self):
        lean = affordable_resolutions(BIGBRAIN_SCALES_MM, BIGBRAIN_EXTENT_MM)
        generous = affordable_resolutions(
            BIGBRAIN_SCALES_MM, BIGBRAIN_EXTENT_MM, max_voxels=10**11
        )

        assert set(lean) < set(generous)


@pytest.mark.network
def test_siibra_source_reads_the_real_scales():
    """Deselected by default; run with -m network."""
    scales = SiibraTemplateSource().resolutions_mm

    assert scales == BIGBRAIN_SCALES_MM


def test_siibra_source_rejects_a_silent_miss(monkeypatch):
    """siibra returns None when every chunk download failed."""

    class _Template:
        def fetch(self, **kwargs):
            return None

    monkeypatch.setattr(SiibraTemplateSource, "_template", lambda self: _Template())

    with pytest.raises(RuntimeError, match="returned no data"):
        SiibraTemplateSource().fetch(resolution_mm=1.0)


class TestCanonicalOrientation:
    """vispy crashes on a permuted affine, so sources must normalize."""

    @staticmethod
    def _permuted(data, resolution=0.3387):
        affine = np.zeros((4, 4))
        affine[0, 2] = affine[2, 0] = resolution
        affine[1, 1] = 0.32
        affine[3, 3] = 1.0
        affine[:3, 3] = [-70.67, -70.0, -58.78]
        return nib.Nifti1Image(data, affine)

    def test_permuted_affine_becomes_diagonal(self, volumes):
        image = self._permuted(volumes[0])
        assert np.linalg.det(image.affine) < 0

        canonical = to_canonical(image)

        off_diagonal = canonical.affine[:3, :3] - np.diag(
            np.diag(canonical.affine[:3, :3])
        )
        assert not off_diagonal.any()

    def test_canonical_volume_passes_through(self, write_nifti, volumes, affine):
        image = nib.load(write_nifti(volumes[0]))

        canonical = to_canonical(image)

        np.testing.assert_allclose(canonical.affine, affine)
        np.testing.assert_allclose(canonical.get_fdata(), image.get_fdata())

    def test_local_source_returns_canonical_data(self, tmp_path, volumes):
        path = tmp_path / "permuted.nii.gz"
        nib.save(self._permuted(volumes[0]), path)

        image = LocalNiftiSource(path).fetch()

        assert np.linalg.det(image.affine) > 0


class _Response:
    """Stands in for urlopen's context manager."""

    def __init__(self, payload: bytes):
        self._payload = payload

    def read(self):
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


LISTING = {
    "container": "big5-toolbox",
    "prefix": "maps/",
    "objects": [
        {"name": "maps/", "bytes": 0},
        {"name": "maps/FA.nii.gz", "bytes": 14_000_000},
        {"name": "maps/bigbrain.nii.gz", "bytes": 5_000_000},
        {"name": "maps/ReHo.nii.gz", "bytes": 7_000_000},
    ],
}


class TestListBucket:
    """Parsing follows the Data Proxy's StorageApiResponse schema."""

    @staticmethod
    def _patch(monkeypatch, payload=LISTING, seen=None):
        import json

        def fake(url, token=None):
            if seen is not None:
                seen.append((url, token))
            return _Response(json.dumps(payload).encode())

        monkeypatch.setattr(sources, "_request", fake)

    def test_returns_object_names_sorted(self, monkeypatch):
        self._patch(monkeypatch)

        assert list_bucket() == (
            "maps/FA.nii.gz",
            "maps/ReHo.nii.gz",
            "maps/bigbrain.nii.gz",
        )

    def test_folder_entries_are_dropped(self, monkeypatch):
        self._patch(monkeypatch)

        assert "maps/" not in list_bucket()

    def test_public_endpoint_without_a_token(self, monkeypatch):
        seen = []
        monkeypatch.delenv("EBRAINS_TOKEN", raising=False)
        self._patch(monkeypatch, seen=seen)

        list_bucket()

        url, token = seen[0]
        assert "/public/buckets/" in url
        assert token is None

    def test_token_switches_to_the_private_endpoint(self, monkeypatch):
        seen = []
        self._patch(monkeypatch, seen=seen)

        list_bucket(token="secret")

        url, token = seen[0]
        assert "/public/buckets/" not in url
        assert token == "secret"

    def test_token_is_taken_from_the_environment(self, monkeypatch):
        seen = []
        monkeypatch.setenv("EBRAINS_TOKEN", "from-env")
        self._patch(monkeypatch, seen=seen)

        list_bucket()

        assert seen[0][1] == "from-env"

    def test_unauthorized_explains_itself(self, monkeypatch):
        import urllib.error

        def fake(url, token=None):
            raise urllib.error.HTTPError(url, 401, "Unauthorized", {}, None)

        monkeypatch.setattr(sources, "_request", fake)

        with pytest.raises(RuntimeError, match="HBP_AUTH_TOKEN"):
            list_bucket()

    def test_network_failure_is_reported(self, monkeypatch):
        def fake(url, token=None):
            raise OSError("name resolution failed")

        monkeypatch.setattr(sources, "_request", fake)

        with pytest.raises(RuntimeError, match="Could not reach"):
            list_bucket()


class TestDataProxySource:
    def test_satisfies_the_protocol(self):
        assert isinstance(DataProxySource("maps/FA.nii.gz"), VolumeSource)

    def test_names_itself_after_the_object(self):
        assert DataProxySource("maps/FA.nii.gz").name == "FA.nii.gz"

    def test_public_url_without_a_token(self, monkeypatch):
        monkeypatch.delenv("EBRAINS_TOKEN", raising=False)

        url = DataProxySource("maps/FA.nii.gz").url

        assert "/public/buckets/big5-toolbox/" in url
        assert url.endswith("?redirect=true")

    def test_fetch_downloads_and_canonicalizes(
        self, monkeypatch, tmp_path, volumes, affine
    ):
        path = tmp_path / "src.nii.gz"
        nib.save(nib.Nifti1Image(volumes[0], affine), path)
        payload = path.read_bytes()
        monkeypatch.setattr(
            sources, "_request", lambda url, token=None: _Response(payload)
        )

        image = DataProxySource("maps/FA.nii.gz").fetch()

        np.testing.assert_allclose(image.get_fdata(), volumes[0], rtol=1e-6)

    def test_download_failure_is_reported(self, monkeypatch):
        import urllib.error

        def fake(url, token=None):
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)

        monkeypatch.setattr(sources, "_request", fake)

        with pytest.raises(RuntimeError, match="HTTP 404"):
            DataProxySource("maps/missing.nii.gz").fetch()


class TestEbrainsToken:
    """One login should cover siibra and the data proxy."""

    @staticmethod
    def _clear(monkeypatch):
        for name in ("HBP_AUTH_TOKEN", "EBRAINS_TOKEN"):
            monkeypatch.delenv(name, raising=False)
        from siibra.retrieval.requests import EbrainsRequest

        monkeypatch.setattr(EbrainsRequest, "_KG_API_TOKEN", None)

    def test_explicit_token_wins(self, monkeypatch):
        monkeypatch.setenv("HBP_AUTH_TOKEN", "from-env")

        assert ebrains_token("explicit") == "explicit"

    def test_siibras_token_is_reused(self, monkeypatch):
        self._clear(monkeypatch)
        from siibra.retrieval.requests import EbrainsRequest

        monkeypatch.setattr(EbrainsRequest, "_KG_API_TOKEN", "siibra-token")

        assert ebrains_token() == "siibra-token"

    def test_hbp_auth_token_is_the_next_choice(self, monkeypatch):
        self._clear(monkeypatch)
        monkeypatch.setenv("HBP_AUTH_TOKEN", "hbp")

        assert ebrains_token() == "hbp"

    def test_ebrains_token_is_the_last_resort(self, monkeypatch):
        self._clear(monkeypatch)
        monkeypatch.setenv("EBRAINS_TOKEN", "fallback")

        assert ebrains_token() == "fallback"

    def test_none_when_nothing_is_configured(self, monkeypatch):
        self._clear(monkeypatch)

        assert ebrains_token() is None

    def test_lookup_never_starts_a_login(self, monkeypatch):
        """Reading the stored token must not trigger the device flow."""
        self._clear(monkeypatch)
        from siibra.retrieval.requests import EbrainsRequest

        def boom(*args, **kwargs):
            raise AssertionError("device flow started")

        monkeypatch.setattr(EbrainsRequest, "device_flow", boom)
        monkeypatch.setattr(EbrainsRequest, "fetch_token", boom)

        assert ebrains_token() is None


class TestDescribeToken:
    """A 403 needs the token's claims to explain itself."""

    @staticmethod
    def _jwt(claims: dict) -> str:
        import base64
        import json

        def encode(data):
            raw = json.dumps(data).encode()
            return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()

        return f"{encode({'alg': 'RS256'})}.{encode(claims)}.signature"

    def test_claims_are_decoded(self):
        token = self._jwt({"aud": "data-proxy", "scope": "openid profile"})

        assert describe_token(token)["scope"] == "openid profile"

    def test_padding_is_restored(self):
        """Base64url in JWTs has its padding stripped."""
        token = self._jwt({"a": "x" * 5})

        assert describe_token(token)["a"] == "x" * 5

    def test_missing_token_is_reported(self, monkeypatch):
        monkeypatch.setattr(sources, "ebrains_token", lambda explicit=None: None)

        assert describe_token()["error"] == "no token"

    def test_non_jwt_is_reported(self):
        assert describe_token("not-a-jwt")["error"] == "not a JWT"

    def test_garbage_payload_is_reported(self):
        assert "error" in describe_token("a.!!!.c")


class TestDeviceLogin:
    """The flow runs off the caller's thread and must send real scopes."""

    ENDPOINTS = ("https://iam/device", "https://iam/token")

    def _patch(self, monkeypatch, posts, responses):
        monkeypatch.setattr(
            DeviceLogin, "_endpoints", lambda self: TestDeviceLogin.ENDPOINTS
        )

        def fake_post(self, url, data):
            posts.append((url, data))
            return responses.pop(0)

        monkeypatch.setattr(DeviceLogin, "_post", fake_post)
        monkeypatch.setattr(DeviceLogin, "_share_with_siibra", lambda self: None)

    def test_scopes_are_space_separated(self, monkeypatch):
        """siibra joined them with '+', which Keycloak read as one scope."""
        posts = []
        self._patch(
            monkeypatch,
            posts,
            [
                (
                    200,
                    {
                        "device_code": "d",
                        "verification_uri_complete": "https://go",
                        "interval": 0,
                    },
                ),
                (200, {"access_token": "tok"}),
            ],
        )
        login = DeviceLogin(scope=["openid", "team"])

        login.start()
        login._thread.join(timeout=5)

        assert posts[0][1]["scope"] == "openid team"
        assert "+" not in posts[0][1]["scope"]

    def test_team_is_requested_by_default(self, monkeypatch):
        posts = []
        self._patch(
            monkeypatch,
            posts,
            [
                (
                    200,
                    {
                        "device_code": "d",
                        "verification_uri_complete": "https://go",
                        "interval": 0,
                    },
                ),
                (200, {"access_token": "tok"}),
            ],
        )

        login = DeviceLogin()
        login.start()
        login._thread.join(timeout=5)

        assert "team" in posts[0][1]["scope"].split()

    def test_url_comes_from_the_response_not_stdout(self, monkeypatch):
        self._patch(
            monkeypatch,
            [],
            [
                (
                    200,
                    {
                        "device_code": "d",
                        "verification_uri_complete": "https://iam/device?code=AB",
                        "interval": 0,
                    },
                ),
                (200, {"access_token": "tok"}),
            ],
        )
        login = DeviceLogin()

        login.start()
        login._thread.join(timeout=5)

        assert login.verification_url == "https://iam/device?code=AB"
        assert login.token == "tok"

    def test_pending_authorization_keeps_polling(self, monkeypatch):
        posts = []
        self._patch(
            monkeypatch,
            posts,
            [
                (
                    200,
                    {
                        "device_code": "d",
                        "verification_uri_complete": "https://go",
                        "interval": 0,
                    },
                ),
                (400, {"error": "authorization_pending"}),
                (400, {"error": "authorization_pending"}),
                (200, {"access_token": "tok"}),
            ],
        )
        login = DeviceLogin()

        login.start()
        login._thread.join(timeout=5)

        assert login.token == "tok"
        assert len(posts) == 4

    def test_denial_stops_the_flow(self, monkeypatch):
        self._patch(
            monkeypatch,
            [],
            [
                (
                    200,
                    {
                        "device_code": "d",
                        "verification_uri_complete": "https://go",
                        "interval": 0,
                    },
                ),
                (400, {"error": "access_denied", "error_description": "User rejected"}),
            ],
        )
        login = DeviceLogin()

        login.start()
        login._thread.join(timeout=5)

        assert login.error == "User rejected"
        assert login.token is None

    def test_device_authorization_failure_is_reported(self, monkeypatch):
        self._patch(
            monkeypatch,
            [],
            [
                (401, {"error": "invalid_client"}),
            ],
        )
        login = DeviceLogin()

        login.start()
        login._thread.join(timeout=5)

        assert "invalid_client" in login.error
        assert login.verification_url is None

    def test_starting_twice_runs_one_flow(self, monkeypatch):
        posts = []
        self._patch(
            monkeypatch,
            posts,
            [
                (
                    200,
                    {
                        "device_code": "d",
                        "verification_uri_complete": "https://go",
                        "interval": 0,
                    },
                ),
                (200, {"access_token": "tok"}),
            ],
        )
        login = DeviceLogin()

        login.start()
        login.start()
        login._thread.join(timeout=5)

        assert len(posts) == 2


class TestAuthenticatedDownload:
    """Authenticated requests get a signed URL, not the bytes."""

    def test_redirect_is_off_when_authenticated(self, monkeypatch):
        monkeypatch.setattr(sources, "ebrains_token", lambda explicit=None: "tok")

        url = DataProxySource("maps/FA.nii.gz").url

        assert url.endswith("?redirect=false")
        assert "/public/buckets/" not in url

    def test_redirect_is_on_when_public(self, monkeypatch):
        monkeypatch.setattr(sources, "ebrains_token", lambda explicit=None: None)

        url = DataProxySource("maps/FA.nii.gz").url

        assert url.endswith("?redirect=true")
        assert "/public/buckets/" in url

    def test_signed_url_is_followed(self, monkeypatch, tmp_path, volumes, affine):
        import json

        path = tmp_path / "src.nii.gz"
        nib.save(nib.Nifti1Image(volumes[0], affine), path)
        volume_bytes = path.read_bytes()
        signed = "https://swift.example/big5?sig=abc"
        requested = []

        def fake(url, token=None):
            requested.append((url, token))
            if url == signed:
                return _Response(volume_bytes)
            return _Response(json.dumps({"url": signed}).encode())

        monkeypatch.setattr(sources, "ebrains_token", lambda explicit=None: "tok")
        monkeypatch.setattr(sources, "_request", fake)

        image = DataProxySource("maps/FA.nii.gz").fetch()

        np.testing.assert_allclose(image.get_fdata(), volumes[0], rtol=1e-6)
        assert requested[0][1] == "tok"
        # The signed URL carries its own credentials; no bearer token.
        assert requested[1] == (signed, None)

    def test_malformed_temp_url_response_is_reported(self, monkeypatch):
        monkeypatch.setattr(sources, "ebrains_token", lambda explicit=None: "tok")
        monkeypatch.setattr(
            sources, "_request", lambda url, token=None: _Response(b"{}")
        )

        with pytest.raises(RuntimeError, match="Could not reach"):
            DataProxySource("maps/FA.nii.gz").fetch()


class TestDownloadCache:
    """A map must be downloaded once, not on every load."""

    @staticmethod
    def _volume_bytes(tmp_path, volumes, affine):
        path = tmp_path / "src.nii.gz"
        nib.save(nib.Nifti1Image(volumes[0], affine), path)
        return path.read_bytes()

    def _patch(self, monkeypatch, payload, calls):
        monkeypatch.setattr(sources, "ebrains_token", lambda explicit=None: None)

        def fake(url, token=None):
            calls.append(url)
            return _Response(payload)

        monkeypatch.setattr(sources, "_request", fake)

    def test_second_fetch_does_not_download(
        self, monkeypatch, tmp_path, volumes, affine
    ):
        calls = []
        self._patch(monkeypatch, self._volume_bytes(tmp_path, volumes, affine), calls)
        source = DataProxySource("maps/FA.nii.gz")

        first = source.fetch()
        second = source.fetch()

        assert len(calls) == 1
        np.testing.assert_allclose(first.get_fdata(), second.get_fdata())

    def test_a_new_instance_uses_the_same_cache(
        self, monkeypatch, tmp_path, volumes, affine
    ):
        """Reopening napari must not re-download everything."""
        calls = []
        self._patch(monkeypatch, self._volume_bytes(tmp_path, volumes, affine), calls)

        DataProxySource("maps/FA.nii.gz").fetch()
        DataProxySource("maps/FA.nii.gz").fetch()

        assert len(calls) == 1

    def test_different_objects_get_different_files(self):
        one = DataProxySource("maps/FA.nii.gz").cache_path
        other = DataProxySource("maps/ReHo.nii.gz").cache_path

        assert one != other

    def test_same_name_in_another_bucket_is_distinct(self):
        one = DataProxySource("maps/FA.nii.gz", bucket="a").cache_path
        other = DataProxySource("maps/FA.nii.gz", bucket="b").cache_path

        assert one != other

    def test_suffix_is_kept_so_nibabel_can_read_it(self):
        assert DataProxySource("maps/FA.nii.gz").cache_path.name.endswith(".nii.gz")

    def test_an_interrupted_download_leaves_no_cache_entry(self, monkeypatch):
        monkeypatch.setattr(sources, "ebrains_token", lambda explicit=None: None)

        def fail(url, token=None):
            raise OSError("connection reset")

        monkeypatch.setattr(sources, "_request", fail)
        source = DataProxySource("maps/FA.nii.gz")

        with pytest.raises(RuntimeError):
            source.fetch()

        assert not source.cache_path.exists()

    @pytest.mark.parametrize("folder", ["5m", "histology"])
    def test_a_cached_file_of_another_size_is_fetched_again(
        self, monkeypatch, tmp_path, volumes, affine, folder
    ):
        """A map replaced in the bucket, in whichever folder it lies."""
        calls = []
        payload = self._volume_bytes(tmp_path, volumes, affine)
        self._patch(monkeypatch, payload, calls)
        source = DataProxySource(f"{folder}/map.nii.gz")
        source.cache_path.parent.mkdir(parents=True, exist_ok=True)
        source.cache_path.write_bytes(b"old version")
        sources._store_listing(
            source.bucket, f"{folder}/", {source.object_name: len(payload)}
        )

        source.fetch()

        assert len(calls) == 1
        assert source.cache_path.read_bytes() == payload

    def test_a_cached_file_is_used_without_any_request(
        self, monkeypatch, tmp_path, volumes, affine
    ):
        source = DataProxySource("maps/FA.nii.gz")
        source.cache_path.parent.mkdir(parents=True, exist_ok=True)
        source.cache_path.write_bytes(self._volume_bytes(tmp_path, volumes, affine))

        def boom(url, token=None):
            raise AssertionError("network used despite a cache hit")

        monkeypatch.setattr(sources, "_request", boom)

        np.testing.assert_allclose(source.fetch().get_fdata(), volumes[0], rtol=1e-6)


def test_proxy_scopes_add_team_to_what_siibra_grants():
    """siibra's default token lacks 'team', which the proxy needs."""
    siibra_default = {"profile", "roles", "email", "openid", "group"}

    assert set(DATA_PROXY_SCOPES) - siibra_default == {"team"}


class TestBackgroundTask:
    """Work runs off the caller's thread; outcomes are read afterwards."""

    def test_result_is_kept(self):
        task = BackgroundTask(lambda: 42)

        task.start()
        task.wait()

        assert task.result == 42
        assert task.error is None
        assert not task.running

    def test_caller_is_not_blocked(self):
        import threading

        release = threading.Event()
        task = BackgroundTask(lambda: release.wait(5))

        task.start()

        assert task.running
        release.set()
        task.wait()

    def test_exception_becomes_an_error(self):
        task = BackgroundTask(lambda: 1 / 0)

        task.start()
        task.wait()

        assert "division by zero" in task.error
        assert task.result is None

    def test_exception_without_a_message_still_reports(self):
        def boom():
            raise RuntimeError()

        task = BackgroundTask(boom)
        task.start()
        task.wait()

        assert task.error == "RuntimeError"

    def test_starting_twice_runs_once(self):
        calls = []
        task = BackgroundTask(lambda: calls.append(1))

        task.start()
        task.start()
        task.wait()

        assert len(calls) == 1


class TestEncodeUrl:
    """Swift's signed URLs are not URL-safe as handed to us."""

    def test_space_in_content_disposition_is_encoded(self):
        url = (
            "https://x/b/maps/K3.nii.gz"
            "?response-content-disposition=attachment; filename=maps/K3.nii.gz"
        )

        assert " " not in encode_url(url)
        assert "attachment;%20filename" in encode_url(url)

    def test_existing_escapes_are_not_doubled(self):
        """%2F must stay %2F, not become %252F, or the signature breaks."""
        url = "https://x/b?X-Amz-Signature=ab%2Fcd"

        assert encode_url(url).endswith("ab%2Fcd")

    def test_url_becomes_acceptable_to_urllib(self):
        import urllib.request

        url = "https://x/b?d=attachment; filename=a.nii.gz&sig=1"

        urllib.request.Request(encode_url(url))

    def test_plain_url_is_untouched(self):
        url = "https://data-proxy.ebrains.eu/api/v1/buckets/big5?prefix=maps/"

        assert encode_url(url) == url


class TestCortexTypes:
    """The area-to-type table, draft and review."""

    HEADER = (
        "area,lobe,location,economo_type,laminar_class,confidence,rationale,"
        "review_economo_type,review_laminar_class,review_comment\n"
    )

    def _write(self, tmp_path, *rows):
        path = tmp_path / "types.csv"
        path.write_text(self.HEADER + "".join(row + "\n" for row in rows))
        return path

    def test_it_reads_the_draft(self, tmp_path):
        path = self._write(tmp_path, "Area 4a (PreCG),f,g,1,agranular,high,x,,,")

        types = sources.cortex_types(path)

        assert types["Area 4a (PreCG)"] == sources.CortexType(1, "agranular")

    def test_a_review_wins_over_the_draft(self, tmp_path):
        path = self._write(tmp_path, "Area 7M (SPL),p,g,2,eulaminate,low,x,3,,ok")

        types = sources.cortex_types(path)

        assert types["Area 7M (SPL)"] == sources.CortexType(3, "eulaminate")

    def test_a_missing_economo_type_is_none(self, tmp_path):
        path = self._write(tmp_path, "CA1 (Hippocampus),l,g,,allocortex,high,x,,,")

        assert sources.cortex_types(path)["CA1 (Hippocampus)"].economo is None

    def test_the_shipped_table_uses_known_classes_only(self):
        known = {
            *sources.LAMINAR_ORDER,
            "allocortex",
            "periallocortex",
            "proisocortex",
            "exclude",
        }

        types = sources.cortex_types()

        assert len(types) > 100
        assert {t.laminar for t in types.values()} <= known
        assert {t.economo for t in types.values()} <= {None, 1, 2, 3, 4, 5}


class TestAreaNetworks:
    """The area-to-network table, draft and review."""

    HEADER = "area,network,share,coverage,review_network,review_comment\n"

    def _write(self, tmp_path, *rows):
        path = tmp_path / "networks.csv"
        path.write_text(self.HEADER + "".join(row + "\n" for row in rows))
        return path

    def test_it_reads_the_draft(self, tmp_path):
        path = self._write(tmp_path, "Area PGp (IPL),Default mode,0.83,0.71,,")

        assert sources.area_networks(path) == {"Area PGp (IPL)": "Default mode"}

    def test_a_review_wins_over_the_draft(self, tmp_path):
        path = self._write(tmp_path, "Area 44 (IFG),mixed,0.37,0.6,Default mode,ok")

        assert sources.area_networks(path)["Area 44 (IFG)"] == "Default mode"

    def test_no_network_stays_empty(self, tmp_path):
        path = self._write(tmp_path, "CA1 (Hippocampus),,0.00,0.05,,")

        assert sources.area_networks(path)["CA1 (Hippocampus)"] == ""

    def test_the_shipped_table_names_only_known_networks(self):
        networks = sources.area_networks()

        assert set(networks.values()) <= {*sources.NETWORK_ORDER, "mixed", ""}
        assert networks["Area Fp2 (FPole)"] == "Default mode"
        assert networks["Area hOc1 (V1, 17, CalcS)"] == "Visual"


class TestCatalog:
    """A folder's index, when it has one; its listing, when not."""

    INDEX = (
        "version: 1\n"
        "maps:\n"
        "  - file: second.nii.gz\n"
        "    name: Second\n"
        "  - file: first.nii.gz\n"
    )

    @staticmethod
    def _listing(entries):
        """A list_bucket that stores ``entries`` as the real one would."""

        def listing(bucket, prefix, token=None):
            sources._store_listing(bucket, prefix, entries)
            return tuple(sorted(entries))

        return listing

    def test_the_index_decides_what_and_in_which_order(self, monkeypatch):
        monkeypatch.setattr(sources, "fetch_index", lambda *a, **k: self.INDEX)
        monkeypatch.setattr(
            sources, "list_bucket", self._listing({"5m/unindexed.nii.gz": 7})
        )

        names = sources.list_catalog("5m/")

        assert names == ("5m/second.nii.gz", "5m/first.nii.gz")

    def test_with_an_index_the_sizes_come_from_the_listing(self, monkeypatch):
        """Without them, a map replaced under its name stays stale in the cache."""
        monkeypatch.setattr(sources, "fetch_index", lambda *a, **k: self.INDEX)
        monkeypatch.setattr(
            sources,
            "list_bucket",
            self._listing({"5m/first.nii.gz": 11, "5m/unindexed.nii.gz": 7}),
        )

        sources.list_catalog("5m/")

        assert sources.listing_sizes(prefix="5m/") == {
            "5m/second.nii.gz": 0,
            "5m/first.nii.gz": 11,
        }

    def test_an_index_still_works_when_listing_fails(self, monkeypatch):
        def refused(*args, **kwargs):
            raise RuntimeError("HTTP 403")

        monkeypatch.setattr(sources, "fetch_index", lambda *a, **k: self.INDEX)
        monkeypatch.setattr(sources, "list_bucket", refused)

        names = sources.list_catalog("5m/")

        assert names == ("5m/second.nii.gz", "5m/first.nii.gz")
        assert set(sources.listing_sizes(prefix="5m/").values()) == {0}

    def test_the_index_is_kept_for_the_next_start(self, monkeypatch):
        monkeypatch.setattr(sources, "fetch_index", lambda *a, **k: self.INDEX)
        sources.list_catalog("5m/")

        assert [info.file for info in sources.cached_index("5m/")] == [
            "second.nii.gz",
            "first.nii.gz",
        ]
        assert sources.cached_listing(prefix="5m/") == (
            "5m/second.nii.gz",
            "5m/first.nii.gz",
        )

    def test_without_an_index_the_folder_is_listed(self, monkeypatch):
        monkeypatch.setattr(sources, "fetch_index", lambda *a, **k: None)
        monkeypatch.setattr(
            sources, "list_bucket", lambda bucket, prefix, token: (prefix + "x.nii",)
        )

        assert sources.list_catalog("5m/") == ("5m/x.nii",)

    def test_an_index_taken_away_is_forgotten(self, monkeypatch):
        monkeypatch.setattr(sources, "fetch_index", lambda *a, **k: self.INDEX)
        sources.list_catalog("5m/")
        monkeypatch.setattr(sources, "fetch_index", lambda *a, **k: None)
        monkeypatch.setattr(sources, "list_bucket", lambda *a, **k: ())

        sources.list_catalog("5m/")

        assert sources.cached_index("5m/") == ()

    def test_a_broken_index_is_an_error_not_a_listing(self, monkeypatch):
        monkeypatch.setattr(
            sources, "fetch_index", lambda *a, **k: "version: 1\nmaps: x\n"
        )

        with pytest.raises(ValueError, match="5m/index.yaml"):
            sources.list_catalog("5m/")

    def test_a_missing_index_is_none(self, monkeypatch):
        def missing(self):
            raise sources.NotInBucket("HTTP 404")

        monkeypatch.setattr(sources.DataProxySource, "download", missing)

        assert sources.fetch_index("5m/") is None

    def test_other_failures_still_surface(self, monkeypatch):
        def refused(self):
            raise RuntimeError("HTTP 401")

        monkeypatch.setattr(sources.DataProxySource, "download", refused)

        with pytest.raises(RuntimeError, match="401"):
            sources.fetch_index("5m/")


class TestParcellationNames:
    """siibra's names for the atlases, without failing when it cannot."""

    @staticmethod
    def _siibra(monkeypatch, known):
        import sys
        import types

        def get(key):
            if key not in known:
                raise ValueError(f"no parcellation {key}")
            return types.SimpleNamespace(name=known[key][1], shortname=known[key][0])

        fake = types.SimpleNamespace(parcellations=types.SimpleNamespace(get=get))
        monkeypatch.setitem(sys.modules, "siibra", fake)

    def test_short_and_full_name_per_key(self, monkeypatch):
        self._siibra(
            monkeypatch, {"julich 3.1": ("Julich-Brain v3.1", "Julich-Brain (v3.1)")}
        )

        names = sources.parcellation_names(("julich 3.1",))

        assert names == {"julich 3.1": ("Julich-Brain v3.1", "Julich-Brain (v3.1)")}

    def test_an_unknown_key_is_left_out(self, monkeypatch):
        self._siibra(monkeypatch, {})

        assert sources.parcellation_names(("julich 9",)) == {}

    def test_without_a_short_name_the_full_one_serves(self, monkeypatch):
        self._siibra(monkeypatch, {"difumo 64": ("", "DiFuMo Atlas (64 dimensions)")})

        ((short, _),) = sources.parcellation_names(("difumo 64",)).values()

        assert short == "DiFuMo Atlas (64 dimensions)"


class TestTokenRenewal:
    """EBRAINS access tokens are short-lived; the session renews them."""

    @staticmethod
    def _session(monkeypatch, status, payload):
        shared = []
        monkeypatch.setattr(sources, "post_form", lambda url, data: (status, payload))
        monkeypatch.setattr(sources, "share_token_with_siibra", shared.append)
        session = sources.EbrainsSession("old", "refresh", "https://iam/token")
        return session, shared

    def test_a_renewed_token_is_handed_on(self, monkeypatch):
        session, shared = self._session(
            monkeypatch, 200, {"access_token": "new", "refresh_token": "r2"}
        )

        assert session.refresh()
        assert (session.token, session.refresh_token) == ("new", "r2")
        assert shared == ["new"]

    def test_a_refused_renewal_says_so(self, monkeypatch):
        session, shared = self._session(monkeypatch, 400, {"error": "invalid_grant"})

        assert not session.refresh()
        assert shared == []

    def test_the_work_is_tried_again_after_renewing(self, monkeypatch):
        session, _ = self._session(monkeypatch, 200, {"access_token": "new"})
        calls = []

        def work():
            calls.append(1)
            if len(calls) == 1:
                raise sources.NotSignedIn("HTTP 401")
            return "volume"

        assert sources.with_fresh_token(work, session) == "volume"
        assert len(calls) == 2

    def test_without_renewal_the_token_is_dropped(self, monkeypatch):
        session, shared = self._session(monkeypatch, 400, {})

        def work():
            raise sources.NotSignedIn("HTTP 401")

        with pytest.raises(sources.NotSignedIn, match="sign in again"):
            sources.with_fresh_token(work, session)
        assert shared == [None]

    def test_other_failures_pass_through(self):
        def work():
            raise RuntimeError("HTTP 500")

        with pytest.raises(RuntimeError, match="500"):
            sources.with_fresh_token(work, None)

    def test_a_401_is_told_apart(self, monkeypatch):
        import urllib.error

        def refuse(url, token=None):
            raise urllib.error.HTTPError(url, 401, "Unauthorized", {}, None)

        monkeypatch.setattr(sources, "_request", refuse)

        with pytest.raises(sources.NotSignedIn):
            sources.DataProxySource("5m/FA.nii.gz", token="t").download()
