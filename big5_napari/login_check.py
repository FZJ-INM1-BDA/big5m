"""Diagnose the EBRAINS login and the bucket access it should grant.

Run as ``big5-napari --check-login``; ``--scope=openid,team,group``
overrides the requested scopes for experiments. The default already
requests the scopes the data proxy needs.

Each step prints OK or the reason it failed, so the output names the step at
fault instead of leaving the login as one opaque failure. The check signs in
itself when no token is around: siibra keeps the token in a class attribute,
so a token obtained in napari is not visible here.
"""

import datetime
import time

TIMEOUT_SECONDS = 180
"""How long the device flow waits for the sign-in in the browser."""


def step(number: int, what: str) -> None:
    """Announce a step of the check."""
    print(f"\n[{number}] {what}")


def show_claims(token: str | None) -> None:
    """Print the claims that decide whether the data proxy says 403."""
    from .sources import describe_token

    claims = describe_token(token)
    if "error" in claims:
        print(f"    {claims['error']}")
        return
    for key in ("aud", "azp", "scope", "iss", "preferred_username"):
        print(f"    {key:20} = {claims.get(key)}")
    exp = claims.get("exp")
    if exp:
        when = datetime.datetime.fromtimestamp(exp)
        left = when - datetime.datetime.now()
        print(f"    {'expires':20} = {when:%H:%M:%S} (in {left})")
    for key in ("roles", "groups", "group", "team", "realm_access"):
        if key in claims:
            print(f"    {key:20} = {str(claims[key])[:300]}")
    print("    -> Without the collab membership the proxy answers 403.")


def check_login(scope: list[str] | None = None) -> int:
    """Run the login diagnosis step by step.

    Parameters
    ----------
    scope : list of str, optional
        Scopes to request in the device flow, by default those of
        :class:`~big5_napari.sources.DeviceLogin`.

    Returns
    -------
    int
        Exit status: 0 if the bucket could be listed, 1 otherwise.
    """
    step(1, "Can siibra be imported?")
    try:
        import siibra

        from .sources import DeviceLogin, ebrains_token, list_bucket
    except ImportError as error:
        print(f"    MISSING  {error}")
        return 1
    print(f"    OK  siibra {siibra.__version__}")

    step(2, "Token in this process?")
    token = ebrains_token()
    print(f"    {'yes' if token else 'no (siibra keeps it only in its process)'}")

    step(3, "OIDC endpoints found?")
    try:
        device_endpoint, token_endpoint = DeviceLogin()._endpoints()
        print(f"    Device: {device_endpoint}")
        print(f"    Token:  {token_endpoint}")
    except Exception as error:  # noqa: BLE001 - this is the diagnosis
        print(f"    ERROR  {type(error).__name__}: {error}")
        return 1

    step(4, "Does Keycloak accept the list of scopes?")
    probe = DeviceLogin()
    status, payload = probe._post(
        device_endpoint,
        {"client_id": probe.client_id, "scope": " ".join(probe.scope)},
    )
    print(f"    scope = {' '.join(probe.scope)}")
    print(f"    HTTP {status}")
    if status != 200:
        print(f"    {payload.get('error')} {payload.get('error_description', '')}")
        return 1

    if not token:
        login = DeviceLogin(scope=scope)
        step(5, f"Device flow (scope={' '.join(login.scope)})")
        login.start()
        deadline = time.time() + TIMEOUT_SECONDS
        shown = False
        while login.running and time.time() < deadline:
            if not shown and login.verification_url:
                shown = True
                print(f"    URL: {login.verification_url}")
            time.sleep(0.3)
        if login.error:
            print(f"    ERROR  {login.error}")
            return 1
        token = login.token
        print(f"    Token received: {'yes' if token else 'no'}")
        if not token:
            return 1

    step(6, "What does the token say?")
    show_claims(token)

    step(7, "Bucket listing with this token")
    try:
        names = list_bucket()
        print(f"    OK  {len(names)} objects")
        for name in names[:5]:
            print(f"      {name}")
    except RuntimeError as error:
        print(f"    {error}")
        return 1
    return 0
