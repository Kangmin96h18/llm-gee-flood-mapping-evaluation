"""Prepare transient bearer authentication with the Earth Engine auth dependency."""


def bearer_headers(token):
    from google.oauth2.credentials import Credentials

    headers = {}
    Credentials(token).apply(headers)
    return headers
