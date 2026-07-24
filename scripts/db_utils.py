from __future__ import annotations

import os

import psycopg2


def connect_readonly(application_name: str):
    """Open a read-only connection using environment-provided credentials only."""
    password = os.environ.get("PHYSIONET_PGPASSWORD") or os.environ.get("PGPASSWORD")
    if not password:
        raise RuntimeError(
            "Set PHYSIONET_PGPASSWORD (preferred) or PGPASSWORD before running database extraction."
        )
    connection = psycopg2.connect(
        host=os.environ.get("PHYSIONET_PGHOST", "127.0.0.1"),
        port=int(os.environ.get("PHYSIONET_PGPORT", "5431")),
        user=os.environ.get("PHYSIONET_PGUSER", "postgres"),
        password=password,
        dbname=os.environ.get("PHYSIONET_PGDATABASE", "mimic"),
        application_name=application_name,
        connect_timeout=5,
    )
    connection.set_session(readonly=True, autocommit=True)
    return connection
