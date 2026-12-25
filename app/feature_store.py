"""Feature store backed by PostgreSQL (the "test feature database").

A request that carries ``parameters.feature_id`` is served from the feature
table (``features`` by default): the row holds the datatype, the shape and the
flattened values of the model input tensor.  Changing the row changes the
model answer, which is exactly what the feature-store exercise checks.

Connection parameters come from the environment.  On Kubernetes they are
injected from the Secret ``inference-db`` (DB_HOST/DB_NAME/DB_USER/DB_PASSWORD).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .config import Settings
from .errors import BadRequest, NotFound, Unavailable

logger = logging.getLogger("oip.features")

__all__ = ["FeatureVector", "FeatureStore"]

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True)
class FeatureVector:
    """One row of the feature table."""

    feature_id: str
    datatype: str
    shape: tuple[int, ...]
    values: tuple[float, ...]


class FeatureStore:
    """Reads feature vectors from PostgreSQL (one short-lived connection per request)."""

    def __init__(self, settings: Settings, *, connect: Callable[[], Any] | None = None) -> None:
        self._host = settings.db_host
        self._port = settings.db_port
        self._name = settings.db_name
        self._user = settings.db_user
        self._password = settings.db_password
        self._table = settings.db_table
        self._timeout = settings.db_connect_timeout
        if not _IDENTIFIER.match(self._table):
            raise ValueError(f"DB_TABLE must be a plain SQL identifier, got {self._table!r}")
        # Tests inject a fake connection factory; production uses psycopg.
        self._connect = connect

    @property
    def configured(self) -> bool:
        return bool(self._host and self._name and self._user)

    def _open(self) -> Any:
        if self._connect is not None:
            return self._connect()
        try:
            import psycopg
        except ImportError:  # pragma: no cover - psycopg is in requirements.txt
            raise Unavailable("the feature store driver (psycopg) is not installed in this image") from None
        return psycopg.connect(
            host=self._host,
            port=self._port,
            dbname=self._name,
            user=self._user,
            password=self._password,
            connect_timeout=self._timeout,
        )

    def fetch(self, feature_id: Any) -> FeatureVector:
        if not isinstance(feature_id, str) or not feature_id:
            raise BadRequest("parameters.feature_id must be a non-empty string")
        if not self.configured:
            raise Unavailable(
                "the feature store is not configured: set DB_HOST, DB_NAME, DB_USER and DB_PASSWORD "
                "(on Kubernetes these come from the Secret inference-db)"
            )
        try:
            connection = self._open()
        except Unavailable:
            raise
        except Exception as exc:
            logger.warning("feature store connection failed: %s", exc)
            raise Unavailable(f"the feature store is unavailable: {exc}") from None
        try:
            with connection.cursor() as cursor:
                cursor.execute(f"SELECT datatype, shape, data FROM {self._table} WHERE id = %s", (feature_id,))
                row = cursor.fetchone()
        except Exception as exc:
            logger.warning("feature store query failed: %s", exc)
            raise Unavailable(f"the feature store query failed: {exc}") from None
        finally:
            connection.close()
        if row is None:
            raise NotFound(f"feature {feature_id!r} is not in the feature store table {self._table!r}")
        datatype, shape, data = row
        if isinstance(datatype, (bytes, bytearray)):
            datatype = datatype.decode("utf-8", "replace")
        if not shape or data is None:
            raise Unavailable(f"feature {feature_id!r} is malformed in the feature store")
        return FeatureVector(
            feature_id=feature_id,
            datatype=str(datatype),
            shape=tuple(int(d) for d in shape),
            values=tuple(float(v) for v in data),
        )
