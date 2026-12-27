"""Optional adapters for EpistemeOS claims and AutoTune-WebLLM crawl requests."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen

import yaml


class IntegrationError(RuntimeError):
    """Raised when a configured integration cannot be read or invoked."""


class IntegrationBridge:
    def __init__(self, config: dict[str, Any], offline: bool = False) -> None:
        self.config = config
        self.offline = offline
        integrations = config.get("integrations", {})
        self.epistemeos = integrations.get("epistemeos", {})
        self.autotune = integrations.get("autotune_webllm", {})

    @classmethod
    def from_yaml(cls, path: str | Path = "superpose_config.yaml", offline: bool = False) -> IntegrationBridge:
        config_path = Path(path)
        try:
            config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        except OSError as exc:
            raise IntegrationError(f"Could not read configuration {config_path}: {exc}") from exc
        return cls(config, offline=offline)

    def read_claims(self, query: str = "") -> list[dict[str, Any]]:
        """Read normalized claims from a configured SQLite/JSON graph or mock."""
        if self.offline:
            return []
        source = self.epistemeos
        path = source.get("path")
        if not path:
            return []
        graph_path = Path(path).expanduser()
        if not graph_path.is_absolute():
            graph_path = Path.cwd() / graph_path
        if not graph_path.exists():
            return []
        graph_type = str(source.get("type", graph_path.suffix.lstrip("."))).lower()
        if graph_type in {"sqlite", "sqlite3", "db"}:
            return self._read_sqlite_claims(graph_path, query)
        if graph_type in {"json", "jsonl"}:
            return self._read_json_claims(graph_path, query, graph_type == "jsonl")
        raise IntegrationError(f"Unsupported EpistemeOS graph type: {graph_type}")

    @staticmethod
    def _normalize_claims(claims: list[dict[str, Any]], query: str) -> list[dict[str, Any]]:
        terms = {term.casefold() for term in query.split() if len(term) > 2}
        result = []
        for claim in claims:
            text = str(claim.get("claim", claim.get("text", "")))
            if terms and not terms.intersection(text.casefold().split()):
                continue
            status = str(claim.get("status", "")).casefold()
            if status not in {"verified", "contradicted"}:
                continue
            result.append(
                {
                    "hypothesis_id": str(claim.get("hypothesis_id", claim.get("id", ""))),
                    "claim": text,
                    "status": status,
                    "weight": float(claim.get("weight", claim.get("confidence", 1.0))),
                    "source": str(claim.get("source", "EpistemeOS")),
                    "decisive_question": claim.get("decisive_question"),
                }
            )
        return result

    def _read_json_claims(self, path: Path, query: str, jsonl: bool) -> list[dict[str, Any]]:
        try:
            content = path.read_text(encoding="utf-8")
            data = [json.loads(line) for line in content.splitlines() if line.strip()] if jsonl else json.loads(content)
        except (OSError, json.JSONDecodeError) as exc:
            raise IntegrationError(f"Could not parse EpistemeOS JSON graph {path}: {exc}") from exc
        claims = data if isinstance(data, list) else data.get("claims", [])
        if not isinstance(claims, list):
            raise IntegrationError(f"EpistemeOS JSON graph {path} must contain a claims list.")
        return self._normalize_claims(claims, query)

    def _read_sqlite_claims(self, path: Path, query: str) -> list[dict[str, Any]]:
        try:
            with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as connection:
                tables = {
                    row[0]
                    for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
                }
                if "claims" not in tables:
                    return []
                columns = {
                    row[1] for row in connection.execute("PRAGMA table_info(claims)")
                }
                selected = [name for name in ("id", "hypothesis_id", "claim", "text", "status", "weight", "confidence", "source", "decisive_question") if name in columns]
                if not {"status"} & columns or not ({"claim", "text"} & columns):
                    raise IntegrationError("EpistemeOS claims table needs status and claim/text columns.")
                rows = connection.execute(
                    f"SELECT {', '.join(selected)} FROM claims"
                ).fetchall()
                records = [dict(zip(selected, row)) for row in rows]
        except sqlite3.Error as exc:
            raise IntegrationError(f"Could not read EpistemeOS SQLite graph {path}: {exc}") from exc
        return self._normalize_claims(records, query)

    def request_targeted_crawl(self, query: str, hypotheses: list[str], entropy: float) -> str:
        """Trigger AutoTune-WebLLM or persist a crawl request for later pickup."""
        if self.offline:
            return "offline mock: crawl request not sent"
        payload = {
            "query": query,
            "hypotheses": hypotheses,
            "entropy": entropy,
        }
        endpoint = self.autotune.get("endpoint")
        if endpoint:
            request = Request(
                str(endpoint),
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urlopen(request, timeout=5) as response:
                    if not 200 <= response.status < 300:
                        raise IntegrationError(f"AutoTune-WebLLM returned HTTP {response.status}.")
            except (OSError, URLError) as exc:
                raise IntegrationError(f"AutoTune-WebLLM request failed: {exc}") from exc
            return f"crawl request accepted by {endpoint}"

        config_path = self.autotune.get("crawl_config_path")
        if not config_path:
            return "no crawl endpoint or path configured"
        output_dir = Path(config_path).expanduser()
        if not output_dir.is_absolute():
            output_dir = Path.cwd() / output_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        target = output_dir / "superpose_crawl_request.yaml"
        try:
            target.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
        except OSError as exc:
            raise IntegrationError(f"Could not write crawl request {target}: {exc}") from exc
        return f"crawl request written to {target}"
