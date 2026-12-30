"""Store appliance and task versions separately from their snapshot manifests."""

import hashlib
import json
from itertools import batched
from re import fullmatch

from sqlalchemy import select

from open_energy_planner.storage.adapters.lifecycle.schema import DOCUMENTS
from open_energy_planner.storage.adapters.payloads import unpack_binary_payload
from open_energy_planner.storage.document_reference import DocumentReference

NAMESPACE = "planning"
CURRENT_APPLIANCE_STATE = "appliance-state.json"
SNAPSHOT_KINDS = {"devices": "appliance-device-version", "tasks": "appliance-task-version"}
SNAPSHOT_KEY = "appliance_snapshot_v1"


def is_appliance_snapshot(namespace, name):
    """Recognize only the current state and historical snapshots, excluding Recorder frames."""
    return namespace == NAMESPACE and (
        name == CURRENT_APPLIANCE_STATE
        or fullmatch(r"appliance-state-[0-9a-f]{64}\.json", name) is not None
    )


def snapshot_json(body):
    """Compare exact stored JSON without losing numeric types or signed zero."""
    return json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _version_name(kind, entity, body):
    """Intern versions for the same appliance and role by exact document content."""
    digest = hashlib.sha256(snapshot_json([entity, body]).encode()).hexdigest()
    return f"{SNAPSHOT_KINDS[kind]}-{digest}.json"


def pack_appliance_snapshot(documents, body):
    """Store the missing versions and return their numeric IDs and explicit links."""
    if not isinstance(body, dict) or SNAPSHOT_KEY in body:
        raise ValueError("Invalid appliance snapshot")
    versions = {}
    manifest = {}
    for kind in SNAPSHOT_KINDS:
        entries = body.get(kind)
        if not isinstance(entries, dict) or not all(
            isinstance(value, dict) for value in entries.values()
        ):
            raise ValueError(f"Invalid appliance snapshot {kind}")
        manifest[kind] = {
            entity: _version_name(kind, entity, value) for entity, value in entries.items()
        }
        versions.update((name, entries[entity]) for entity, name in manifest[kind].items())
    documents.ensure_unchanged(versions)
    ids = documents.document_ids(versions)
    payload = {
        **body,
        SNAPSHOT_KEY: True,
        **{
            kind: {entity: ids[name] for entity, name in names.items()}
            for kind, names in manifest.items()
        },
    }
    return payload, tuple(DocumentReference(NAMESPACE, name) for name in versions)


def _read_versions(connection, ids):
    """Read one bounded batch of numeric version addresses at a time."""
    versions = {}
    for batch in batched(sorted(ids), 128):
        rows = connection.execute(
            select(
                DOCUMENTS.c.id, DOCUMENTS.c.name, DOCUMENTS.c.encoding, DOCUMENTS.c.payload
            ).where(DOCUMENTS.c.namespace == NAMESPACE, DOCUMENTS.c.id.in_(batch))
        )
        for identity, name, encoding, payload in rows:
            versions[identity] = name, json.loads(unpack_binary_payload(encoding, payload))
    if versions.keys() != ids:
        raise ValueError("Missing appliance snapshot version")
    return versions


def unpack_appliance_snapshot(connection, payload):
    """Resolve and verify all versions for a snapshot using the same read transaction."""
    body = json.loads(payload)
    if not isinstance(body, dict) or body.pop(SNAPSHOT_KEY, None) is not True:
        raise ValueError("Invalid appliance snapshot manifest")
    ids = set()
    for kind in SNAPSHOT_KINDS:
        entries = body.get(kind)
        if not isinstance(entries, dict) or any(
            type(identity) is not int or identity < 1 for identity in entries.values()
        ):
            raise ValueError("Invalid appliance snapshot addresses")
        ids.update(entries.values())
    versions = _read_versions(connection, ids)
    for kind in SNAPSHOT_KINDS:
        for entity, identity in body[kind].items():
            name, value = versions[identity]
            if not isinstance(value, dict) or name != _version_name(kind, entity, value):
                raise ValueError("Invalid appliance snapshot version")
            body[kind][entity] = value
    return body
