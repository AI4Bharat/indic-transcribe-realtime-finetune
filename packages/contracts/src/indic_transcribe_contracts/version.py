"""Version constants. Schemas are additive-only within a major version."""

PACKAGE_VERSION = "1.0.4"
CONTRACT_VERSION = "itcontracts/1.0"
CONTRACTS_DEPENDENCY = f"indic-transcribe-contracts=={PACKAGE_VERSION}"

CANONICAL_SCHEMA_VERSION = "itdb.canonical/v1.0"
NEMO_SCHEMA_VERSION = "itdb.nemo-aed/v1.0"
REALTIME_SCHEMA_VERSION = "itdb.nemo-rnnt-prompt/v1.0"   # added in 1.0.4: realtime (prompt-index RNNT/CTC) training row
QA_SCHEMA_VERSION = "itdb.qa/v1.0"
ATTESTATION_SCHEMA_VERSION = "itdb.attestation/v1.0"
RUN_MANIFEST_SCHEMA_VERSION = "itf.run-manifest/v1.0"
LICENSE_REGISTRY_SCHEMA_VERSION = "itcontracts.license-registry/v1.0"


def contract_major(version: str) -> int:
    """Major number of an ``itcontracts/<major>.<minor>`` string."""
    prefix = "itcontracts/"
    if not version.startswith(prefix):
        raise ValueError(f"not a contract version: {version!r}")
    return int(version[len(prefix):].split(".")[0])


def is_compatible(row_version: str, supported: str = CONTRACT_VERSION) -> bool:
    """A reader at ``supported`` accepts same-major rows with minor <= its own."""
    try:
        rp = row_version.split("/")[1].split(".")
        sp = supported.split("/")[1].split(".")
        return contract_major(row_version) == contract_major(supported) and int(rp[1]) <= int(sp[1])
    except (ValueError, IndexError):
        return False
