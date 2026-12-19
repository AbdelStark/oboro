"""Run the reproducible finite experiments and guard the formal evidence registry."""
import json
from pathlib import Path

from finite_checks import (
    bf16_carry_collapse,
    budget_and_masks,
    circle_distance,
    coupled_view,
    f13_field_view,
    f13_joint_field_view,
    index_sampling,
    indexed_qrom,
    masked_fraction_root,
    paired_line_udr,
    poles_and_circle,
)


ROOT = Path(__file__).resolve().parents[1]
SECURITY_SPECS = ("docs/spec/03-pq-qrom-security-accounting.md",
                  "docs/spec/13-security-engineering.md")
EXPECTED_STATUS = {name: "open_formal_obligation" for name in
                   ("FO-QROM-1", "FO-QROM-2", "FO-PCS-3", "FO-ZK-4")}
EXPECTED_STATUS["FO-EXCL-5"] = "excluded"


EXPERIMENTS = (
    bf16_carry_collapse,
    budget_and_masks,
    circle_distance,
    coupled_view,
    f13_field_view,
    f13_joint_field_view,
    index_sampling,
    indexed_qrom,
    masked_fraction_root,
    paired_line_udr,
    poles_and_circle,
)
RUNNABLE_PATHS = {Path(module.__file__).resolve().relative_to(ROOT).as_posix()
                  for module in EXPERIMENTS}

def check_registry(registry):
    if registry["schema_version"] != 1:
        raise ValueError("unrecognized obligation registry schema")
    records = registry["obligations"]
    if len(records) != len(EXPECTED_STATUS) or {r["id"] for r in records} != EXPECTED_STATUS.keys():
        raise ValueError("obligation missing, duplicated, or unrecognized")
    for record in records:
        name = record["id"]
        # There is no reviewed kernel proof build yet. An evidence promotion must
        # introduce that build and its theorem/axiom checks in the same change.
        if record["status"] != EXPECTED_STATUS[name]:
            raise ValueError(f"{name}: status lacks a configured proof build")
        if record["theorem"] is not None:
            raise ValueError(f"{name}: theorem lacks a configured proof build")
        if record["status"] == "open_formal_obligation" and not all(
                record[key] for key in ("premises", "finite_checks")):
            raise ValueError(f"{name}: missing open-obligation evidence")
        if not all(record[key] for key in ("statement", "remaining", "runtime", "spec")):
            raise ValueError(f"{name}: missing mathematical scope")
        for locator in [*record["finite_checks"], *record["spec"],
                        *(r["path"] for r in record["runtime"])]:
            relative = Path(locator)
            if relative.is_absolute() or ".." in relative.parts or not (ROOT / relative).is_file():
                raise ValueError(f"{name}: missing repository source {locator}")
        if not set(record["finite_checks"]) <= RUNNABLE_PATHS:
            raise ValueError(f"{name}: finite evidence is not an executed check")
        for source in record["runtime"]:
            if source["symbol"] not in (ROOT / source["path"]).read_text():
                raise ValueError(f"{name}: missing runtime symbol {source['symbol']}")
        for spec in SECURITY_SPECS:
            prefix = f"| `{name}` |"
            rows = [line for line in (ROOT / spec).read_text().splitlines() if line.startswith(prefix)]
            if len(rows) != 1 or rows[0].split("|")[3].strip() != f"`{record['status']}`":
                raise ValueError(f"{name}: status differs in {spec}")


def main():
    if not __debug__:
        raise SystemExit("finite checks require Python assertions; run without -O")
    registry = json.loads((ROOT / "formal/obligations.json").read_text())
    check_registry(registry)
    report = {module.__name__.split(".")[-1]: module.run() for module in EXPERIMENTS}
    print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
