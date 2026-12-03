#!/usr/bin/env python3
"""USC-PPG session table for run_softretest.py pairs.

One row per raw DCE session: subject, session, days since the subject's first session (from
acq_time in sub-*_sessions.tsv), site, protocol group, age at the session, relaxivity. Site and
protocol come from AutoAIF's session inventory (tools/data_inventory.py), which groups sessions
by vendor and frame duration. Absolute dates are not written and nothing subject-level is
printed.

    build_session_table_uscppg.py \\
        --bids /media/network_mriphysics/USC-PPG/bids_ppg \\
        --inventory <BIDS>/derivatives/autoaif-population/inventory/session_inventory.tsv \\
        --out <BIDS>/derivatives/rocketship-softretest/soft/session_table.tsv

``--site-alias OLD=NEW`` (repeatable) renames a site before pairing. USCINI and USCSTEVENS
are two DICOM institution names for the same Siemens Prisma scanners and DCE protocol
(checked 2026-12-03 from the sidecars' DeviceSerialNumber), so they are merged with
``--site-alias USCINI=USC --site-alias USCSTEVENS=USC``; pairs between them then count as
same_protocol. Protocol changes (SIE10 to SIE16, GE to Siemens) still split pairs.
"""

from __future__ import annotations

import argparse
import collections
import csv
import glob
import os
from datetime import datetime
from pathlib import Path

COLUMNS = ("subject", "session", "days", "site", "protocol", "age", "relaxivity")


def parse_time(text: str):
    for fmt in ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(text.strip(), fmt)
        except (ValueError, AttributeError):
            continue
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bids", type=Path, default=Path(os.environ.get("AUTOAIF_BIDS", "/media/network_mriphysics/USC-PPG/bids_ppg")))
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--site-alias", action="append", default=[], metavar="OLD=NEW",
                        help="Rename a site (repeatable), e.g. two names for the same scanners.")
    args = parser.parse_args()
    alias = dict(item.split("=", 1) for item in args.site_alias)

    inventory = {}
    with open(args.inventory, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader((ln for ln in handle if not ln.startswith("#")), delimiter="\t"):
            if row["raw_dce"] == "True":
                inventory[(row["participant_id"], row["session_id"])] = row

    rows, counts = [], collections.Counter()
    for path in sorted(glob.glob(str(args.bids / "sourcedata/raw/sub-*/sub-*_sessions.tsv"))):
        subject = Path(path).parent.name
        with open(path, newline="", encoding="utf-8") as handle:
            sessions = list(csv.DictReader(handle, delimiter="\t"))
        times = {s["session_id"]: parse_time(s.get("acq_time", "")) for s in sessions}
        known = [t for t in times.values() if t is not None]
        if not known:
            counts["subject without acq_time"] += 1
            continue
        first = min(known)
        for s in sessions:
            key = (subject, s["session_id"])
            if key not in inventory:
                counts["session without raw DCE"] += 1
                continue
            if times[s["session_id"]] is None:
                counts["session without acq_time"] += 1
                continue
            inv = inventory[key]
            rows.append({
                "subject": subject, "session": s["session_id"],
                "days": round((times[s["session_id"]] - first).total_seconds() / 86400.0, 2),
                "site": alias.get(inv["site"], inv["site"]), "protocol": inv["protocol"], "age": s.get("age", "n/a"),
                "relaxivity": inv["relaxivity"],
            })
            counts["rows"] += 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, COLUMNS, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {args.out}: {dict(counts)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
