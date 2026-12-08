#!/usr/bin/env python3
"""
Sort MOL2 bond records without changing atom order or coordinates.

By default, each @<TRIPOS>BOND section is sorted by the lower atom ID,
then the higher atom ID. Bond endpoint order is left unchanged. All other
sections and their records are preserved.

Usage:
    python sort_mol2_bonds.py input.mol2
    python sort_mol2_bonds.py input.mol2 -o sorted.mol2
    python sort_mol2_bonds.py input.mol2 --in-place
    python sort_mol2_bonds.py input.mol2 --in-place --backup
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path
from typing import List, Tuple

SECTION_RE = re.compile(r"^\\s*@<TRIPOS>([A-Za-z0-9_]+)", re.IGNORECASE)


def atom_pair_key(line: str, line_number: int) -> Tuple[int, int, int]:
    """Return a stable sort key for a MOL2 bond record."""
    fields = line.split()
    if len(fields) < 4:
        raise ValueError(
            f"Line {line_number}: malformed bond record; expected at least "
            "bond_id, origin_atom_id, target_atom_id and bond_type."
        )

    try:
        atom1 = int(fields[1])
        atom2 = int(fields[2])
    except ValueError as exc:
        raise ValueError(
            f"Line {line_number}: atom IDs in a bond record must be integers."
        ) from exc

    # Sort by the lower endpoint, then the higher endpoint.
    # The third value makes sorting stable for duplicate atom pairs.
    return min(atom1, atom2), max(atom1, atom2), line_number


def sort_mol2_text(text: str) -> tuple[str, int]:
    """Sort every MOL2 BOND section; return updated text and record count."""
    lines = text.splitlines(keepends=True)
    output: List[str] = []
    total_bonds = 0
    i = 0

    while i < len(lines):
        match = SECTION_RE.match(lines[i])
        if not match or match.group(1).upper() != "BOND":
            output.append(lines[i])
            i += 1
            continue

        # Keep the section header exactly as supplied.
        output.append(lines[i])
        i += 1

        # Collect this BOND section up to the next Tripos section header.
        records: List[tuple[Tuple[int, int, int], str]] = []
        other_lines: List[str] = []

        while i < len(lines) and not SECTION_RE.match(lines[i]):
            line = lines[i]
            stripped = line.strip()

            # Preserve blank lines and comments in place after sorted records.
            if not stripped or stripped.startswith("#"):
                other_lines.append(line)
            else:
                key = atom_pair_key(line, i + 1)
                records.append((key, line))
            i += 1

        records.sort(key=lambda item: item[0])
        output.extend(line for _, line in records)
        output.extend(other_lines)
        total_bonds += len(records)

    return "".join(output), total_bonds


def validate_atom_references(text: str) -> tuple[int, List[str]]:
    """Check that bond endpoints refer to atom IDs declared in ATOM sections."""
    lines = text.splitlines()
    atom_ids = set()
    bond_refs = []
    section = None
    errors: List[str] = []

    for line_no, line in enumerate(lines, start=1):
        match = SECTION_RE.match(line)
        if match:
            section = match.group(1).upper()
            continue

        fields = line.split()
        if not fields or fields[0].startswith("#"):
            continue

        if section == "ATOM":
            try:
                atom_ids.add(int(fields[0]))
            except (ValueError, IndexError):
                errors.append(f"Line {line_no}: invalid atom record.")
        elif section == "BOND":
            if len(fields) < 4:
                errors.append(f"Line {line_no}: malformed bond record.")
                continue
            try:
                bond_refs.extend((int(fields[1]), int(fields[2])))
            except ValueError:
                errors.append(f"Line {line_no}: non-integer bond atom ID.")

    missing = sorted(set(bond_refs) - atom_ids)
    if missing:
        errors.append(
            "Bond records reference atom ID(s) absent from @<TRIPOS>ATOM: "
            + ", ".join(map(str, missing))
        )

    return len(atom_ids), errors


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Sort MOL2 bond records by atom IDs while preserving atom order."
    )
    parser.add_argument("input", type=Path, help="Input MOL2 file")
    parser.add_argument(
        "-o", "--output", type=Path,
        help="Output MOL2 file (default: <input_stem>_bonds_sorted.mol2)"
    )
    parser.add_argument(
        "--in-place", action="store_true",
        help="Modify the input file directly"
    )
    parser.add_argument(
        "--backup", action="store_true",
        help="With --in-place, save a copy as <input>.bak first"
    )
    args = parser.parse_args()

    if args.in_place and args.output:
        parser.error("Use either --in-place or --output, not both.")
    if args.backup and not args.in_place:
        parser.error("--backup is only valid with --in-place.")
    if not args.input.is_file():
        print(f"Error: input file not found: {args.input}", file=sys.stderr)
        return 2

    try:
        original = args.input.read_text(encoding="utf-8")
        atom_count, validation_errors = validate_atom_references(original)
        if validation_errors:
            print("Input validation warning(s):", file=sys.stderr)
            for error in validation_errors:
                print(f"  - {error}", file=sys.stderr)
            print("No output written. Correct the MOL2 structure first.", file=sys.stderr)
            return 1

        sorted_text, bond_count = sort_mol2_text(original)

        # Validate the result too; sorting must not change connectivity.
        post_atoms, post_errors = validate_atom_references(sorted_text)
        if post_errors or post_atoms != atom_count:
            print("Internal validation failed; no output written.", file=sys.stderr)
            for error in post_errors:
                print(f"  - {error}", file=sys.stderr)
            return 1

        if args.in_place:
            destination = args.input
            if args.backup:
                backup = args.input.with_suffix(args.input.suffix + ".bak")
                shutil.copy2(args.input, backup)
                print(f"Backup created: {backup}")
        else:
            destination = args.output or args.input.with_name(
                args.input.stem + "_bonds_sorted" + args.input.suffix
            )

        destination.write_text(sorted_text, encoding="utf-8", newline="")
        print(f"Successfully sorted {bond_count} bond record(s).")
        print(f"Atom records checked: {atom_count}")
        print(f"Output: {destination}")
        print("Atom records, atom IDs, coordinates, charges and bond types were not changed.")
        return 0

    except (OSError, UnicodeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
