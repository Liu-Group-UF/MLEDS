"""Helpers shared by the MLEDS workflow: structure categories, POSCAR/POTCAR parsing, and CHGCAR writing/reading for Bader analysis."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import numpy as np
from ase.calculators.vasp import VaspChargeDensity


def is_float(value: str) -> bool:
    try:
        float(value)
        return True
    except ValueError:
        return False


def detect_density_sections(lines: list[str]) -> list[dict[str, object]]:
    density_sections: list[dict[str, object]] = []
    for index, line in enumerate(lines):
        parts = line.strip().split()
        if len(parts) != 3 or not all(part.isdigit() for part in parts):
            continue

        nx, ny, nz = map(int, parts)
        total_points = nx * ny * nz
        expected_lines = (total_points + 4) // 5
        data_lines: list[int] = []

        for data_index in range(index + 1, min(index + 1 + expected_lines + 10, len(lines))):
            data_parts = lines[data_index].strip().split()
            if not data_parts:
                continue
            if all(is_float(part) for part in data_parts):
                data_lines.append(data_index)
                continue
            break

        if len(data_lines) >= int(expected_lines * 0.8):
            density_sections.append(
                {
                    "grid_line": index,
                    "grid_dims": (nx, ny, nz),
                    "data_lines": data_lines,
                    "expected_lines": expected_lines,
                }
            )
    return density_sections


def find_augmentation_start(lines: list[str]) -> int | None:
    for index, line in enumerate(lines):
        if "augmentation occupancies" in line.lower():
            return index

    for index in range(len(lines) - 1, -1, -1):
        parts = lines[index].strip().split()
        if not parts:
            continue
        if not all(is_float(part) for part in parts):
            return index
    return None



_CATEGORIES: list[tuple[str, object]] = [
    ("CuxO Surface",     lambda n: n.startswith("CuxO")),
    ("CuO/Cu Bulk",      lambda n: "perturb" in n),
    ("Cu Coverage",      lambda n: "frame" in n),
    ("Reaction",         lambda n: n.startswith("Reaction_")),
    ("Cu+Adsorbate",     lambda n: bool(re.match(r"^Cu\d+_[A-Z]", n)) or bool(re.match(r"^\d{4}_", n))),
    ("Cu Metal Surface", lambda n: bool(re.match(r"^Cu\d{3}_\d+x\d+x\d+", n))),
]


def structure_type(case_name: str) -> str:
    for label, test in _CATEGORIES:
        if test(case_name):
            return label
    return "Other"


def parse_poscar_species_counts(poscar_path: Path) -> tuple[list[str], list[int]]:
    with open(poscar_path, "r", encoding="utf-8") as fh:
        lines = [line.strip() for line in fh if line.strip()]
    if len(lines) < 7:
        raise ValueError(f"POSCAR appears too short: {poscar_path}")
    return lines[5].split(), [int(v) for v in lines[6].split()]


def parse_potcar_zvals(potcar_path: Path) -> list[float]:
    zvals: list[float] = []
    pattern = re.compile(r"ZVAL\s*=\s*([0-9.]+)")
    with open(potcar_path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            m = pattern.search(line)
            if m:
                zvals.append(float(m.group(1)))
    if not zvals:
        raise ValueError(f"No ZVAL entries in POTCAR: {potcar_path}")
    return zvals


def load_species_and_pseudo_charges(folder: Path, fallback_dir: Path | None = None) -> tuple[list[str], np.ndarray]:
    def resolve(filename: str) -> Path:
        p = folder / filename
        if not p.exists() and fallback_dir is not None:
            p = fallback_dir / filename
        return p

    species, counts = parse_poscar_species_counts(resolve("POSCAR"))
    zvals = parse_potcar_zvals(resolve("POTCAR"))
    if len(zvals) < len(species):
        raise ValueError("POTCAR has fewer ZVAL blocks than POSCAR species")
    expanded_species: list[str] = []
    charges: list[float] = []
    for symbol, count, zval in zip(species, counts, zvals[: len(species)]):
        expanded_species.extend([symbol] * count)
        charges.extend([zval] * count)
    return expanded_species, np.asarray(charges, dtype=np.float64)


def write_chgcar_for_bader(density: np.ndarray, reference_chgcar: Path, output_path: Path) -> None:
    """Write a CHGCAR for bader using the reference file's header and augmentation.

    ASE's VaspChargeDensity writer produces a format that bader cannot parse
    (causes "Divide by zero in matrix inverse"). The workaround is to:
    1. Keep the reference CHGCAR's header verbatim.
    2. Write density values multiplied by cell volume in VASP format.
    3. Append the reference's augmentation charges.
    """
    ref_lines = reference_chgcar.read_text().splitlines(keepends=True)
    sections = detect_density_sections(ref_lines)
    if not sections:
        raise ValueError(f"Could not find density section in {reference_chgcar}")
    first = sections[0]
    aug_start = find_augmentation_start(ref_lines)

    ref_rec = VaspChargeDensity(filename=str(reference_chgcar))
    cell_volume = abs(float(np.linalg.det(ref_rec.atoms[-1].cell.array)))
    flat = (np.asarray(density, dtype=np.float64) * cell_volume).flatten(order="F")

    lines_out = list(ref_lines[: first["grid_line"] + 1])
    for i in range(0, len(flat), 5):
        chunk = flat[i : i + 5]
        lines_out.append(" " + " ".join(f"{v:.11E}" for v in chunk) + "\n")
    if aug_start is not None:
        lines_out.extend(ref_lines[aug_start:])

    output_path.write_text("".join(lines_out))


def run_bader_get_electrons(chgcar_path: Path, bader_exe: str) -> np.ndarray:
    result = subprocess.run(
        [bader_exe, chgcar_path.name],
        cwd=str(chgcar_path.parent),
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"bader failed (exit {result.returncode}) for {chgcar_path}:\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
    acf_path = chgcar_path.parent / "ACF.dat"
    if not acf_path.exists():
        raise FileNotFoundError(
            f"bader ran (exit 0) but no ACF.dat in {chgcar_path.parent}\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
    electrons: list[float] = []
    with open(acf_path, "r") as fh:
        for line in fh:
            parts = line.split()
            if parts and parts[0].isdigit() and len(parts) >= 5:
                try:
                    electrons.append(float(parts[4]))
                except ValueError:
                    pass
    if not electrons:
        raise ValueError(f"Could not parse any atom rows from {acf_path}")
    return np.array(electrons, dtype=np.float64)

