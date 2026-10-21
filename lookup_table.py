import csv
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


INPUT_FILE = Path(__file__).parent / "s_parameter" / "S_21_finalmaybe.csv"
OUTPUT_FILE = Path(__file__).parent / "filling_factor" / "ffl_finalmaybe.csv"

PERMITTIVITY_COLUMN = "$permittivity_r []"
THICKNESS_COLUMN = "$sample_thickness [mm]"
FREQUENCY_COLUMN = "Freq [GHz]"
S21_COLUMN = "dB(S(2,1)) []"
REFERENCE_PERMITTIVITY = 1.0


@dataclass(frozen=True)
class Peak:
	frequency_ghz: float
	s21_db: float


def _read_sweeps(
	filename: Path,
) -> dict[tuple[float, float], list[tuple[float, float]]]:
	sweeps: dict[tuple[float, float], list[tuple[float, float]]] = defaultdict(list)
	with filename.open("r", newline="", encoding="utf-8-sig") as source:
		reader = csv.DictReader(source)
		required = {
			PERMITTIVITY_COLUMN,
			THICKNESS_COLUMN,
			FREQUENCY_COLUMN,
			S21_COLUMN,
		}
		if reader.fieldnames is None or not required.issubset(reader.fieldnames):
			raise ValueError(
				f"CSV must contain columns: {', '.join(sorted(required))}"
			)

		for line_number, row in enumerate(reader, start=2):
			try:
				permittivity = float(row[PERMITTIVITY_COLUMN])
				thickness = float(row[THICKNESS_COLUMN])
				frequency = float(row[FREQUENCY_COLUMN])
				s21_db = float(row[S21_COLUMN])
			except (TypeError, ValueError) as error:
				raise ValueError(
					f"Invalid numeric value on CSV line {line_number}"
				) from error
			if not all(
				math.isfinite(value)
				for value in (permittivity, thickness, frequency, s21_db)
			):
				raise ValueError(f"Non-finite numeric value on CSV line {line_number}")
			if permittivity < REFERENCE_PERMITTIVITY:
				raise ValueError(
					f"Permittivity must be at least {REFERENCE_PERMITTIVITY:g} "
					f"on CSV line {line_number}"
				)
			if thickness <= 0:
				raise ValueError(f"Thickness must be positive on CSV line {line_number}")
			sweeps[(permittivity, thickness)].append((frequency, s21_db))

	for samples in sweeps.values():
		samples.sort(key=lambda sample: sample[0])
		if any(
			right[0] <= left[0]
			for left, right in zip(samples, samples[1:])
		):
			raise ValueError("Each CSV sweep must have strictly increasing frequencies")
	return dict(sweeps)


def _local_maxima(samples: list[tuple[float, float]]) -> list[Peak]:
	peaks = []
	for index in range(1, len(samples) - 1):
		if not (
			samples[index][1] > samples[index - 1][1]
			and samples[index][1] > samples[index + 1][1]
		):
			continue
		left_frequency, left_value = samples[index - 1]
		frequency, value = samples[index]
		right_frequency, right_value = samples[index + 1]
		left_width = frequency - left_frequency
		right_width = right_frequency - frequency
		left_slope = (value - left_value) / left_width
		right_slope = (right_value - value) / right_width
		curvature = (right_slope - left_slope) / (left_width + right_width)
		if curvature >= 0:
			peaks.append(Peak(frequency, value))
			continue
		slope = left_slope + curvature * left_width
		offset = -slope / (2.0 * curvature)
		if not -left_width <= offset <= right_width:
			peaks.append(Peak(frequency, value))
			continue
		peaks.append(
			Peak(
				frequency + offset,
				value + slope * offset + curvature * offset**2,
			)
		)
	return peaks


def _select_branch(
	sweeps: dict[tuple[float, float], list[tuple[float, float]]],
) -> dict[tuple[float, float], tuple[Peak | None, int]]:
	selected: dict[tuple[float, float], tuple[Peak | None, int]] = {}
	thicknesses = sorted({thickness for _, thickness in sweeps})

	for thickness in thicknesses:
		permittivities = sorted(
			permittivity
			for permittivity, row_thickness in sweeps
			if row_thickness == thickness
		)
		reference_key = (REFERENCE_PERMITTIVITY, thickness)
		if reference_key not in sweeps:
			raise ValueError(
				f"No er=1 reference sweep is available at {thickness:g} mm"
			)
		reference_candidates = _local_maxima(sweeps[reference_key])
		if not reference_candidates:
			raise ValueError(
				f"No interior resonance peak found in er=1 sweep at {thickness:g} mm"
			)
		previous = max(reference_candidates, key=lambda peak: peak.s21_db)
		selected[reference_key] = (previous, len(reference_candidates))

		for permittivity in (value for value in permittivities if value > 1):
			key = (permittivity, thickness)
			candidates = _local_maxima(sweeps[key])
			if not candidates:
				selected[key] = (None, 0)
				continue

			# Follow the closest resonance from the preceding permittivity,
			# penalizing upward frequency jumps without imposing a fixed window.
			previous = min(
				candidates,
				key=lambda peak: (
					abs(peak.frequency_ghz - previous.frequency_ghz)
					+ 4.0
					* max(peak.frequency_ghz - previous.frequency_ghz, 0.0),
					-peak.s21_db,
				),
			)
			selected[key] = (previous, len(candidates))

	return selected


def build_lookup_table(
	sweeps: dict[tuple[float, float], list[tuple[float, float]]],
) -> list[dict[str, float | int | str]]:
	peaks = _select_branch(sweeps)
	rows: list[dict[str, float | int | str]] = []
	reference_by_thickness = {
		thickness: peak.frequency_ghz
		for (permittivity, thickness), (peak, _) in peaks.items()
		if permittivity == REFERENCE_PERMITTIVITY and peak is not None
	}

	k_by_point: dict[tuple[float, float], float] = {}
	k_by_thickness: dict[float, list[tuple[float, float]]] = defaultdict(list)
	for (permittivity, thickness), (peak, _) in peaks.items():
		if peak is None or permittivity <= REFERENCE_PERMITTIVITY:
			continue
		reference_frequency = reference_by_thickness[thickness]
		k_epsilon = (
			reference_frequency - peak.frequency_ghz
		) / (
			thickness * reference_frequency
			* (permittivity - REFERENCE_PERMITTIVITY)
		)
		if math.isfinite(k_epsilon) and k_epsilon > 0:
			k_by_point[(permittivity, thickness)] = k_epsilon
			k_by_thickness[thickness].append((permittivity, k_epsilon))

	p_es_by_thickness: dict[float, float] = {}
	for thickness in reference_by_thickness:
		points = k_by_thickness.get(thickness, [])
		points.sort()
		if len(points) < 2:
			raise ValueError(
				f"At least two positive Kε values are required at {thickness:g} mm "
				"to estimate specimen energy filling factor"
			)
		(epsilon_1, k_1), (epsilon_2, k_2) = points[:2]
		k_at_er1 = k_1 + (1.0 - epsilon_1) * (
			(k_2 - k_1) / (epsilon_2 - epsilon_1)
		)
		p_es = 2.0 * thickness * k_at_er1
		if not math.isfinite(p_es) or not 0 < p_es <= 1:
			raise ValueError(
				f"CSV-derived specimen energy filling factor is invalid at "
				f"{thickness:g} mm: {p_es:g}"
			)
		p_es_by_thickness[thickness] = p_es

	for (permittivity, thickness), (peak, candidate_count) in sorted(peaks.items()):
		reference_frequency = reference_by_thickness[thickness]
		k_epsilon = k_by_point.get((permittivity, thickness), "")
		p_es = p_es_by_thickness[thickness]

		rows.append(
			{
				"permittivity_r": permittivity,
				"sample_thickness_mm": thickness,
				"resonance_frequency_ghz": (
					peak.frequency_ghz if peak is not None else ""
				),
				"empty_reference_frequency_ghz": reference_frequency,
				"peak_s21_db": peak.s21_db if peak is not None else "",
				"local_peak_candidate_count": candidate_count,
				"k_epsilon_per_mm": k_epsilon,
				"sample_energy_filling_factor_estimate": p_es,
			}
		)
	return rows


def main() -> None:
	sweeps = _read_sweeps(INPUT_FILE)
	if not sweeps:
		raise ValueError(f"No sweep samples found in {INPUT_FILE}")
	rows = build_lookup_table(sweeps)
	OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
	with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as destination:
		writer = csv.DictWriter(destination, fieldnames=list(rows[0]))
		writer.writeheader()
		writer.writerows(rows)

	valid_count = sum(
		row["k_epsilon_per_mm"] != "" for row in rows
	)
	print(f"Wrote {len(rows)} entries to {OUTPUT_FILE}")
	print(f"{valid_count} entries have positive K_epsilon values")
	for thickness in sorted({float(row["sample_thickness_mm"]) for row in rows}):
		reference = next(
			float(row["empty_reference_frequency_ghz"])
			for row in rows
			if float(row["sample_thickness_mm"]) == thickness
		)
		p_es = next(
			float(row["sample_energy_filling_factor_estimate"])
			for row in rows
			if float(row["sample_thickness_mm"]) == thickness
		)
		print(
			f"Thickness {thickness:g} mm: er=1 reference resonance "
			f"{reference:.9g} GHz; estimated p_es="
			f"{p_es:.8g}"
		)


if __name__ == "__main__":
	main()
