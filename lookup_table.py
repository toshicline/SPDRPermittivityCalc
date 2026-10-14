import csv
import math
from dataclasses import dataclass
from pathlib import Path
from erloss_calc import read_touchstone_s21, resonance_q


MAX_FREQUENCY_GHZ = 10.1
MAX_RESONANCE_DROP_FRACTION = 0.02
INPUT_FILE = Path(__file__).with_name("S Parameter Plot2 v2.csv")
OUTPUT_FILE = Path(__file__).with_name("filling_factor_lookupv2.csv")
EMPTY_REFERENCE_FILE = Path(__file__).with_name("SPDR_model_v5_empty.s2p")


@dataclass
class SweepPeak:
	resonance_frequency_ghz: float | None = None
	s21_db: float | None = None


def read_sweep_peaks(
	filename: Path, fixed_thickness_mm: float | None = None
) -> dict[tuple[float, float], SweepPeak]:
	"""Track the strongest interior S21 peak below the previous permittivity's peak."""
	sweep_samples: dict[tuple[float, float], list[tuple[float, float]]] = {}
	with filename.open("r", newline="", encoding="utf-8-sig") as source:
		reader = csv.DictReader(source)
		required_columns = {"$permittivity_r []", "Freq [GHz]", "dB(S(2,1)) []"}
		if fixed_thickness_mm is None:
			required_columns.add("$sample_thickness [mm]")
		if reader.fieldnames is None or not required_columns.issubset(reader.fieldnames):
			raise ValueError(f"CSV must contain columns: {', '.join(sorted(required_columns))}")

		for line_number, row in enumerate(reader, start=2):
			try:
				permittivity = float(row["$permittivity_r []"])
				thickness_mm = (
					fixed_thickness_mm
					if fixed_thickness_mm is not None
					else float(row["$sample_thickness [mm]"])
				)
				frequency_ghz = float(row["Freq [GHz]"])
				s21_db = float(row["dB(S(2,1)) []"])
			except (TypeError, ValueError) as error:
				raise ValueError(f"Invalid numeric value on CSV line {line_number}") from error

			if not all(math.isfinite(value) for value in (permittivity, thickness_mm, frequency_ghz, s21_db)):
				raise ValueError(f"Non-finite numeric value on CSV line {line_number}")
			key = (permittivity, thickness_mm)
			sweep_samples.setdefault(key, []).append((frequency_ghz, s21_db))

	peaks: dict[tuple[float, float], SweepPeak] = {}
	for thickness_mm in sorted({thickness for _, thickness in sweep_samples}):
		permittivities = sorted(
			permittivity
			for permittivity, thickness in sweep_samples
			if thickness == thickness_mm
		)
		previous_permittivity: float | None = None
		previous_frequency: float | None = None
		for permittivity in permittivities:
			key = (permittivity, thickness_mm)
			samples = sweep_samples[key]
			maximum_frequency = min(
				MAX_FREQUENCY_GHZ,
				previous_frequency if previous_frequency is not None else MAX_FREQUENCY_GHZ,
			)
			minimum_frequency = 0.0
			if previous_frequency is not None and previous_permittivity is not None:
				skipped_steps = sum(
					previous_permittivity < value <= permittivity
					for value in permittivities
				)
				minimum_frequency = previous_frequency * (
					1.0 - MAX_RESONANCE_DROP_FRACTION
				) ** skipped_steps
			candidates = [
				samples[index]
				for index in range(1, len(samples) - 1)
				if minimum_frequency <= samples[index][0] < maximum_frequency
				and samples[index][1] > samples[index - 1][1]
				and samples[index][1] > samples[index + 1][1]
			]
			peak = SweepPeak()
			if candidates:
				peak_frequency, peak_s21_db = max(
					candidates, key=lambda sample: sample[1]
				)
				peak = SweepPeak(peak_frequency, peak_s21_db)
				previous_permittivity = permittivity
				previous_frequency = peak_frequency
			peaks[key] = peak

	return peaks


def build_lookup_table(
	peaks: dict[tuple[float, float], SweepPeak], empty_reference_frequency_ghz: float
) -> list[dict[str, float | str]]:
	"""Calculate coefficients against the same empty Touchstone reference used by erloss_calc."""
	rows: list[dict[str, float | str]] = []
	for (permittivity, thickness_mm), peak in sorted(peaks.items()):
		reference_frequency = empty_reference_frequency_ghz
		coefficient: float | str = ""
		if (
			peak.resonance_frequency_ghz is not None
			and not math.isclose(permittivity, 1.0, rel_tol=0.0, abs_tol=1e-12)
		):
			f0 = reference_frequency
			fr = peak.resonance_frequency_ghz
			coefficient = max(0.0, ((f0 / fr) ** 2 - 1.0) / (permittivity - 1.0))

		rows.append(
			{
				"permittivity_r": permittivity,
				"sample_thickness_mm": thickness_mm,
				"measured_resonance_frequency_ghz": (
					peak.resonance_frequency_ghz
					if peak.resonance_frequency_ghz is not None
					else ""
				),
				"filling_factor_correction_coefficient": coefficient,
				"coefficient_source": (
					"reference"
					if math.isclose(permittivity, 1.0, rel_tol=0.0, abs_tol=1e-12)
					else "measured" if coefficient != "" else "unavailable"
				),
			}
		)

	by_thickness: dict[float, list[dict[str, float | str]]] = {}
	for row in rows:
		thickness_mm = row["sample_thickness_mm"]
		by_thickness.setdefault(thickness_mm, []).append(row)

	for thickness_rows in by_thickness.values():
		anchors = sorted(
			(
				(row["permittivity_r"], row["filling_factor_correction_coefficient"])
				for row in thickness_rows
				if row["permittivity_r"] > 1
				and isinstance(row["filling_factor_correction_coefficient"], float)
				and row["filling_factor_correction_coefficient"] > 0
			),
			key=lambda item: item[0],
		)
		if len(anchors) < 2:
			continue

		for row in thickness_rows:
			if row["coefficient_source"] != "unavailable":
				continue
			permittivity = row["permittivity_r"]
			lower = [point for point in anchors if point[0] < permittivity]
			upper = [point for point in anchors if point[0] > permittivity]
			if lower and upper:
				left, right = lower[-1], upper[0]
				source = "interpolated"
			elif not lower:
				left, right = anchors[0], anchors[1]
				source = "extrapolated"
			else:
				left, right = anchors[-2], anchors[-1]
				source = "extrapolated"

			fraction = (permittivity - left[0]) / (right[0] - left[0])
			coefficient = left[1] + fraction * (right[1] - left[1])
			if not math.isfinite(coefficient) or not 0 < coefficient <= 1:
				continue
			row["filling_factor_correction_coefficient"] = coefficient
			row["coefficient_source"] = source
	return rows


def main() -> None:
	peaks = read_sweep_peaks(INPUT_FILE)
	if not peaks:
		raise ValueError(f"No S21 sweep samples below {MAX_FREQUENCY_GHZ:g} GHz were found")
	empty_frequency_hz, _ = resonance_q(*read_touchstone_s21(EMPTY_REFERENCE_FILE))
	empty_frequency_ghz = empty_frequency_hz / 1e9
	for (permittivity, thickness_mm), peak in peaks.items():
		if math.isclose(permittivity, 1.0, rel_tol=0.0, abs_tol=1e-12) and peak.resonance_frequency_ghz is not None:
			difference_mhz = (peak.resonance_frequency_ghz - empty_frequency_ghz) * 1000
			if abs(difference_mhz) > 1.0:
				print(
					f"Warning: epsilon=1 sweep at {thickness_mm:g} mm differs from the empty "
					f"Touchstone resonance by {difference_mhz:.3g} MHz"
				)
	rows = build_lookup_table(peaks, empty_frequency_ghz)
	with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as destination:
		writer = csv.DictWriter(destination, fieldnames=rows[0].keys())
		writer.writeheader()
		writer.writerows(rows)

	found_count = sum(bool(row["measured_resonance_frequency_ghz"]) for row in rows)
	interpolated_count = sum(row["coefficient_source"] == "interpolated" for row in rows)
	extrapolated_count = sum(row["coefficient_source"] == "extrapolated" for row in rows)
	print(f"Wrote {len(rows)} sweep entries to {OUTPUT_FILE}")
	print(
		f"Found {found_count} tracked local peaks below the previous-permittivity "
		f"frequency (initial limit {MAX_FREQUENCY_GHZ:g} GHz); "
		f"{len(rows) - found_count} sweeps have no local peak in that band"
	)
	print(
		f"Filled {interpolated_count} coefficient gaps by interpolation and "
		f"{extrapolated_count} by extrapolation"
	)


if __name__ == "__main__":
	main()