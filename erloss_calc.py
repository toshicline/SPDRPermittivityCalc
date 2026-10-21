import csv
import math
from pathlib import Path


EMPTY_FILE = Path(__file__).with_name("SPDR_model_v5_empty_0.05mm.s2p")
MUT_FILE = Path(__file__).with_name("SPDR_model_v5_teflon_0.05mm.s2p")
LOOKUP_FILE = Path(__file__).parent / "filling_factor" / "ffl_finalmaybe.csv"

DEFAULT_SAMPLE_THICKNESS_MM = 0.05
MAX_ITERATIONS = 500
CONVERGENCE_TOLERANCE = 1e-9


def read_touchstone_s21(filename: Path) -> tuple[list[float], list[complex]]:
	"""Read frequency and S21 from a two-port Touchstone v1 file."""
	scales = {"HZ": 1.0, "KHZ": 1e3, "MHZ": 1e6, "GHZ": 1e9}
	unit, representation = "GHZ", "MA"
	found_option_line = False
	values: list[float] = []
	for line_number, line in enumerate(
		filename.read_text(encoding="utf-8", errors="replace").splitlines(),
		start=1,
	):
		line = line.split("!", 1)[0].strip()
		if not line:
			continue
		if line.startswith("#"):
			fields = line[1:].upper().split()
			if not fields or fields[0] not in scales:
				raise ValueError(f"Unsupported Touchstone frequency unit in {filename}")
			unit = fields[0]
			representation = next(
				(value for value in ("RI", "MA", "DB") if value in fields),
				"",
			)
			if not representation:
				raise ValueError(
					f"Unsupported Touchstone data format in {filename}"
				)
			found_option_line = True
			continue
		try:
			values.extend(float(value) for value in line.replace(",", " ").split())
		except ValueError as error:
			raise ValueError(
				f"Invalid numeric data on line {line_number} of {filename}"
			) from error

	if not found_option_line or not values or len(values) % 9:
		raise ValueError(f"Invalid two-port Touchstone data in {filename}")
	if not all(math.isfinite(value) for value in values):
		raise ValueError(f"Touchstone data must be finite in {filename}")

	frequency: list[float] = []
	s21: list[complex] = []
	for offset in range(0, len(values), 9):
		row = values[offset : offset + 9]
		frequency.append(row[0] * scales[unit])
		first, second = row[3:5]
		if representation == "RI":
			value = complex(first, second)
		elif representation == "DB":
			value = 10.0 ** (first / 20.0) * complex(
				math.cos(math.radians(second)),
				math.sin(math.radians(second)),
			)
		else:
			value = first * complex(
				math.cos(math.radians(second)),
				math.sin(math.radians(second)),
			)
		s21.append(value)

	ordered = sorted(zip(frequency, s21), key=lambda item: item[0])
	frequency = [item[0] for item in ordered]
	s21 = [item[1] for item in ordered]
	if any(
		not math.isfinite(value)
		for value in frequency
	) or any(right <= left for left, right in zip(frequency, frequency[1:])):
		raise ValueError(f"Touchstone frequencies must be finite and unique in {filename}")
	return frequency, s21


def _local_peak_indices(power: list[float]) -> list[int]:
	return [
		index
		for index in range(1, len(power) - 1)
		if power[index] > power[index - 1]
		and power[index] > power[index + 1]
	]


def _refine_peak(
	frequency: list[float],
	power: list[float],
	index: int,
) -> tuple[float, float]:
	left_power, peak_power, right_power = (
		power[index - 1],
		power[index],
		power[index + 1],
	)
	if min(left_power, peak_power, right_power) <= 0:
		return frequency[index], peak_power
	left_width = frequency[index] - frequency[index - 1]
	right_width = frequency[index + 1] - frequency[index]
	left_value, peak_value, right_value = (
		10.0 * math.log10(left_power),
		10.0 * math.log10(peak_power),
		10.0 * math.log10(right_power),
	)
	left_slope = (peak_value - left_value) / left_width
	right_slope = (right_value - peak_value) / right_width
	curvature = (right_slope - left_slope) / (left_width + right_width)
	if curvature >= 0:
		return frequency[index], peak_power
	slope = left_slope + curvature * left_width
	offset = -slope / (2.0 * curvature)
	if not -left_width <= offset <= right_width:
		return frequency[index], peak_power
	refined_db = peak_value + slope * offset + curvature * offset**2
	return frequency[index] + offset, 10.0 ** (refined_db / 10.0)


def _crossing_frequency(
	frequency: list[float],
	power: list[float],
	left_index: int,
	right_index: int,
	level: float,
) -> float:
	left_power = power[left_index]
	right_power = power[right_index]
	if right_power == left_power:
		return (frequency[left_index] + frequency[right_index]) / 2.0
	fraction = (level - left_power) / (right_power - left_power)
	return frequency[left_index] + fraction * (
		frequency[right_index] - frequency[left_index]
	)


def resonance_q(
	frequency: list[float],
	s21: list[complex],
	expected_frequency_hz: float | None = None,
) -> tuple[float, float]:
	if len(frequency) != len(s21) or len(frequency) < 3:
		raise ValueError("At least three matching frequency and S21 samples are required")
	power = [abs(value) ** 2 for value in s21]
	peak_indices = _local_peak_indices(power)
	if not peak_indices:
		raise ValueError("No interior S21 resonance peak was found")
	if expected_frequency_hz is None:
		peak_index = max(peak_indices, key=lambda index: power[index])
	else:
		peak_index = min(
			peak_indices,
			key=lambda index: (
				abs(
					_refine_peak(frequency, power, index)[0]
					- expected_frequency_hz
				),
				-frequency[index],
			),
		)

	resonance_frequency, peak_power = _refine_peak(frequency, power, peak_index)
	half_power = peak_power / 2.0
	left_index = next(
		(
			index
			for index in range(peak_index - 1, -1, -1)
			if power[index] <= half_power
		),
		None,
	)
	right_index = next(
		(
			index
			for index in range(peak_index + 1, len(power))
			if power[index] <= half_power
		),
		None,
	)
	if left_index is None or right_index is None:
		raise ValueError("Touchstone sweep does not span both half-power points")

	left_frequency = _crossing_frequency(
		frequency, power, left_index, left_index + 1, half_power
	)
	right_frequency = _crossing_frequency(
		frequency, power, right_index - 1, right_index, half_power
	)
	bandwidth = right_frequency - left_frequency
	if bandwidth <= 0:
		raise ValueError("Resonance bandwidth must be positive")
	return resonance_frequency, resonance_frequency / bandwidth


def _read_lookup(
	filename: Path,
) -> list[tuple[float, float, float, float, float]]:
	entries = []
	required = {
		"permittivity_r",
		"sample_thickness_mm",
		"resonance_frequency_ghz",
		"k_epsilon_per_mm",
		"sample_energy_filling_factor_estimate",
	}
	with filename.open("r", newline="", encoding="utf-8-sig") as source:
		reader = csv.DictReader(source)
		if reader.fieldnames is None or not required.issubset(reader.fieldnames):
			raise ValueError(
				f"Lookup table must contain columns: {', '.join(sorted(required))}"
			)
		for line_number, row in enumerate(reader, start=2):
			try:
				permittivity = float(row["permittivity_r"])
				thickness = float(row["sample_thickness_mm"])
				resonance_text = row["resonance_frequency_ghz"]
				k_text = row["k_epsilon_per_mm"]
				k_epsilon = float(k_text) if k_text.strip() else math.nan
				p_es_text = row["sample_energy_filling_factor_estimate"]
				p_es = (
					float(p_es_text) if p_es_text.strip() else math.nan
				)
			except (TypeError, ValueError) as error:
				raise ValueError(
					f"Invalid numeric value on lookup CSV line {line_number}"
				) from error
			if not resonance_text.strip():
				continue
			try:
				resonance_ghz = float(resonance_text)
			except ValueError as error:
				raise ValueError(
					f"Invalid resonance on lookup CSV line {line_number}"
				) from error
			if not all(
				math.isfinite(value)
				for value in (permittivity, thickness, resonance_ghz)
			):
				raise ValueError(
					f"Non-finite resonance value on lookup CSV line {line_number}"
				)
			entries.append(
				(permittivity, thickness, resonance_ghz, k_epsilon, p_es)
			)
	if not entries:
		raise ValueError(f"No usable rows found in lookup table {filename}")
	return entries


def _curve_for_thickness(
	entries: list[tuple[float, float, float, float, float]],
	sample_thickness_mm: float,
) -> list[tuple[float, float, float, float]]:
	by_permittivity: dict[float, list[tuple[float, float, float, float]]] = {}
	for permittivity, thickness, resonance_ghz, k_epsilon, p_es in entries:
		by_permittivity.setdefault(permittivity, []).append(
			(thickness, resonance_ghz, k_epsilon, p_es)
		)
	curve = []
	for permittivity, thickness_rows in by_permittivity.items():
		thickness_rows.sort()
		exact = next(
			(
				row
				for row in thickness_rows
				if math.isclose(
					row[0], sample_thickness_mm, rel_tol=0.0, abs_tol=1e-12
				)
			),
			None,
		)
		if exact is not None:
			_, resonance_ghz, k_epsilon, p_es = exact
		else:
			lower = [row for row in thickness_rows if row[0] < sample_thickness_mm]
			upper = [row for row in thickness_rows if row[0] > sample_thickness_mm]
			if not lower or not upper:
				continue
			left, right = lower[-1], upper[0]
			fraction = (sample_thickness_mm - left[0]) / (right[0] - left[0])
			resonance_ghz = left[1] + fraction * (right[1] - left[1])
			k_epsilon = (
				left[2] + fraction * (right[2] - left[2])
				if math.isfinite(left[2]) and math.isfinite(right[2])
				else math.nan
			)
			p_es = (
				left[3] + fraction * (right[3] - left[3])
				if math.isfinite(left[3]) and math.isfinite(right[3])
				else math.nan
			)
		curve.append((permittivity, resonance_ghz, k_epsilon, p_es))

	curve.sort()
	if len(curve) < 2 or not any(
		math.isfinite(k_epsilon) and k_epsilon > 0
		for _, _, k_epsilon, _ in curve
	):
		raise ValueError(
			f"Lookup table does not cover sample thickness "
			f"{sample_thickness_mm:g} mm"
		)
	return curve


def _interpolate(
	curve: list[tuple[float, float, float, float]],
	permittivity: float,
	column: int,
) -> float:
	if not math.isfinite(permittivity):
		raise ValueError("Relative permittivity must be finite")
	if permittivity < curve[0][0] or permittivity > curve[-1][0]:
		raise ValueError(
			f"Permittivity {permittivity:g} is outside lookup range "
			f"{curve[0][0]:g} to {curve[-1][0]:g}"
		)
	for row in curve:
		if math.isclose(row[0], permittivity, rel_tol=0.0, abs_tol=1e-12):
			value = row[column]
			if not math.isfinite(value):
				raise ValueError(
					f"No lookup value is available at er={permittivity:g}"
				)
			return value

	upper_index = next(
		index for index, row in enumerate(curve) if row[0] > permittivity
	)
	lower = curve[upper_index - 1]
	upper = curve[upper_index]
	left_value, right_value = lower[column], upper[column]
	if not math.isfinite(left_value) or not math.isfinite(right_value):
		raise ValueError(
			f"Lookup values do not bracket er={permittivity:g}"
		)
	fraction = (permittivity - lower[0]) / (upper[0] - lower[0])
	return left_value + fraction * (right_value - left_value)


def solve_permittivity(
	frequency_difference_hz: float,
	empty_frequency_hz: float,
	sample_thickness_mm: float,
	curve: list[tuple[float, float, float, float]],
	initial_guess: float,
) -> tuple[float, float]:
	if not math.isfinite(frequency_difference_hz) or frequency_difference_hz <= 0:
		raise ValueError("Resonance frequency difference must be positive and finite")
	if not math.isfinite(empty_frequency_hz) or empty_frequency_hz <= 0:
		raise ValueError("Empty resonance frequency must be positive and finite")
	if not math.isfinite(sample_thickness_mm) or sample_thickness_mm <= 0:
		raise ValueError("Sample thickness must be positive and finite")
	if not math.isfinite(initial_guess) or initial_guess <= 1:
		raise ValueError("Initial relative permittivity guess must be finite and above 1")

	epsilon = initial_guess
	for _ in range(MAX_ITERATIONS):
		k_epsilon = _interpolate(curve, epsilon, 2)
		if not math.isfinite(k_epsilon) or k_epsilon <= 0:
			raise ValueError(
				f"K_epsilon must be positive and finite, got {k_epsilon:g}"
			)
		calculated_epsilon = 1.0 + frequency_difference_hz / (
			sample_thickness_mm * empty_frequency_hz * k_epsilon
		)
		next_epsilon = 0.5 * (epsilon + calculated_epsilon)
		if math.isclose(
			next_epsilon,
			epsilon,
			rel_tol=CONVERGENCE_TOLERANCE,
			abs_tol=CONVERGENCE_TOLERANCE,
		):
			k_epsilon = _interpolate(curve, next_epsilon, 2)
			return next_epsilon, k_epsilon
		epsilon = next_epsilon
	raise ValueError(
		f"Permittivity iteration did not converge after {MAX_ITERATIONS} steps"
	)


def estimate_loss_tangent(
	empty_q: float,
	sample_q: float,
	sample_energy_filling_factor: float,
) -> float:
	"""Estimate tan(delta) assuming common external and fixture losses cancel."""
	if (
		not math.isfinite(empty_q)
		or not math.isfinite(sample_q)
		or empty_q <= 0
		or sample_q <= 0
	):
		raise ValueError("Q factors must be positive and finite")
	if (
		not math.isfinite(sample_energy_filling_factor)
		or not 0 < sample_energy_filling_factor <= 1
	):
		raise ValueError("Sample energy filling factor must be in (0, 1]")
	return (
		1.0 / sample_q - 1.0 / empty_q
	) / sample_energy_filling_factor


def _prompt_float(
	prompt: str,
	minimum: float | None = None,
	maximum: float | None = None,
	default: float | None = None,
) -> float:
	while True:
		suffix = f" [{default:g}]" if default is not None else ""
		text = input(f"{prompt}{suffix}: ").strip()
		if not text and default is not None:
			return default
		try:
			value = float(text)
		except ValueError:
			print("Enter a numeric value.")
			continue
		if not math.isfinite(value):
			print("Enter a finite numeric value.")
			continue
		if minimum is not None and value < minimum:
			print(f"Enter a value of at least {minimum:g}.")
			continue
		if maximum is not None and value > maximum:
			print(f"Enter a value no greater than {maximum:g}.")
			continue
		return value


def main() -> None:
	entries = _read_lookup(LOOKUP_FILE)
	minimum_thickness = min(row[1] for row in entries)
	maximum_thickness = max(row[1] for row in entries)
	thickness = _prompt_float(
		f"Sample thickness in mm ({minimum_thickness:g} to {maximum_thickness:g})",
		minimum_thickness,
		maximum_thickness,
		DEFAULT_SAMPLE_THICKNESS_MM,
	)
	curve = _curve_for_thickness(entries, thickness)
	minimum_permittivity = next(
		permittivity
		for permittivity, _, k_epsilon, _ in curve
		if permittivity > 1.0
		and math.isfinite(k_epsilon)
		and k_epsilon > 0
	)
	maximum_permittivity = max(
		permittivity
		for permittivity, _, k_epsilon, _ in curve
		if math.isfinite(k_epsilon) and k_epsilon > 0
	)
	initial_guess = _prompt_float(
		f"Initial relative permittivity guess "
		f"({minimum_permittivity:g} to {maximum_permittivity:g})",
		minimum_permittivity,
		maximum_permittivity,
	)
	expected_resonance_ghz = _interpolate(curve, initial_guess, 1)

	empty_frequency, empty_s21 = read_touchstone_s21(EMPTY_FILE)
	mut_frequency, mut_s21 = read_touchstone_s21(MUT_FILE)
	empty_resonance_hz, empty_q = resonance_q(empty_frequency, empty_s21)
	mut_resonance_hz, mut_q = resonance_q(
		mut_frequency,
		mut_s21,
		expected_resonance_ghz * 1e9,
	)
	if mut_resonance_hz >= empty_resonance_hz:
		raise ValueError(
			"The selected MUT resonance is not below the empty-resonator resonance; "
			"check the chosen peak branch and Touchstone inputs."
		)

	frequency_difference_hz = empty_resonance_hz - mut_resonance_hz
	epsilon_r, k_epsilon = solve_permittivity(
		frequency_difference_hz,
		empty_resonance_hz,
		thickness,
		curve,
		initial_guess,
	)
	p_es = _interpolate(curve, epsilon_r, 3)
	loss_tangent = estimate_loss_tangent(empty_q, mut_q, p_es)
	if loss_tangent < 0:
		print(
			"Warning: the calculated loss tangent is negative; the MUT loaded Q "
			"exceeds the empty-resonator Q."
		)
	print(
		f"Empty resonance = {empty_resonance_hz:.9g} Hz, loaded Q = {empty_q:.6g}"
	)
	print(
		f"MUT resonance = {mut_resonance_hz:.9g} Hz, loaded Q = {mut_q:.6g} "
		f"(lookup prediction {expected_resonance_ghz:.9g} GHz)"
	)
	print(f"Sample thickness = {thickness:g} mm")
	print(f"K_epsilon = {k_epsilon:.8g} mm^-1")
	print(f"Estimated sample energy filling factor p_es = {p_es:.8g}")
	print(f"Relative permittivity = {epsilon_r:.8g}")
	print(f"Loss tangent = {loss_tangent:.8g}")


if __name__ == "__main__":
	main()
