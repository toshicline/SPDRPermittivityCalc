import csv
import math
from pathlib import Path
import numpy as np

MAX_THICKNESS_INTERPOLATION_MM = 0.95
MAX_PERMITTIVITY_INTERVAL_RATIO = 1.4

SAMPLE_THICKNESS_MM = 0.05
EMPTY_FILE_NAME = "SPDR_model_v5_empty.s2p"
MUT_FILE_NAME = "SPDR_model_v5_teflon_0.05mm.s2p"
LOOKUP_FILE_NAME = "filling_factor_lookup.csv"


def read_touchstone_s21(filename):
	"""Return frequency (Hz) and complex S21 from a Touchstone v1 .s2p file."""
	scales = {"HZ": 1.0, "KHZ": 1e3, "MHZ": 1e6, "GHZ": 1e9}
	unit, representation = "GHZ", "MA"
	values = []
	for line in Path(filename).read_text(errors="replace").splitlines():
		line = line.split("!", 1)[0].strip()
		if not line:
			continue
		if line.startswith("#"):
			fields = line[1:].upper().split()
			if fields:
				unit = fields[0]
			representation = next((x for x in ("RI", "MA", "DB") if x in fields), "MA")
			continue
		try:
			values.extend(float(x) for x in line.replace(",", " ").split())
		except ValueError:
			continue
	if unit not in scales or len(values) % 9:
		raise ValueError(f"Invalid or unsupported two-port Touchstone file: {filename}")
	data = np.asarray(values).reshape(-1, 9)
	f = data[:, 0] * scales[unit]
	# Touchstone order: S11, S21, S12, S22; two values per parameter.
	x, y = data[:, 3], data[:, 4]
	if representation == "RI":
		s21 = x + 1j * y
	elif representation == "DB":
		s21 = 10 ** (x / 20) * np.exp(1j * np.deg2rad(y))
	else:
		s21 = x * np.exp(1j * np.deg2rad(y))
	ix = np.argsort(f)
	return f[ix], s21[ix]


def resonance_q(frequency, s21, max_frequency=None):
	power = np.abs(s21) ** 2
	if max_frequency is not None:
		mask = frequency < max_frequency
		if not np.any(mask):
			raise ValueError(f"No resonance below {max_frequency:.9g} Hz was found")
		power = np.where(mask, power, -np.inf)
	peak = int(np.argmax(power))
	if peak == 0 or peak == len(power) - 1:
		raise ValueError("Resonance peak is at a sweep boundary")
	half = power[peak] / 2
	left = next((i for i in range(peak - 1, -1, -1) if power[i] <= half), None)
	right = next((i for i in range(peak + 1, len(power)) if power[i] <= half), None)
	if left is None or right is None:
		raise ValueError("Sweep does not span both half-power points")

	def interpolate(i, j):
		return frequency[i] + (half - power[i]) * (frequency[j] - frequency[i]) / (power[j] - power[i])

	f_left = interpolate(left, left + 1)
	f_right = interpolate(right - 1, right)
	return frequency[peak], frequency[peak] / (f_right - f_left)


def filling_factor_curve(filename, sample_thickness_mm):
	"""Interpolate the lookup at the requested thickness, retaining extrapolation flags."""
	by_permittivity = {}
	with filename.open("r", newline="", encoding="utf-8-sig") as source:
		reader = csv.DictReader(source)
		required_columns = {
			"permittivity_r",
			"sample_thickness_mm",
			"filling_factor_correction_coefficient",
		}
		if reader.fieldnames is None or not required_columns.issubset(reader.fieldnames):
			raise ValueError(f"Lookup table must contain columns: {', '.join(sorted(required_columns))}")
		for row in reader:
			try:
				epsilon = float(row["permittivity_r"])
				thickness = float(row["sample_thickness_mm"])
				coefficient = float(row["filling_factor_correction_coefficient"])
			except (TypeError, ValueError):
				continue
			extrapolated = row.get("coefficient_source") == "extrapolated"
			if epsilon <= 1 or coefficient <= 0:
				continue
			if not all(math.isfinite(value) for value in (epsilon, thickness, coefficient)):
				continue
			by_permittivity.setdefault(epsilon, []).append(
				(thickness, coefficient, extrapolated)
			)

	curve = []
	for epsilon, thickness_values in by_permittivity.items():
		thickness_values.sort()
		exact = next(
			(
				(thickness, coefficient, extrapolated)
				for thickness, coefficient, extrapolated in thickness_values
				if math.isclose(thickness, sample_thickness_mm, rel_tol=0.0, abs_tol=1e-12)
			),
			None,
		)
		if exact is not None:
			_, coefficient, extrapolated = exact
		else:
			lower = [item for item in thickness_values if item[0] < sample_thickness_mm]
			upper = [item for item in thickness_values if item[0] > sample_thickness_mm]
			if not lower or not upper:
				continue
			lower_thickness, lower_coefficient, lower_extrapolated = lower[-1]
			upper_thickness, upper_coefficient, upper_extrapolated = upper[0]
			if upper_thickness - lower_thickness > MAX_THICKNESS_INTERPOLATION_MM:
				continue
			fraction = (sample_thickness_mm - lower_thickness) / (upper_thickness - lower_thickness)
			coefficient = lower_coefficient + fraction * (upper_coefficient - lower_coefficient)
			extrapolated = lower_extrapolated or upper_extrapolated
		if coefficient > 0:
			curve.append((epsilon, coefficient, float(extrapolated)))

	curve.sort()
	if len(curve) < 2:
		raise ValueError(
			f"Not enough positive lookup coefficients bracket thickness {sample_thickness_mm:g} mm"
		)
	return np.asarray(curve, dtype=float)


def solve_permittivity(frequency_shift, curve):
	"""Solve p(epsilon, thickness) * (epsilon - 1) = frequency_shift."""
	curve = np.asarray(curve, dtype=float)
	roots = []

	def uses_extrapolation(epsilon):
		exact = np.flatnonzero(np.isclose(curve[:, 0], epsilon, rtol=0.0, atol=1e-7))
		if exact.size:
			return bool(curve[exact[0], 2])
		upper_index = int(np.searchsorted(curve[:, 0], epsilon))
		return bool(curve[upper_index - 1, 2] or curve[upper_index, 2])

	for index in range(len(curve) - 1):
		lower = curve[index]
		upper = curve[index + 1]
		if upper[0] / lower[0] > MAX_PERMITTIVITY_INTERVAL_RATIO:
			continue

		def residual(epsilon):
			fraction = (epsilon - lower[0]) / (upper[0] - lower[0])
			coefficient = lower[1] + fraction * (upper[1] - lower[1])
			return coefficient * (epsilon - 1) - frequency_shift

		epsilon_samples = np.linspace(lower[0], upper[0], 33)
		residual_samples = [residual(epsilon) for epsilon in epsilon_samples]
		for sample_index in range(len(epsilon_samples) - 1):
			left = epsilon_samples[sample_index]
			right = epsilon_samples[sample_index + 1]
			left_residual = residual_samples[sample_index]
			right_residual = residual_samples[sample_index + 1]
			if abs(left_residual) < 1e-12:
				roots.append((left, uses_extrapolation(left)))
			elif left_residual * right_residual < 0:
				for _ in range(60):
					middle = (left + right) / 2
					middle_residual = residual(middle)
					if left_residual * middle_residual <= 0:
						right = middle
					else:
						left = middle
						left_residual = middle_residual
				root = (left + right) / 2
				roots.append((root, uses_extrapolation(root)))
		if abs(residual_samples[-1]) < 1e-12:
			root = epsilon_samples[-1]
			roots.append((root, uses_extrapolation(root)))

	unique_roots = []
	for root, used_extrapolation in sorted(roots):
		if not unique_roots or not math.isclose(
			root, unique_roots[-1][0], rel_tol=0.0, abs_tol=1e-7
		):
			unique_roots.append((root, used_extrapolation))
		else:
			unique_roots[-1] = (
				unique_roots[-1][0],
				unique_roots[-1][1] or used_extrapolation,
			)
	if not unique_roots:
		raise ValueError("Measured resonance shift has no solution within the supported lookup range")
	if len(unique_roots) > 1:
		choices = ", ".join(f"{root:.6g}" for root, _ in unique_roots)
		raise ValueError(
			f"Lookup table is non-unique at this thickness; possible relative permittivities: {choices}. "
			"Regenerate the sweep table with the same model and mode tracking as the Touchstone files."
		)
	epsilon, used_extrapolation = unique_roots[0]
	coefficient = float(np.interp(epsilon, curve[:, 0], curve[:, 1]))
	return epsilon, coefficient, used_extrapolation


def main():
	EMPTY_FILE = Path(__file__).with_name(EMPTY_FILE_NAME)
	MUT_FILE = Path(__file__).with_name(MUT_FILE_NAME)
	LOOKUP_FILE = Path(__file__).parent / "filling_factor" / LOOKUP_FILE_NAME
	# Read files and calculate resonance metrics. The MUT resonance must be lower
	# than the empty resonator so the perturbation formula stays physically valid.
	f0, q0 = resonance_q(*read_touchstone_s21(EMPTY_FILE))
	fm, qm = resonance_q(*read_touchstone_s21(MUT_FILE), max_frequency=f0)
	if fm >= f0:
		raise ValueError(
			f"Selected MUT resonance ({fm:.9g} Hz) is not below the empty resonance ({f0:.9g} Hz)"
		)
	print(f"Empty:   resonance = {f0:.9g} Hz, loaded Q = {q0:.6g}")
	print(f"With MUT: resonance = {fm:.9g} Hz, loaded Q = {qm:.6g}")

	# p depends on both thickness and permittivity, so solve the lookup relation.
	frequency_shift = (f0 / fm) ** 2 - 1
	curve = filling_factor_curve(LOOKUP_FILE, SAMPLE_THICKNESS_MM)
	epsilon_r, p, used_extrapolation = solve_permittivity(frequency_shift, curve)
	if not 0 < p <= 1:
		raise ValueError(f"Interpolated filling factor is outside (0, 1]: {p}")
	if used_extrapolation:
		print(
			"Warning: the calculated permittivity uses a filling-factor coefficient "
			"extrapolated from other lookup points."
		)

	# Assumes unchanged coupling and conductor losses between the two measurements.
	tan_delta = (1 / qm - 1 / q0) / p
	print(f"Sample thickness = {SAMPLE_THICKNESS_MM:g} mm")
	print(f"Filling factor correction coefficient = {p:.8g}")
	print(f"Relative permittivity = {epsilon_r:.8g}")
	print(f"Loss tangent = {tan_delta:.8g}")

if __name__ == "__main__":
	main()