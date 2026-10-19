import argparse
import csv
import math
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, Normalize


DEFAULT_INPUT_FILE = (
	Path(__file__).parent / "s_parameter" / "S_21_0.9mm.csv"
)
PERMITTIVITY_COLUMN = "$permittivity_r []"
THICKNESS_COLUMN = "$sample_thickness [mm]"
FREQUENCY_COLUMN = "Freq [GHz]"
S21_COLUMN = "dB(S(2,1)) []"


def read_sweeps(
	filename: Path,
	thickness_filter: float | None = None,
	constant_permittivity: float | None = None,
) -> dict[tuple[float, float], list[tuple[float, float]]]:
	"""Read sweeps grouped by permittivity and sample thickness."""
	sweeps: dict[tuple[float, float], list[tuple[float, float]]] = defaultdict(list)
	with filename.open("r", newline="", encoding="utf-8-sig") as source:
		reader = csv.DictReader(source)
		if reader.fieldnames is None:
			raise ValueError(f"CSV has no header: {filename}")

		required_columns = {FREQUENCY_COLUMN, S21_COLUMN}
		if not required_columns.issubset(reader.fieldnames):
			raise ValueError(
				f"CSV must contain columns: {', '.join(sorted(required_columns))}"
			)
		has_permittivity = PERMITTIVITY_COLUMN in reader.fieldnames
		has_thickness = THICKNESS_COLUMN in reader.fieldnames
		if constant_permittivity is not None and not math.isfinite(
			constant_permittivity
		):
			raise ValueError("Constant permittivity must be finite")
		if has_permittivity:
			if constant_permittivity is not None:
				raise ValueError(
					f"--permittivity is only valid when {PERMITTIVITY_COLUMN!r} "
					"is absent"
				)
			permittivity_fallback = None
		elif constant_permittivity is not None:
			permittivity_fallback = constant_permittivity
		else:
			match = re.search(
				r"(?:^|_)er(\d+(?:\.\d+)?)(?:_|$)",
				filename.stem,
				re.IGNORECASE,
			)
			if match is None:
				raise ValueError(
					f"CSV has no {PERMITTIVITY_COLUMN!r} column; provide "
					"constant_permittivity or include a value such as '_er2' "
					"in the filename"
				)
			permittivity_fallback = float(match.group(1))
			if not math.isfinite(permittivity_fallback):
				raise ValueError(f"Could not infer a finite permittivity from {filename}")

		for line_number, row in enumerate(reader, start=2):
			try:
				if has_permittivity:
					permittivity = float(row[PERMITTIVITY_COLUMN])
				else:
					assert permittivity_fallback is not None
					permittivity = permittivity_fallback
				frequency = float(row[FREQUENCY_COLUMN])
				s21_db = float(row[S21_COLUMN])
				thickness = (
					float(row[THICKNESS_COLUMN])
					if has_thickness
					else 0.0
				)
			except (TypeError, ValueError) as error:
				raise ValueError(
					f"Invalid numeric value on CSV line {line_number}"
				) from error

			if not all(
				math.isfinite(value)
				for value in (permittivity, frequency, s21_db, thickness)
			):
				raise ValueError(f"Non-finite numeric value on CSV line {line_number}")
			if thickness_filter is not None and not math.isclose(
				thickness, thickness_filter, rel_tol=0.0, abs_tol=1e-12
			):
				continue
			sweeps[(permittivity, thickness)].append((frequency, s21_db))

	for samples in sweeps.values():
		samples.sort(key=lambda sample: sample[0])
	return dict(sweeps)


def find_local_maxima(
	samples: list[tuple[float, float]],
) -> list[tuple[float, float]]:
	"""Return interior samples higher than their immediate frequency neighbors."""
	return [
		samples[index]
		for index in range(1, len(samples) - 1)
		if samples[index][1] > samples[index - 1][1]
		and samples[index][1] > samples[index + 1][1]
	]


def plot_csv(
	filename: Path,
	thickness_filter: float | None = None,
	show_other_maxima: bool = True,
	constant_permittivity: float | None = None,
) -> None:
	sweeps = read_sweeps(filename, thickness_filter, constant_permittivity)
	if not sweeps:
		raise ValueError(f"No sweeps found in {filename}")

	permittivities = sorted({permittivity for permittivity, _ in sweeps})
	thicknesses = sorted({thickness for _, thickness in sweeps})
	line_styles = [
		"-",
		"--",
		"-.",
		":",
		(0, (5, 1)),
		(0, (3, 1, 1, 1)),
		(0, (1, 1)),
	]
	markers = ["x", "o", "s", "^", "v", "D", "P"]
	thickness_styles = {
		thickness: line_styles[index % len(line_styles)]
		for index, thickness in enumerate(thicknesses)
	}
	thickness_markers = {
		thickness: markers[index % len(markers)]
		for index, thickness in enumerate(thicknesses)
	}
	if len(permittivities) <= 5:
		if len(permittivities) == 1:
			boundaries = [
				permittivities[0] - 0.5,
				permittivities[0] + 0.5,
			]
		else:
			midpoints = [
				(left + right) / 2
				for left, right in zip(permittivities, permittivities[1:])
			]
			boundaries = [
				permittivities[0] - (midpoints[0] - permittivities[0]),
				*midpoints,
				permittivities[-1] + (permittivities[-1] - midpoints[-1]),
			]
		colormap = plt.get_cmap("tab10", len(permittivities))
		normalization = BoundaryNorm(boundaries, colormap.N)
		colors = {
			permittivity: colormap(index)
			for index, permittivity in enumerate(permittivities)
		}
	else:
		colormap = plt.get_cmap("viridis")
		normalization = Normalize(min(permittivities), max(permittivities))
		colors = {
			permittivity: colormap(normalization(permittivity))
			for permittivity in permittivities
		}
	figure, (sweep_axis, peak_axis) = plt.subplots(
		2, 1, figsize=(11, 8), constrained_layout=True
	)
	peak_count = 0

	for (permittivity, thickness), samples in sorted(sweeps.items()):
		color = colors[permittivity]
		marker = thickness_markers[thickness]
		maxima = find_local_maxima(samples)
		if not maxima:
			continue
		strongest = max(maxima, key=lambda sample: sample[1])
		displayed_maxima = maxima if show_other_maxima else [strongest]
		peak_count += len(displayed_maxima)
		label = f"permittivity={permittivity:g}, thickness={thickness:g} mm"
		sweep_axis.plot(
			[freq for freq, _ in samples],
			[s21 for _, s21 in samples],
			color=color,
			alpha=0.65,
			linewidth=0.8,
			linestyle=thickness_styles[thickness],
			label=label,
		)
		if show_other_maxima:
			sweep_axis.scatter(
				[freq for freq, _ in maxima],
				[s21 for _, s21 in maxima],
				marker=marker,
				color=color,
				s=24,
				zorder=3,
			)
			peak_axis.scatter(
				[permittivity] * len(maxima),
				[freq for freq, _ in maxima],
				color=color,
				marker=marker,
				s=30,
			)
		for axis, coordinates in (
			(sweep_axis, (strongest[0], strongest[1])),
			(peak_axis, (permittivity, strongest[0])),
		):
			axis.scatter(
				[coordinates[0]],
				[coordinates[1]],
				marker="*",
				s=110,
				facecolor="gold",
				edgecolor="black",
				linewidth=0.8,
				zorder=5,
				label="Strongest local maximum" if peak_count == len(displayed_maxima) else None,
			)
		sweep_axis.annotate(
			f"{strongest[0]:.3f} GHz",
			(strongest[0], strongest[1]),
			xytext=(5, 6),
			textcoords="offset points",
			fontsize=7,
		)
		print(
			f"{label} strongest local maximum: "
			f"{strongest[0]:.6g} GHz ({strongest[1]:.3f} dB)"
		)

	sweep_axis.set(
		title=f"S21 sweeps and local maxima — {filename.name}",
		xlabel="Frequency (GHz)",
		ylabel="S21 (dB)",
	)
	sweep_axis.grid(True, alpha=0.3)
	sweep_axis.legend(loc="best")

	peak_axis.set(
		title=(
			f"{'All local maxima' if show_other_maxima else 'Strongest local maxima'} "
			f"({peak_count} shown)"
		),
		xlabel="Relative permittivity",
		ylabel="Peak frequency (GHz)",
	)
	peak_axis.grid(True, alpha=0.3)
	figure.colorbar(
		ScalarMappable(norm=normalization, cmap=colormap),
		ax=(sweep_axis, peak_axis),
		label="Relative permittivity",
	)
	plt.show()


def main() -> None:
	parser = argparse.ArgumentParser(
		description="Plot S-parameter sweeps and mark every interior local maximum."
	)
	parser.add_argument(
		"csv_file",
		nargs="?",
		type=Path,
		default=DEFAULT_INPUT_FILE,
		help=f"CSV to plot (default: {DEFAULT_INPUT_FILE})",
	)
	parser.add_argument(
		"--thickness",
		type=float,
		help="Only plot this sample thickness in millimeters",
	)
	parser.add_argument(
		"--permittivity",
		type=float,
		help=(
			"Constant relative permittivity for CSVs without a permittivity "
			"column (otherwise inferred from a filename such as S_21_er2.csv)"
		),
	)
	parser.add_argument(
		"--only-strongest-maximum",
		action="store_true",
		help="Hide other local maxima and show only the strongest local maximum per sweep",
	)
	args = parser.parse_args()
	plot_csv(
		args.csv_file,
		args.thickness,
		show_other_maxima=not args.only_strongest_maximum,
		constant_permittivity=args.permittivity,
	)


if __name__ == "__main__":
	main()
