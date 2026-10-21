import math
import tempfile
import unittest
from pathlib import Path

import erloss_calc
import lookup_table


class LookupTableTests(unittest.TestCase):
	def test_branch_selection_follows_nearest_previous_resonance(self):
		sweeps = {
			(1.0, 0.05): [(9.0, -30.0), (9.5, -10.0), (10.0, -30.0)],
			(2.0, 0.05): [
				(9.0, -30.0),
				(9.2, -30.0),
				(9.4, -10.0),
				(9.6, -30.0),
				(9.8, -30.0),
				(10.0, -1.0),
				(10.2, -30.0),
			],
			(3.0, 0.05): [
				(9.0, -30.0),
				(9.2, -10.0),
				(9.4, -30.0),
			],
		}

		rows = lookup_table.build_lookup_table(sweeps)

		self.assertEqual(rows[1]["resonance_frequency_ghz"], 9.4)
		self.assertAlmostEqual(
			rows[1]["k_epsilon_per_mm"],
			(9.5 - 9.4) / (0.05 * 9.5),
		)
		self.assertGreater(
			rows[1]["sample_energy_filling_factor_estimate"], 0
		)

	def test_empty_reference_is_required_for_each_thickness(self):
		with self.assertRaisesRegex(ValueError, "er=1 reference"):
			lookup_table.build_lookup_table(
				{(2.0, 0.05): [(9.0, 0.0), (9.5, 1.0), (10.0, 0.0)]}
			)

	def test_local_peak_frequency_is_refined_between_samples(self):
		peaks = lookup_table._local_maxima(
			[(0.0, 0.0), (1.0, 3.0), (2.0, 2.0)]
		)
		self.assertAlmostEqual(peaks[0].frequency_ghz, 1.25)
		self.assertAlmostEqual(peaks[0].s21_db, 3.125)


class PermittivityCalculationTests(unittest.TestCase):
	def test_iterative_solver_returns_known_permittivity(self):
		curve = [(1.1, 9.99, 0.5, 0.04), (5.0, 9.0, 0.5, 0.04)]
		epsilon, k_epsilon = erloss_calc.solve_permittivity(
			frequency_difference_hz=0.35e9,
			empty_frequency_hz=10e9,
			sample_thickness_mm=0.05,
			curve=curve,
			initial_guess=2.4,
		)
		self.assertAlmostEqual(epsilon, 2.4, places=8)
		self.assertEqual(k_epsilon, 0.5)

	def test_loss_tangent_uses_inverse_q_difference_and_p_es(self):
		tan_delta = erloss_calc.estimate_loss_tangent(1000, 900, 0.01)
		self.assertAlmostEqual(tan_delta, (1 / 900 - 1 / 1000) / 0.01)

	def test_resonance_q_uses_peak_near_expected_frequency(self):
		frequency = [
			(9.995 + index * 0.0001) * 1e9
			for index in range(101)
		]
		s21 = [
			complex(
				1.0
				/ math.sqrt(
					1.0 + ((value / 1e9 - 10.0) / 0.001) ** 2
				)
			)
			for value in frequency
		]
		# Include a secondary mode below the selected peak's half-power level.
		s21[10] = 0.7 + 0j

		resonance_hz, q_factor = erloss_calc.resonance_q(
			frequency, s21, expected_frequency_hz=10.0e9
		)

		self.assertAlmostEqual(resonance_hz, 10.0e9)
		self.assertAlmostEqual(q_factor, 5000, delta=300)

	def test_touchstone_reader_supports_ri_format(self):
		content = """# MHz S RI R 50
1 0 0 0.5 0.25 0 0 0 0
2 0 0 0.25 0.5 0 0 0 0
3 0 0 0.125 0.25 0 0 0 0
"""
		with tempfile.TemporaryDirectory() as directory:
			filename = Path(directory) / "sample.s2p"
			filename.write_text(content, encoding="utf-8")
			frequency, s21 = erloss_calc.read_touchstone_s21(filename)

		self.assertEqual(frequency, [1e6, 2e6, 3e6])
		self.assertEqual(s21[0], complex(0.5, 0.25))


if __name__ == "__main__":
	unittest.main()
