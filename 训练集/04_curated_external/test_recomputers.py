"""Unit tests for independent FinQA/ConvFinQA and TAT-QA mathematical recomputers."""
from __future__ import annotations

import unittest

from finqa_recomputer import (
    evaluate_finqa_program,
    parse_number_token,
    verify_convfinqa_dialogue,
    verify_finqa_item,
)
from tatqa_recomputer import evaluate_tatqa_derivation, verify_tatqa_arithmetic


class TestFinQARecomputer(unittest.TestCase):
    def test_parse_number_token(self):
        self.assertAlmostEqual(parse_number_token("206588"), 206588.0)
        self.assertAlmostEqual(parse_number_token("$ 6,427"), 6427.0)
        self.assertAlmostEqual(parse_number_token("$ -70 ( 70 )"), -70.0)
        self.assertAlmostEqual(parse_number_token("22% ( 22 % )"), 0.22)
        self.assertAlmostEqual(parse_number_token("(125.5)"), -125.5)
        self.assertAlmostEqual(parse_number_token("const_100"), 100.0)
        self.assertAlmostEqual(parse_number_token("const_m1"), -1.0)
        self.assertAlmostEqual(parse_number_token("const_1000000"), 1_000_000.0)
        self.assertIsNone(parse_number_token("none"))

    def test_chained_steps_and_percentage_change(self):
        res = verify_finqa_item(
            program="subtract(206588, 181001), divide(#0, 181001)",
            expected_answer="14.1%",
            expected_exe_ans=0.14136,
        )
        self.assertTrue(res.passed, res)
        self.assertAlmostEqual(res.recomputed_value, 25587 / 181001, places=5)

    def test_greater_boolean(self):
        res = verify_finqa_item(
            program="multiply(607, 18.13), multiply(#0, const_1000), multiply(3.3, const_1000000), greater(#1, #2)",
            expected_answer="",
            expected_exe_ans="yes",
        )
        self.assertTrue(res.passed, res)
        self.assertEqual(res.recomputed_value, "yes")

        res_bad = verify_finqa_item(
            program="greater(10, 20)",
            expected_answer="yes",
            expected_exe_ans="no",
        )
        self.assertFalse(res_bad.passed)

    def test_table_aggregations(self):
        table = [
            ["", "q1", "q2", "q3", "q4"],
            ["2016", "22% ( 22 % )", "26% ( 26 % )", "26% ( 26 % )", "26% ( 26 % )"],
            ["beginning balance", "$ 96838", "$ 98966", "$ 85207", "-"],
        ]
        res_avg = verify_finqa_item(
            program="table_average(2016, none)",
            expected_answer="25%",
            expected_exe_ans=0.25,
            table=table,
        )
        self.assertTrue(res_avg.passed, res_avg)

        res_max = verify_finqa_item(
            program="table_max(beginning balance, none)",
            expected_answer="98966",
            expected_exe_ans=98966.0,
            table=table,
        )
        self.assertTrue(res_max.passed, res_max)

        res_sum = verify_finqa_item(
            program="table_sum(beginning balance, none)",
            expected_answer="281011",
            expected_exe_ans=281011.0,
            table=table,
        )
        self.assertTrue(res_sum.passed, res_sum)

    def test_broken_finqa_sample0_caught_and_rejected(self):
        # Real bug observed in FinQA train sample 0: divide(100,100)=1.0, divide(3.8,1.0)=3.8 != 380!
        res = verify_finqa_item(
            program="divide(100, 100), divide(3.8, #0)",
            expected_answer="380",
            expected_exe_ans=3.8,
        )
        self.assertFalse(res.passed)

    def test_div_by_zero_rejected(self):
        res = verify_finqa_item(
            program="divide(100, 0)",
            expected_answer="0",
            expected_exe_ans=0.0,
        )
        self.assertFalse(res.passed)
        self.assertEqual(res.match_mode, "execution_error")

    def test_convfinqa_dialogue_verification(self):
        ok, results = verify_convfinqa_dialogue(
            turn_programs=[
                "206588",
                "181001",
                "subtract(206588, 181001)",
                "subtract(206588, 181001), divide(#0, 181001)",
            ],
            exe_ans_list=[206588.0, 181001.0, 25587.0, 0.14136],
        )
        self.assertTrue(ok)
        self.assertEqual(len(results), 4)

        bad_ok, _ = verify_convfinqa_dialogue(
            turn_programs=["100", "add(100, 50)"],
            exe_ans_list=[100.0, 999.0],
        )
        self.assertFalse(bad_ok)

    def test_exp_operation(self):
        val, steps = evaluate_finqa_program("add(1, 0.05), exp(#0, const_2)")
        self.assertAlmostEqual(val, 1.1025, places=6)
        self.assertEqual(steps, 2)


class TestTatQARecomputer(unittest.TestCase):
    def test_ratio_to_percent(self):
        res = verify_tatqa_arithmetic(
            derivation="(16,284 - 6,509) / 6,509 ",
            expected_answer=150.18,
            scale="percent",
        )
        self.assertTrue(res.passed, res)
        self.assertEqual(res.match_mode, "verified_ratio_to_percent_x100")

    def test_direct_percent_points(self):
        res = verify_tatqa_arithmetic(
            derivation="(2.9+2.9)/2",
            expected_answer=2.9,
            scale="percent",
        )
        self.assertTrue(res.passed, res)
        self.assertEqual(res.match_mode, "verified_percent_points_direct")

    def test_negative_thousand_scale(self):
        res = verify_tatqa_arithmetic(
            derivation=" 11,459 - 11,486 ",
            expected_answer=-27,
            scale="thousand",
        )
        self.assertTrue(res.passed, res)

    def test_inline_mixed_units(self):
        res1 = verify_tatqa_arithmetic(
            derivation="(63.2 million - 38,931 thousand)/38,931 thousand ",
            expected_answer=62.34,
            scale="percent",
        )
        self.assertTrue(res1.passed, res1)

        res2 = verify_tatqa_arithmetic(
            derivation="(($1.3 billion +$1.0 billion +$715 million)/3)",
            expected_answer=1005,
            scale="million",
        )
        self.assertTrue(res2.passed, res2)

        res3 = verify_tatqa_arithmetic(
            derivation="1,025,659 thousand-(876.1 million)",
            expected_answer=149559,
            scale="thousand",
        )
        self.assertTrue(res3.passed, res3)

    def test_percent_literal_operands(self):
        res = verify_tatqa_arithmetic(
            derivation="15.2% - 12.1%",
            expected_answer=3.1,
            scale="percent",
        )
        self.assertTrue(res.passed, res)

    def test_wrong_answer_rejected(self):
        res = verify_tatqa_arithmetic(
            derivation="100 + 200",
            expected_answer=350,
            scale="million",
        )
        self.assertFalse(res.passed)

    def test_date_arithmetic_rejected_cleanly(self):
        res = verify_tatqa_arithmetic(
            derivation="31 January 2019 + 10 years",
            expected_answer="31 January 2029",
            scale="",
        )
        self.assertFalse(res.passed)

    def test_div_by_zero_rejected(self):
        res = verify_tatqa_arithmetic(
            derivation="100 / 0",
            expected_answer=0,
            scale="",
        )
        self.assertFalse(res.passed)

    def test_brackets_and_unicode_minus(self):
        val, _, _, _ = evaluate_tatqa_derivation("[100 − 40] / 2")
        self.assertAlmostEqual(val, 30.0)

    def test_billions_commas_and_accounting_paren_negatives(self):
        res_b = verify_tatqa_arithmetic(
            derivation="2,702,450,947-196,172,807 ",
            expected_answer=2506278140,
            scale="",
        )
        self.assertTrue(res_b.passed, res_b)

        res_acct = verify_tatqa_arithmetic(
            derivation="7,572 - (6,919) ",
            expected_answer=14491,
            scale="",
        )
        self.assertTrue(res_acct.passed, res_acct)
        self.assertIn("acct_paren_neg", res_acct.match_mode)

        res_1m = verify_tatqa_arithmetic(
            derivation="1,309*1million/261,755,983",
            expected_answer=5,
            scale="",
        )
        self.assertTrue(res_1m.passed, res_1m)

    def test_finqa_leading_dot_and_escaped_newline(self):
        res1 = verify_finqa_item(
            program="divide(4, 10)",
            expected_answer=".4",
            expected_exe_ans=0.4,
        )
        self.assertTrue(res1.passed, res1)

        res2 = verify_finqa_item(
            program="divide(8.5, 100)",
            expected_answer="8.5%\\n",
            expected_exe_ans=0.085,
        )
        self.assertTrue(res2.passed, res2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
