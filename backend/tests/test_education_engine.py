"""Exercise the public API across JSON persistence boundaries."""

import json
import unittest
from copy import deepcopy
from decimal import Decimal, ROUND_HALF_UP

from backend.education.engine import advance, catalog, start, trade


def order(asset="bond", quantity=1, side="buy"):
    return dict(assetId=asset, quantity=quantity, side=side)


def persisted(state):
    return json.loads(json.dumps(state, allow_nan=False))


def position(state, asset):
    return next(p for p in state["positions"] if p["assetId"] == asset)


def points(state, name):
    return next(i["score"] for i in state["breakdown"] if i["name"] == name)


class EducationEngineTest(unittest.TestCase):
    def check_marks(self, state):
        self.assertEqual(sum(i["max"] for i in state["breakdown"]), 100)
        self.assertTrue(all(0 <= i["score"] <= i["max"] for i in state["breakdown"]))
        self.assertAlmostEqual(sum(i["score"] for i in state["breakdown"]), state["score"])
        self.assertTrue(state["suggestions"])
        self.assertTrue(state["comment"])

    def test_start_has_distinct_roles_and_no_future_market(self):
        info = catalog()
        self.assertEqual(len({r["fixedAssets"] for r in info["roles"]}), 3)
        self.assertEqual(len({r["initialCash"] for r in info["roles"]}), 3)
        self.assertEqual(len({r["risk"] for r in info["roles"]}), 3)
        for r in info["roles"]:
            s = start(r["id"])
            self.assertEqual(s["cash"], r["initialCash"])
            self.assertEqual(s["totalValue"], s["cash"])
            self.assertEqual(s["netWorth"], s["cash"] + r["fixedAssets"])
            self.assertEqual([s[k] for k in ("revision", "score", "profit", "fees")], [0] * 4)
            self.assertTrue(all(p["quantity"] == p["change"] == 0 for p in s["positions"]))
            self.assertFalse(s["reports"])
            self.check_marks(s)
        info["assets"][0]["initialPrice"] = 0
        info["roles"][0]["initialCash"] = 0
        self.assertGreater(start("cautious")["cash"], 0)
        self.assertGreater(catalog()["assets"][0]["initialPrice"], 0)
        s = trade(start("balanced"), order("tech", 4000))
        for _ in range(catalog()["stageCount"]):
            old = json.dumps([catalog(), s], ensure_ascii=False)
            s = advance(s)
            self.assertNotIn(s["reports"][-1]["title"], old)
            self.assertNotIn(s["reports"][-1]["description"], old)

    def test_rejected_orders_are_atomic(self):
        with self.assertRaises(ValueError):
            start("missing")
        s = start("growth")
        before = deepcopy(s)
        invalid = [None, {}, order("fixedAssets"), order(""), order([]),
                   order(side="short"), order(side="sell"), order("bond", 1500)]
        invalid.extend(order(quantity=q) for q in (None, False, True, 0, -1, 1.0,
                                                   1.2, "1", 10_000_001, float("nan")))
        for o in invalid:
            with self.subTest(o=o), self.assertRaises(ValueError):
                trade(s, o)
            self.assertEqual(s, before)
        with self.assertRaises(ValueError):
            advance(s)
        self.assertEqual(s, before)

    def test_cash_fees_and_partial_sell(self):
        s = start("balanced")
        bought = trade(s, {**order("equity", 2000), "price": 1, "fee": 0, "score": 100})
        self.assertEqual(s, start("balanced"))
        self.assertEqual(bought["cash"], 199960)
        self.assertEqual(bought["profit"], -40)
        self.assertEqual(bought["revision"], 1)
        self.assertGreater(bought["score"], 0)
        self.assertNotEqual(bought["comment"], s["comment"])
        sold = trade(persisted(bought), order("equity", 1, "sell"))
        self.assertEqual(sold["cash"], 199979)
        self.assertEqual(position(sold, "equity")["quantity"], 1999)
        self.assertEqual(sold["fees"], 41)
        self.assertEqual(sold["totalValue"], 239959)
        self.assertEqual(sold["trades"][-1]["cashAfter"], sold["cash"])
        with self.assertRaises(ValueError):
            trade(sold, order("equity", 2000, "sell"))

    def test_settlement_and_half_cent_quote_and_fee(self):
        s = trade(start("cautious"), order("bond", 200))
        settled = advance(s)
        self.assertFalse(s["reports"])
        self.assertEqual(settled["profit"], 80)
        self.assertEqual(settled["reports"][0]["profit"], 80)
        self.assertEqual(settled["reports"][0]["startValue"], 200000)
        self.assertEqual(settled["reports"][0]["allocation"]["totalValue"], 199980)
        self.assertEqual(settled["reports"][0]["closing"]["totalValue"], 200080)
        self.assertEqual(position(settled, "bond")["price"], 100.5)
        # 30 × 100.50 × 0.001 = 3.015, half up to 3.02
        sold = trade(settled, order("bond", 30, "sell"))
        self.assertEqual(sold["trades"][-1]["fee"], 3.02)
        self.assertEqual(sold["profit"], 76.98)
        self.assertEqual(sold["reports"], settled["reports"])
        sold["positions"][0]["quantity"] = 0
        sold["trades"][0]["amount"] = 0
        self.assertEqual(sold["reports"], settled["reports"])

    def test_limit_never_locks_the_first_period(self):
        s = start("cautious")
        for _ in range(catalog()["maxTradesPerStage"] - 1):
            s = trade(s, order())
        with self.assertRaises(ValueError):
            advance(s)
        with self.assertRaises(ValueError):
            trade(s, order(quantity=170))
        s = trade(s, order(quantity=171))
        with self.assertRaises(ValueError):
            trade(s, order())
        s = trade(advance(s), order("bond", 200, "sell"))
        self.assertEqual(s["cashWeight"], 1)
        self.assertFalse(advance(s)["completed"])

    def test_churn_risk_and_diversification(self):
        base = start("balanced")
        tiny = trade(base, order("tech"))
        self.assertLess(tiny["score"], 1)
        self.assertEqual(trade(tiny, order("tech", 1, "sell"))["score"], 0)
        single = trade(base, order("tech", 18000))
        split = trade(trade(base, order("tech", 9000)), order("equity", 4500))
        self.assertEqual(points(single, "配置分散"), points(split, "配置分散"))
        mixed = trade(trade(trade(base, order("bond", 800)), order("equity", 3000)),
                      order("gold", 500))
        self.assertGreater(points(mixed, "配置分散"), points(single, "配置分散"))
        self.assertGreater(points(mixed, "风险匹配"), points(single, "风险匹配"))
        self.assertGreater(mixed["score"], single["score"])
        self.assertIn("量力而行", mixed["badges"])
        churn = trade(trade(mixed, order("tech", 2000)), order("tech", 2000, "sell"))
        self.assertLess(points(churn, "交易纪律"), points(mixed, "交易纪律"))
        self.assertLess(churn["score"], mixed["score"])
        self.assertGreater(churn["fees"], mixed["fees"])
        up = advance(mixed)
        self.assertGreater(points(up, "净收益额"), points(mixed, "净收益额"))
        down = advance(up)
        self.assertGreater(down["maxDrawdown"], up["maxDrawdown"])
        self.assertLess(points(down, "回撤控制"), points(up, "回撤控制"))
        self.assertLess(points(down, "净收益额"), points(up, "净收益额"))

    def test_all_roles_reconcile_across_json_round_trips(self):
        for role in catalog()["roles"]:
            s = start(role["id"])
            for asset in catalog()["assets"]:
                s = trade(persisted(s), order(asset["id"], 300))
            for stage in range(catalog()["stageCount"]):
                self.assertEqual(s["stageIndex"], stage)
                if stage % 2:
                    for asset in catalog()["assets"]:
                        s = trade(persisted(s), order(asset["id"], 97, "sell"))
                frozen = deepcopy(s)
                s = advance(persisted(s))
                report = s["reports"][-1]
                self.assertEqual(s["reports"][:-1], frozen["reports"])
                self.assertEqual(report["allocation"]["positions"], frozen["positions"])
                self.assertEqual(report["closing"]["positions"], s["positions"])
                self.assertAlmostEqual(s["cashWeight"] + sum(p["weight"] for p in s["positions"]), 1)
                self.assertAlmostEqual(s["netWorth"] - s["totalValue"], role["fixedAssets"])
                self.assertAlmostEqual(s["totalValue"] - role["initialCash"], s["profit"])
                self.assertAlmostEqual(report["startValue"] + report["profit"], s["totalValue"])
                self.assertAlmostEqual(sum(r["profit"] for r in s["reports"]), s["profit"])
                self.assertAlmostEqual(sum(r["fees"] for r in s["reports"]), s["fees"])
                self.assertEqual([o for r in s["reports"] for o in r["trades"]], s["trades"])
                self.assertEqual(s["revision"], len(s["trades"]) + stage + 1)
                self.check_marks(report)
                self.check_marks(s)
            cash = Decimal(role["initialCash"])
            for o in s["trades"]:
                gross = Decimal(str(o["price"])) * o["quantity"]
                fee = max(Decimal(1), (gross / 1000).quantize(Decimal(".01"), ROUND_HALF_UP))
                cash += (-gross if o["side"] == "buy" else gross) - fee
                self.assertEqual(Decimal(str(o["cashAfter"])), cash)
            self.assertEqual(cash, Decimal(str(s["cash"])))
            self.assertTrue(s["completed"])
            self.assertEqual(s["stageIndex"], catalog()["stageCount"] - 1)
            self.assertEqual(s, persisted(s))
            with self.assertRaises(ValueError):
                trade(s, order())
            with self.assertRaises(ValueError):
                advance(s)
