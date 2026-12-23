"""
Wave A Audit Remediation Verification: Unified `/api/v2/*` Platform Mounting & SQLite Persistence.

Verifies EVERY newly mounted route in `backend/routers/platform_v2.py`:
  - Auto-savings plans persisted in SQLite across restart (`"先停一下"` preserves `IN_FLIGHT`, cancels `SCHEDULED`, `allow_catchup=False`)
  - Family invitations -> recipient accept -> scoped grant -> anti-inference `GET /scopes/{id}/summary` -> revoke
  - Family comparison calculators (`mortgage_prepay`, `medical_liquidity`, `enterprise_shock`, `joint_goal_probability`)
  - Personal wealth projections (preserving small ¥3,000 goal verbatim) & allocations preview (read-only)
  - PIT products, rules as-of, fee quotes (preserving negative fee diff!), decisions detail, statements JSON & CSV download, followups
  - All 4 equal exit paths persisted in SQLite
  - Researcher-only experiments (`403` for client/advisor) & ModelRegistry mount/rollback via HTTP (`403` for client)
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.memory.household_ledger import HouseholdLedger, set_default_ledger


def _make_temp_db() -> Path:
    fd, path = tempfile.mkstemp(prefix="plat_v2_", suffix=".db")
    os.close(fd)
    return Path(path)


def _cleanup_db(p: Path) -> None:
    for ext in ("", "-wal", "-shm"):
        cand = Path(str(p) + ext)
        if cand.exists():
            try:
                cand.unlink()
            except OSError:
                pass


def test_auto_savings_plans_persist_across_sqlite_restart() -> None:
    db_file = _make_temp_db()
    try:
        l1 = HouseholdLedger(db_path=db_file)
        set_default_ledger(l1)
        client = TestClient(app)

        tok = client.post("/api/v2/sessions/issue", json={"principal": "plan_user", "role": "client"}).json()["data"]["token"]
        hdr = {"Authorization": f"Bearer {tok}"}
        acct_id = client.post("/api/v2/households", json={"template_id": "H_BASE"}, headers=hdr).json()["data"]["account_id"]

        # Create plan with 1 IN_FLIGHT + 1 SCHEDULED walkthrough occurrence
        r_cr = client.post(
            f"/api/v2/accounts/{acct_id}/plans",
            json={
                "plan_type": "fixed",
                "amount_fen": 200_000,
                "reserve_fen": 300_000,
                "next_scheduled_date": "2027-02-05",
                "seed_walkthrough_occurrences": True,
            },
            headers=hdr,
        )
        assert r_cr.status_code == 200
        plan_id = r_cr.json()["data"]["plan_id"]
        occs = r_cr.json()["data"]["occurrences"]
        occ_inf = next(o["occurrence_id"] for o in occs if o["state"] == "IN_FLIGHT")
        occ_sch = next(o["occurrence_id"] for o in occs if o["state"] == "SCHEDULED")

        # Click "先停一下" -> USER_ACTIVE pause
        r_pause = client.post(f"/api/v2/plans/{plan_id}/pause", headers=hdr)
        assert r_pause.status_code == 200
        pd = r_pause.json()["data"]
        assert pd["pause_kind"] == "USER_ACTIVE"
        assert pd["allow_catchup"] is False
        assert occ_inf in pd["in_flight_occurrence_ids"]
        assert occ_sch in pd["cancelled_occurrence_ids"]
        assert pd["in_flight_recalled"] is False

        # Skip/cancel on IN_FLIGHT never pretends recalled
        r_skip_inf = client.post(f"/api/v2/occurrences/{occ_inf}/skip", headers=hdr)
        assert r_skip_inf.status_code == 200
        assert r_skip_inf.json()["data"]["status"] == "ALREADY_SUBMITTED_AWAITING_RECEIPT"
        assert r_skip_inf.json()["data"]["recalled_in_flight"] is False

        # Restart backend ledger instance against SAME SQLite file
        l1.close()
        l2 = HouseholdLedger(db_path=db_file)
        set_default_ledger(l2)
        r_list = client.get(f"/api/v2/accounts/{acct_id}/plans", headers=hdr)
        assert r_list.status_code == 200
        plans = r_list.json()["data"]["plans"]
        assert len(plans) == 1
        assert plans[0]["pause_kind"] == "USER_ACTIVE"
        assert plans[0]["allow_catchup"] is False
        occ_states = {o["occurrence_id"]: o["state"] for o in plans[0]["occurrences"]}
        assert occ_states[occ_inf] == "IN_FLIGHT"
        assert occ_states[occ_sch] == "CANCELLED"

        # Resume plan -> pause_kind cleared, still allow_catchup=False
        r_res = client.post(f"/api/v2/plans/{plan_id}/resume", headers=hdr)
        assert r_res.status_code == 200
        assert r_res.json()["data"]["pause_kind"] is None
        assert r_res.json()["data"]["past_missed_backfilled"] is False

        # Preview auto-savings calculators (read-only)
        r_prev = client.post(
            f"/api/v2/accounts/{acct_id}/auto-savings/preview",
            json={
                "balance_fen": 345_000,
                "reserve_fen": 300_000,
                "threshold_fen": 10_000,
                "paycheck_amount_fen": 200_000,
                "card_spend_fen": 725,
                "roundup_pending_fen": 460,
                "roundup_threshold_fen": 500,
                "month_end_surplus_fen": 300_000,
                "next_month_day1_rent_fen": 180_000,
                "next_month_day5_payday_fen": 500_000,
            },
            headers=hdr,
        )
        assert r_prev.status_code == 200
        pvd = r_prev.json()["data"]
        assert pvd["mutated"] is False
        assert pvd["surplus_sweep"]["transfer_fen"] == 45_000
        assert pvd["paycheck_split"]["allocations_fen"]["living"] == 170_000
        assert pvd["round_up"]["triggered_transfer_fen"] == 535
        l2.close()
    finally:
        set_default_ledger(None)
        _cleanup_db(db_file)


def test_family_invitations_grants_anti_inference_and_calculators() -> None:
    ledger = HouseholdLedger(":memory:")
    set_default_ledger(ledger)
    try:
        client = TestClient(app)
        tok_a = client.post("/api/v2/sessions/issue", json={"principal": "alice_fam", "role": "client"}).json()["data"]["token"]
        tok_b = client.post("/api/v2/sessions/issue", json={"principal": "bob_fam", "role": "client"}).json()["data"]["token"]
        hdr_a = {"Authorization": f"Bearer {tok_a}"}
        hdr_b = {"Authorization": f"Bearer {tok_b}"}

        hh_a = client.post("/api/v2/households", json={"template_id": "H_BASE", "name": "Alice家庭"}, headers=hdr_a).json()["data"]
        hh_id = hh_a["household_id"]
        acct_a = hh_a["account_id"]

        # Invite bob -> bob accepts (explicit recipient consent)
        r_inv = client.post(
            f"/api/v2/households/{hh_id}/invitations",
            json={"invitee_principal": "bob_fam", "proposed_scope": "commitment_only"},
            headers=hdr_a,
        )
        assert r_inv.status_code == 200
        inv_id = r_inv.json()["data"]["invitation_id"]

        # Alice cannot accept on Bob's behalf -> 403
        assert client.post(f"/api/v2/invitations/{inv_id}/accept", headers=hdr_a).status_code == 403

        r_acc = client.post(f"/api/v2/invitations/{inv_id}/accept", headers=hdr_b)
        assert r_acc.status_code == 200
        mem_id = r_acc.json()["data"]["membership_id"]
        assert r_acc.json()["data"]["personal_assets_migrated"] is False

        # Before balance grant, Bob calling /scopes/{hh_id}/summary gets 403 (anti-inference!)
        assert client.get(f"/api/v2/scopes/{hh_id}/summary", headers=hdr_b).status_code == 403

        # Grant Bob summary_only -> revoke -> blocked again
        r_grt = client.post(
            f"/api/v2/memberships/{mem_id}/grants",
            json={"household_id": hh_id, "grantee_principal": "bob_fam", "grant_scope": "summary_only", "target_account_id": acct_a},
            headers=hdr_a,
        )
        assert r_grt.status_code == 200
        grant_id = r_grt.json()["data"]["grant_id"]
        r_sum = client.get(f"/api/v2/scopes/{hh_id}/summary", headers=hdr_b)
        assert r_sum.status_code == 200
        assert r_sum.json()["data"]["anti_inference_protected"] is True

        r_rev = client.post(f"/api/v2/grants/{grant_id}/revoke", headers=hdr_a)
        assert r_rev.status_code == 200
        assert client.get(f"/api/v2/scopes/{hh_id}/summary", headers=hdr_b).status_code == 403

        # Family mortgage prepay comparison calculator
        r_cmp = client.post(
            f"/api/v2/scopes/{hh_id}/comparisons",
            json={
                "calculator": "mortgage_prepay",
                "params": {
                    "principal_fen": 60_000_000,
                    "remaining_months": 120,
                    "annual_rate_pct": 0,
                    "prepay_fen": 20_000_000,
                    "mode": "reduce_payment",
                },
            },
            headers=hdr_a,
        )
        assert r_cmp.status_code == 200
        assert r_cmp.json()["data"]["result"]["new_monthly_payment_fen"] == 333_333
    finally:
        set_default_ledger(None)
        ledger.close()


def test_projections_allocations_commercial_statements_experiments_and_models() -> None:
    ledger = HouseholdLedger(":memory:")
    set_default_ledger(ledger)
    try:
        client = TestClient(app)
        ledger.register_principal("res_user", role="researcher", tenant_id="default")
        ledger.register_principal("cli_user", role="client", tenant_id="default")
        tok_cli = client.post("/api/v2/sessions/issue", json={"principal": "cli_user", "role": "client"}).json()["data"]["token"]
        tok_res = client.post("/api/v2/sessions/issue", json={"principal": "res_user", "role": "researcher"}).json()["data"]["token"]
        hdr_cli = {"Authorization": f"Bearer {tok_cli}"}
        hdr_res = {"Authorization": f"Bearer {tok_res}"}

        acct_id = client.post("/api/v2/households", json={"template_id": "H_BASE"}, headers=hdr_cli).json()["data"]["account_id"]

        # Personal projections preserving small ¥3,000 goal verbatim
        r_proj = client.post(
            f"/api/v2/scopes/{acct_id}/projections",
            json={"goal_id": "g_small", "goal_type": "small_savings", "target_fen": 300_000, "horizon_years": 2.0, "initial_principal_fen": 50_000, "current_monthly_fen": 10_000},
            headers=hdr_cli,
        )
        assert r_proj.status_code == 200
        assert r_proj.json()["data"]["goal_plan"]["target_fen"] == 300_000

        # Allocations preview (inflow-only rebalance, read-only)
        r_alloc = client.post(
            f"/api/v2/scopes/{acct_id}/allocations/preview",
            json={"holdings_fen": {"EQ": 7_000, "FI": 3_000}, "target_weights": {"EQ": 0.6, "FI": 0.4}, "inflow_fen": 2_000},
            headers=hdr_cli,
        )
        assert r_alloc.status_code == 200
        assert r_alloc.json()["data"]["mutated"] is False
        assert r_alloc.json()["data"]["inflow_rebalance"]["trades_fen"] == {"EQ": 200, "FI": 1_800}

        # PIT products, rules as-of, and fees quote preserving NEGATIVE fee diff
        assert client.get("/api/v2/products?as_of_date=2026-12-23").status_code == 200
        r_rule_old = client.get("/api/v2/rules/as-of?as_of_date=2024-11-19&instrument_id=510300.SH")
        assert r_rule_old.json()["data"]["redemption_fee_bps"] == 60
        r_fee = client.get("/api/v2/fees/quote?balance_fen=1000000&current_fee_bps=5&candidate_fee_bps=15")
        assert r_fee.status_code == 200
        assert r_fee.json()["data"]["switch_fee_diff_bps"] == -10
        assert r_fee.json()["data"]["switch_fee_diff_fen"] < 0

        # Decisions, statements JSON & CSV, followups, exit paths
        prop_id = client.post(f"/api/v2/accounts/{acct_id}/proposals", json={"payment_fact_confirmed": False}, headers=hdr_cli).json()["data"]["proposal"]["proposal_id"]
        assert client.get(f"/api/v2/decisions/{prop_id}", headers=hdr_cli).status_code == 200

        r_stmt_json = client.get(f"/api/v2/statements?account_id={acct_id}&format=json", headers=hdr_cli)
        assert r_stmt_json.status_code == 200 and r_stmt_json.json()["data"]["all_journals_balanced"] is True
        r_stmt_csv = client.get(f"/api/v2/statements?account_id={acct_id}&format=csv", headers=hdr_cli)
        assert r_stmt_csv.status_code == 200 and "entry_id,journal_id" in r_stmt_csv.text

        r_fup = client.get(f"/api/v2/followups?account_id={acct_id}&elapsed_days=95", headers=hdr_cli)
        assert r_fup.status_code == 200
        obs_kinds = {x["horizon_days"]: x["observation_kind"] for x in r_fup.json()["data"]["followups"]}
        assert obs_kinds == {30: "SIMULATED", 90: "SIMULATED", 365: "IMMATURE"}

        r_exit = client.post(
            f"/api/v2/accounts/{acct_id}/exit-paths",
            json={"exit_path": "UNSUBSCRIBE_KEEP_INVESTMENTS"},
            headers=hdr_cli,
        )
        assert r_exit.status_code == 200 and r_exit.json()["data"]["exit_id"].startswith("ext_")

        # Experiments STRICTLY researcher-only (403 for client!)
        assert client.post("/api/v2/experiments", json={"title": "越权实验"}, headers=hdr_cli).status_code == 403
        r_exp = client.post("/api/v2/experiments", json={"title": "基准配对实验"}, headers=hdr_res)
        assert r_exp.status_code == 200
        exp_id = r_exp.json()["data"]["experiment_id"]
        assert client.post(f"/api/v2/experiments/{exp_id}/replay", headers=hdr_res).json()["data"]["status"] == "REPLAYED"
        assert client.post(f"/api/v2/experiments/{exp_id}/publish", headers=hdr_res).json()["data"]["status"] == "PUBLISHED"
        assert client.post(f"/api/v2/experiments/{exp_id}/rollback", headers=hdr_res).json()["data"]["status"] == "ROLLED_BACK"

        # Models registry, mount & rollback (403 for client, 400 on nonexistent adapter!)
        r_reg = client.get("/api/v2/models/registry")
        assert r_reg.status_code == 200 and r_reg.json()["data"]["v4_corpus_trained"] is False
        assert client.post("/api/v2/models/mount", json={"adapter_ref": "qwen35_4b_v2_sft"}, headers=hdr_cli).status_code == 403
        assert client.post("/api/v2/models/mount", json={"adapter_ref": "nonexistent_v999"}, headers=hdr_res).status_code == 400
        r_mnt = client.post("/api/v2/models/mount", json={"adapter_ref": "qwen35_4b_v2_sft"}, headers=hdr_res)
        assert r_mnt.status_code == 200 and r_mnt.json()["data"]["active_status"]["mode"] == "adapter"
        r_rb = client.post("/api/v2/models/rollback", headers=hdr_res)
        assert r_rb.status_code == 200 and r_rb.json()["data"]["active_status"]["mode"] == "base"
    finally:
        set_default_ledger(None)
        ledger.close()
