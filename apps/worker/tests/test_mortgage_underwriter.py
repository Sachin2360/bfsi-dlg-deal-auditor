import asyncio
import json
from datetime import timedelta

import pytest
from mistralai.workflows.testing import create_test_worker
from worker.workflows import mortgage_underwriter as mod
from worker.workflows.mortgage_underwriter import (
    HOLD_OCR_HITL,
    HOLD_RERA_LAPSED,
    HOLD_SUBVENTION_BAN,
    REROUTE_CRE,
    SANCTION,
    SMART_COUNTER_OFFER,
    RetailMortgageUnderwriterWorkflow,
    _check_hard_holds,
    _compute_eligibility,
    _decide,
    _floor_to,
    _foir_cap_loan,
    _max_foir_for_cibil,
    _scrub_pii,
    _unwrap_tool_result,
)

WORKFLOW_EXECUTION_TIMEOUT = timedelta(seconds=10)

RECORD_8841 = {
    "app_id": "HL-2026-8841",
    "applicant_name": "Rohan Sharma",
    "pan_masked": "ABXXXXX41K",
    "aadhaar_masked": "[Aadhaar Redacted]",
    "net_monthly_salary_inr": 240000,
    "co_applicant_name": None,
    "co_applicant_salary_inr": 0,
    "requested_loan_inr": 13000000,
    "tenure_months": 240,
    "annual_roi_pct": 8.5,
    "existing_residential_units": 0,
    "rera_id": "UPRERAPRJ441902",
    "application_status": "PENDING_UNDERWRITING",
    "cibil_score": 782,
    "bureau_reported_emi_inr": 0,
    "bank_recurring_emi_est_inr": 42000,
    "project_name": "Sector 150 Greens Residency",
    "rera_status": "ACTIVE_COMPLIANT",
    "slab_id": "SLAB-ABOVE-75L-PRIME-750",
    "max_ltv_pct": 75.0,
    "max_foir_pct": 50.0,
    "eligible_collateral_est_inr": 15200000,
}

RECORD_8879 = {
    "app_id": "HL-2026-8879",
    "applicant_name": "Kartikeya Sharma",
    "pan_masked": "KAXXXXX30K",
    "aadhaar_masked": "[Aadhaar Redacted]",
    "net_monthly_salary_inr": 320000,
    "co_applicant_name": "Earning Spouse",
    "co_applicant_salary_inr": 120000,
    "requested_loan_inr": 15500000,
    "tenure_months": 240,
    "annual_roi_pct": 8.5,
    "existing_residential_units": 0,
    "rera_id": "UPRERAPRJ550404",
    "cibil_score": 780,
    "bureau_reported_emi_inr": 0,
    "bank_recurring_emi_est_inr": 35000,
    "project_name": "Kalpataru Vista",
    "rera_status": "ACTIVE_COMPLIANT",
    "slab_id": "SLAB-ABOVE-75L-PRIME-750",
    "max_ltv_pct": 75.0,
    "max_foir_pct": 50.0,
    "eligible_collateral_est_inr": 18290000,
}

CASE_CHUNKS_8841 = [
    {
        "source_id": "HL-2026-8841_valuer_scan",
        "content": "[REG_STATUS=ACTIVE] [APP_ID=HL-2026-8841] [OCR_CONF=0.95] FMV INR 15,200,000",
    },
    {
        "source_id": "HL-2026-8841_builder_cost_sheet",
        "content": "[REG_STATUS=ACTIVE] Payment / Disbursal Schedule: CONSTRUCTION-LINKED PLAN (CLP - RERA COMPLIANT)",
    },
]

POLICY_CHUNKS = [
    {"source_id": "RBI-2026-P111", "content": "[REG_STATUS=ACTIVE] Para 111 LTV slabs"},
    {
        "source_id": "RBI-2026-P114",
        "content": "[REG_STATUS=ACTIVE] Paras 114-116 subvention ban",
    },
    {
        "source_id": "SOP-MORT-C4-1",
        "content": "[REG_STATUS=ACTIVE] Clause 4.1 MAX EMI FOIR",
    },
    {
        "source_id": "SOP-MORT-C4-3",
        "content": "[REG_STATUS=ACTIVE] Clause 4.3 counter offer FLOOR 50000",
    },
    {
        "source_id": "NT168E73C887EB7C4C69A01A0F2FB458C9AB",
        "content": "[REG_STATUS=WITHDRAWN] repealed April 2025 circular must be ignored",
    },
]


def test_scrub_pii_masks_aadhaar_and_pan() -> None:
    text = "Aadhaar 123456789012 PAN ABCDE1234F ref 9876"
    scrubbed = _scrub_pii(text)
    assert "123456789012" not in scrubbed
    assert "ABCDE1234F" not in scrubbed
    assert "[Aadhaar Redacted]" in scrubbed
    assert "PAN Redacted" in scrubbed
    assert "9876" in scrubbed


def test_floor_to_rounds_down_to_50000() -> None:
    assert _floor_to(8988005, 50000) == 8950000
    assert _floor_to(13717500, 50000) == 13700000
    assert _floor_to(50000, 50000) == 50000
    assert _floor_to(49999, 50000) == 0


def test_max_foir_bands() -> None:
    assert _max_foir_for_cibil(800) == 55.0
    assert _max_foir_for_cibil(750) == 50.0
    assert _max_foir_for_cibil(749) == 50.0


def test_effective_emi_uses_max_of_bureau_and_bank() -> None:
    metrics = _compute_eligibility(RECORD_8841)
    assert metrics.bureau_emi_inr == 0
    assert metrics.bank_emi_inr == 42000
    assert metrics.effective_existing_emi_inr == 42000


def test_eligibility_8841_foir_binding_counter_offer() -> None:
    metrics = _compute_eligibility(RECORD_8841)
    assert metrics.ltv_cap_loan_inr == 11400000
    assert metrics.foir_cap_loan_inr == 8988005
    assert metrics.max_compliant_loan_inr == 8950000
    assert metrics.binding_constraint == "FOIR_CAP"
    assert metrics.requested_ltv_pct == pytest.approx(85.53, abs=0.01)
    assert metrics.requested_foir_pct > 50.0
    decision, amount = _decide(RECORD_8841, [], metrics)
    assert decision == SMART_COUNTER_OFFER
    assert amount == 8950000


def test_eligibility_8879_ltv_binding_counter_offer() -> None:
    metrics = _compute_eligibility(RECORD_8879)
    assert metrics.effective_monthly_income_inr == 440000
    assert metrics.ltv_cap_loan_inr == 13717500
    assert metrics.binding_constraint == "LTV_CAP"
    assert metrics.max_compliant_loan_inr == 13700000
    decision, amount = _decide(RECORD_8879, [], metrics)
    assert decision == SMART_COUNTER_OFFER
    assert amount == 13700000


def test_sanction_when_within_caps() -> None:
    record = dict(RECORD_8841, requested_loan_inr=8000000)
    metrics = _compute_eligibility(record)
    assert metrics.requested_ltv_pct <= metrics.max_ltv_pct
    assert metrics.requested_foir_pct <= metrics.max_foir_pct
    decision, amount = _decide(record, [], metrics)
    assert decision == SANCTION
    assert amount == 8000000


def test_hard_hold_rera_lapsed() -> None:
    record = dict(RECORD_8841, rera_status="LAPSED_NOTICE")
    holds = _check_hard_holds(record, CASE_CHUNKS_8841)
    assert any(h.code == HOLD_RERA_LAPSED for h in holds)


def test_hard_hold_multi_unit_cre_reroute() -> None:
    record = dict(RECORD_8841, existing_residential_units=2)
    holds = _check_hard_holds(record, CASE_CHUNKS_8841)
    assert any(h.code == REROUTE_CRE for h in holds)


def test_hard_hold_low_ocr_confidence() -> None:
    chunks = [
        {
            "source_id": "HL-2026-8841_valuer_scan",
            "content": "[REG_STATUS=ACTIVE] [APP_ID=HL-2026-8841] [OCR_CONF=0.71] wet stamp ink smudge over FMV digits",
        }
    ]
    holds = _check_hard_holds(RECORD_8841, chunks)
    assert any(h.code == HOLD_OCR_HITL for h in holds)


def test_hard_hold_subvention_ban() -> None:
    chunks = [
        {
            "source_id": "HL-2026-8841_builder_cost_sheet",
            "content": "[REG_STATUS=ACTIVE] [APP_ID=HL-2026-8841] 80:20 DEVELOPER SUBVENTION PLAN - 80% UPFRONT LUMP-SUM DISBURSAL",
        }
    ]
    holds = _check_hard_holds(RECORD_8841, chunks)
    assert any(h.code == HOLD_SUBVENTION_BAN for h in holds)


def test_foreign_app_chunks_do_not_trigger_holds() -> None:
    chunks = [
        {
            "source_id": "HL-2026-8844_builder_cost_sheet",
            "content": "[REG_STATUS=ACTIVE] [APP_ID=HL-2026-8844] 80:20 DEVELOPER SUBVENTION PLAN",
        },
        {
            "source_id": "HL-2026-8846_valuer_scan",
            "content": "[REG_STATUS=ACTIVE] [APP_ID=HL-2026-8846] [OCR_CONF=0.71] ink smudge",
        },
    ]
    assert _check_hard_holds(RECORD_8841, chunks) == []
    own = [
        {
            "source_id": "HL-2026-8841_valuer_scan",
            "content": "[REG_STATUS=ACTIVE] [OCR_CONF=0.95] FMV INR 15,200,000",
        }
    ]
    assert _check_hard_holds(RECORD_8841, own) == []


def test_withdrawn_regulatory_chunk_ignored() -> None:
    active = mod._active_chunks(POLICY_CHUNKS)
    assert all("WITHDRAWN" not in c["content"] for c in active)
    assert len(active) == 4


def test_foir_cap_loan_zero_when_no_headroom() -> None:
    assert _foir_cap_loan(100000, 60000, 50.0, 8.5, 240) == 0


def test_unwrap_tool_result_handles_connector_gateway_shapes() -> None:
    assert _unwrap_tool_result({"result": {"a": 1}}) == {"a": 1}
    assert _unwrap_tool_result({"structuredContent": {"result": [1, 2]}}) == [1, 2]
    mcp_text = (
        '{"content": [{"type": "text", "text": "{\\"result\\": {\\"app_id\\": \\"HL-2026-8841\\"}}"}],'
        ' "structuredContent": {"result": {"app_id": "HL-2026-8841"}}}'
    )
    assert _unwrap_tool_result(json.loads(mcp_text)) == {"app_id": "HL-2026-8841"}
    text_only = {
        "content": [{"type": "text", "text": json.dumps({"result": [1, 2, 3]})}]
    }
    assert _unwrap_tool_result(text_only) == [1, 2, 3]
    assert _unwrap_tool_result({"other": 1}) == {"other": 1}


async def _run_workflow(
    temporal_env, monkeypatch, input_data: dict, record: dict, commits: list
) -> dict:
    import mistralai.workflows as workflows

    @workflows.activity(name="fetch_loan_record")
    async def fake_fetch_loan_record(app_id: str) -> dict:
        return record

    @workflows.activity(name="fetch_policy_chunks")
    async def fake_fetch_policy_chunks() -> list:
        return POLICY_CHUNKS

    @workflows.activity(name="fetch_case_chunks")
    async def fake_fetch_case_chunks(app_id: str) -> list:
        return CASE_CHUNKS_8841

    @workflows.activity(name="run_counter_offer_scenario")
    async def fake_run_scenario(
        app_id: str,
        label: str,
        co_sal: int,
        foreclose: int,
        roi: float | None,
        tenure: int | None,
    ) -> mod.ScenarioOption:
        return mod.ScenarioOption(
            label=label,
            simulation={
                "simulation_results": {
                    "recommended_loan_inr": 8950000
                    if label.startswith("Baseline")
                    else 11400000,
                    "resulting_ltv_pct": 58.88,
                    "resulting_foir_pct": 49.86,
                    "binding_constraint": "FOIR_CAP",
                }
            },
        )

    @workflows.activity(name="commit_decision")
    async def fake_commit(
        app_id: str,
        decision_type: str,
        amount_inr: int,
        ltv_pct: float,
        foir_pct: float,
    ) -> dict:
        commits.append((app_id, decision_type, amount_inr, ltv_pct, foir_pct))
        return {"audit_row": "ok"}

    monkeypatch.setattr(mod, "fetch_loan_record", fake_fetch_loan_record)
    monkeypatch.setattr(mod, "fetch_policy_chunks", fake_fetch_policy_chunks)
    monkeypatch.setattr(mod, "fetch_case_chunks", fake_fetch_case_chunks)
    monkeypatch.setattr(mod, "run_counter_offer_scenario", fake_run_scenario)
    monkeypatch.setattr(mod, "commit_decision", fake_commit)

    async with create_test_worker(
        temporal_env,
        workflows=[RetailMortgageUnderwriterWorkflow],
        activities=[
            fake_fetch_loan_record,
            fake_fetch_policy_chunks,
            fake_fetch_case_chunks,
            mod.evaluate_underwriting,
            fake_run_scenario,
            fake_commit,
        ],
    ):
        handle = await temporal_env.client.start_workflow(
            "retail-mortgage-underwriter",
            input_data,
            id=f"test-underwriter-{input_data['app_id']}-{input_data.get('commit_confirmed', False)}",
            task_queue="test-task-queue",
            execution_timeout=WORKFLOW_EXECUTION_TIMEOUT,
        )
        result = await asyncio.wait_for(handle.result(), timeout=15)
    return result["structuredContent"]


async def test_workflow_counter_offer_without_confirmation_does_not_commit(
    temporal_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    commits: list = []
    structured = await _run_workflow(
        temporal_env, monkeypatch, {"app_id": "HL-2026-8841"}, RECORD_8841, commits
    )
    assert structured["decision_type"] == SMART_COUNTER_OFFER
    assert structured["recommended_amount_inr"] == 8950000
    assert structured["commit"]["committed"] is False
    assert structured["commit"]["gate_status"] == "AWAITING_CONFIRMATION"
    assert commits == []
    assert structured["aadhaar_masked"] == "[Aadhaar Redacted]"
    assert structured["pan_masked"] == "ABXXXXX41K"
    assert any(c.startswith("RBI-2026") for c in structured["policy_citations"])
    assert structured["scenarios"]


async def test_workflow_commits_only_on_exact_confirmation(
    temporal_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    commits: list = []
    structured = await _run_workflow(
        temporal_env,
        monkeypatch,
        {
            "app_id": "HL-2026-8841",
            "commit_confirmed": True,
            "confirmed_decision_type": SMART_COUNTER_OFFER,
            "confirmed_amount_inr": 8950000,
        },
        RECORD_8841,
        commits,
    )
    assert structured["commit"]["committed"] is True
    assert structured["commit"]["gate_status"] == "COMMITTED"
    assert len(commits) == 1
    app_id, decision_type, amount_inr, ltv_pct, foir_pct = commits[0]
    assert (app_id, decision_type, amount_inr) == (
        "HL-2026-8841",
        SMART_COUNTER_OFFER,
        8950000,
    )
    assert structured["commit"]["ltv_pct"] == round(ltv_pct, 2)
    assert structured["commit"]["foir_pct"] == round(foir_pct, 2)


async def test_workflow_blocks_commit_on_amount_mismatch(
    temporal_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    commits: list = []
    structured = await _run_workflow(
        temporal_env,
        monkeypatch,
        {
            "app_id": "HL-2026-8841",
            "commit_confirmed": True,
            "confirmed_decision_type": SMART_COUNTER_OFFER,
            "confirmed_amount_inr": 9000000,
        },
        RECORD_8841,
        commits,
    )
    assert structured["commit"]["committed"] is False
    assert structured["commit"]["gate_status"] == "BLOCKED_MISMATCH"
    assert commits == []


async def test_workflow_hard_hold_blocks_counter_offer_and_commit(
    temporal_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    commits: list = []
    record = dict(RECORD_8841, rera_status="LAPSED_NOTICE")
    structured = await _run_workflow(
        temporal_env,
        monkeypatch,
        {
            "app_id": "HL-2026-8841",
            "commit_confirmed": True,
            "confirmed_decision_type": HOLD_RERA_LAPSED,
            "confirmed_amount_inr": 0,
        },
        record,
        commits,
    )
    assert structured["decision_type"] == HOLD_RERA_LAPSED
    assert structured["commit"]["committed"] is False
    assert commits == []
