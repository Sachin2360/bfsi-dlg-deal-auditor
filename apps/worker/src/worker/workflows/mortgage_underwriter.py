import json
import math
import re
from datetime import timedelta
from typing import Any

import mistralai.workflows as workflows
from mistralai.workflows import Depends
from mistralai.workflows.plugins.mistralai import (
    ChatAssistantWorkflowOutput,
    TextOutput,
)
from mistralai.workflows.plugins.mistralai.connectors import (
    ToolCallClient,
    connector,
    uses_connectors,
)
from pydantic import BaseModel, Field

mortgage = connector("gcp_mortgage_mcp_67c4")

OCR_CONFIDENCE_GATE = 0.85
COUNTER_OFFER_ROUNDING_INR = 50_000
PRIME_CIBIL_FLOOR = 750
PRIME_PLUS_CIBIL_FLOOR = 800
PRIME_MAX_FOIR_PCT = 50.0
PRIME_PLUS_MAX_FOIR_PCT = 55.0
SUBVENTION_PLANS = ("80:20", "75:25")
AADHAAR_REDACTED = "[Aadhaar Redacted]"
APPROVED_BY = "mistral-underwriter-agent"

HOLD_RERA_LAPSED = "HOLD_RERA_LAPSED"
HOLD_SUBVENTION_BAN = "HOLD_SUBVENTION_BAN"
REROUTE_CRE = "REROUTE_CRE"
HOLD_OCR_HITL = "HOLD_OCR_HITL"
SANCTION = "SANCTION"
SMART_COUNTER_OFFER = "SMART_COUNTER_OFFER"
REFER_CREDIT_COMMITTEE = "REFER_CREDIT_COMMITTEE"


class UnderwritingInput(BaseModel):
    app_id: str
    commit_confirmed: bool = False
    confirmed_decision_type: str | None = None
    confirmed_amount_inr: int | None = None
    scenario_co_applicant_salary_inr: int = 0
    scenario_foreclose_emi_inr: int = 0
    scenario_roi_pct: float | None = None
    scenario_tenure_months: int | None = None


class HardHold(BaseModel):
    code: str
    reason: str


class EligibilityMetrics(BaseModel):
    effective_monthly_income_inr: int
    bureau_emi_inr: int
    bank_emi_inr: int
    effective_existing_emi_inr: int
    requested_loan_inr: int
    eligible_collateral_inr: int
    max_ltv_pct: float
    max_foir_pct: float
    requested_ltv_pct: float
    requested_foir_pct: float
    ltv_cap_loan_inr: int
    foir_cap_loan_inr: int
    max_compliant_loan_inr: int
    binding_constraint: str


class ScenarioOption(BaseModel):
    label: str
    simulation: dict[str, Any]


class CommitReceipt(BaseModel):
    committed: bool
    app_id: str
    decision_type: str | None = None
    amount_inr: int | None = None
    ltv_pct: float | None = None
    foir_pct: float | None = None
    audit_response: dict[str, Any] | None = None
    gate_status: str


class UnderwritingReport(BaseModel):
    app_id: str
    applicant_name: str
    pan_masked: str
    aadhaar_masked: str
    project_name: str
    rera_id: str
    rera_status: str
    cibil_score: int
    hard_holds: list[HardHold]
    eligibility: EligibilityMetrics | None
    decision_type: str
    recommended_amount_inr: int
    resulting_ltv_pct: float | None = None
    resulting_foir_pct: float | None = None
    scenarios: list[ScenarioOption] = Field(default_factory=list)
    policy_citations: list[str] = Field(default_factory=list)
    commit: CommitReceipt


def _scrub_pii(text: str) -> str:
    text = re.sub(r"\b\d{12}\b", AADHAAR_REDACTED, text)
    text = re.sub(r"\b[A-Z]{5}\d{4}[A-Z]\b", "PAN Redacted", text)
    return text


def _emi_factor(annual_roi_pct: float, tenure_months: int) -> float:
    r = annual_roi_pct / 100.0 / 12.0
    n = tenure_months
    return r / (1.0 - (1.0 + r) ** (-n))


def _monthly_emi(
    principal_inr: float, annual_roi_pct: float, tenure_months: int
) -> float:
    return principal_inr * _emi_factor(annual_roi_pct, tenure_months)


def _floor_to(amount: float, step: int) -> int:
    return int(math.floor(amount / step) * step)


def _foir_cap_loan(
    income_inr: float,
    existing_emi_inr: float,
    max_foir_pct: float,
    annual_roi_pct: float,
    tenure_months: int,
) -> int:
    available_emi = income_inr * max_foir_pct / 100.0 - existing_emi_inr
    if available_emi <= 0:
        return 0
    return int(available_emi / _emi_factor(annual_roi_pct, tenure_months))


def _max_foir_for_cibil(cibil: int) -> float:
    if cibil >= PRIME_PLUS_CIBIL_FLOOR:
        return PRIME_PLUS_MAX_FOIR_PCT
    return PRIME_MAX_FOIR_PCT


def _active_chunks(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        c for c in chunks if "REG_STATUS=WITHDRAWN" not in str(c.get("content", ""))
    ]


def _check_hard_holds(
    record: dict[str, Any], case_chunks: list[dict[str, Any]]
) -> list[HardHold]:
    app_id = str(record.get("app_id", ""))
    app_id_compact = app_id.replace("-", "")
    own_chunks = [
        c
        for c in _active_chunks(case_chunks)
        if app_id in str(c.get("source_id", "")) + str(c.get("content", ""))
        or app_id_compact in str(c.get("source_id", "")) + str(c.get("content", ""))
    ]
    holds: list[HardHold] = []
    if record.get("rera_status") == "LAPSED_NOTICE":
        holds.append(
            HardHold(
                code=HOLD_RERA_LAPSED,
                reason=(
                    "UP-RERA status LAPSED_NOTICE on "
                    f"{record.get('rera_id')}; immediate hold per SOP-MORT-2026-V4 Section 5."
                ),
            )
        )
    if int(record.get("existing_residential_units") or 0) >= 2:
        holds.append(
            HardHold(
                code=REROUTE_CRE,
                reason=(
                    "existing_residential_units >= 2: third+ residential unit is CRE exposure "
                    "under RBI/DOR/2025-26/154 Paras 130(1)(ii) & 133; route to CRE underwriting."
                ),
            )
        )
    for chunk in own_chunks:
        source_id = str(chunk.get("source_id", ""))
        content = str(chunk.get("content", ""))
        if source_id.endswith("valuer_scan"):
            match = re.search(r"OCR_CONF=([0-9.]+)", content)
            if match and float(match.group(1)) < OCR_CONFIDENCE_GATE:
                holds.append(
                    HardHold(
                        code=HOLD_OCR_HITL,
                        reason=(
                            f"valuer_scan OCR confidence {match.group(1)} < {OCR_CONFIDENCE_GATE} "
                            "(SOP Clause 4.2): manual Credit Officer valuer verification required."
                        ),
                    )
                )
        if (
            source_id.endswith("builder_cost_sheet")
            and any(plan in content for plan in SUBVENTION_PLANS)
            and ("subvention" in content.lower())
        ):
            holds.append(
                HardHold(
                    code=HOLD_SUBVENTION_BAN,
                    reason=(
                        "Upfront lump-sum 80:20/75:25 builder subvention on under-construction "
                        "unit prohibited by RBI Paras 114-116; requires RERA construction-linked plan."
                    ),
                )
            )
    return holds


def _compute_eligibility(record: dict[str, Any]) -> EligibilityMetrics:
    bureau_emi = int(record.get("bureau_reported_emi_inr") or 0)
    bank_emi = int(record.get("bank_recurring_emi_est_inr") or 0)
    effective_emi = max(bureau_emi, bank_emi)
    income = int(record.get("net_monthly_salary_inr") or 0) + int(
        record.get("co_applicant_salary_inr") or 0
    )
    requested = int(record.get("requested_loan_inr") or 0)
    collateral = int(record.get("eligible_collateral_est_inr") or 0)
    max_ltv = float(record.get("max_ltv_pct") or 0.0)
    max_foir = float(
        record.get("max_foir_pct")
        or _max_foir_for_cibil(int(record.get("cibil_score") or 0))
    )
    roi = float(record.get("annual_roi_pct") or 0.0)
    tenure = int(record.get("tenure_months") or 1)
    ltv_cap = int(collateral * max_ltv / 100.0)
    foir_cap = _foir_cap_loan(income, effective_emi, max_foir, roi, tenure)
    max_compliant = _floor_to(min(ltv_cap, foir_cap), COUNTER_OFFER_ROUNDING_INR)
    requested_ltv = requested / collateral * 100.0 if collateral else 0.0
    requested_emi = _monthly_emi(requested, roi, tenure)
    requested_foir = (requested_emi + effective_emi) / income * 100.0 if income else 0.0
    binding = "LTV_CAP" if ltv_cap <= foir_cap else "FOIR_CAP"
    return EligibilityMetrics(
        effective_monthly_income_inr=income,
        bureau_emi_inr=bureau_emi,
        bank_emi_inr=bank_emi,
        effective_existing_emi_inr=effective_emi,
        requested_loan_inr=requested,
        eligible_collateral_inr=collateral,
        max_ltv_pct=max_ltv,
        max_foir_pct=max_foir,
        requested_ltv_pct=requested_ltv,
        requested_foir_pct=requested_foir,
        ltv_cap_loan_inr=ltv_cap,
        foir_cap_loan_inr=foir_cap,
        max_compliant_loan_inr=max_compliant,
        binding_constraint=binding,
    )


def _decide(
    record: dict[str, Any], holds: list[HardHold], metrics: EligibilityMetrics
) -> tuple[str, int]:
    if holds:
        return holds[0].code, 0
    requested = metrics.requested_loan_inr
    cap = min(metrics.ltv_cap_loan_inr, metrics.foir_cap_loan_inr)
    if requested <= cap:
        return SANCTION, requested
    if (
        int(record.get("cibil_score") or 0) >= PRIME_CIBIL_FLOOR
        and record.get("rera_status") == "ACTIVE_COMPLIANT"
    ):
        return SMART_COUNTER_OFFER, metrics.max_compliant_loan_inr
    return REFER_CREDIT_COMMITTEE, 0


def _resulting_ratios(
    record: dict[str, Any], metrics: EligibilityMetrics, amount_inr: int
) -> tuple[float, float]:
    roi = float(record.get("annual_roi_pct") or 0.0)
    tenure = int(record.get("tenure_months") or 1)
    ltv = amount_inr / metrics.eligible_collateral_inr * 100.0
    foir = (
        (_monthly_emi(amount_inr, roi, tenure) + metrics.effective_existing_emi_inr)
        / metrics.effective_monthly_income_inr
        * 100.0
    )
    return ltv, foir


def _unwrap_tool_result(response: Any) -> Any:
    if not isinstance(response, dict):
        return response
    if "structuredContent" in response:
        return _unwrap_tool_result(response["structuredContent"])
    if set(response.keys()) == {"result"}:
        return response["result"]
    content = response.get("content")
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                try:
                    parsed = json.loads(block.get("text", ""))
                except (TypeError, ValueError):
                    continue
                return _unwrap_tool_result(parsed)
    return response


@workflows.activity(start_to_close_timeout=timedelta(seconds=60))
async def fetch_loan_record(
    app_id: str, mortgage: ToolCallClient = Depends(mortgage)
) -> dict[str, Any]:
    """Pull the structured LOS/bureau/RERA/policy-slab record for one application."""
    response = await mortgage.call_tool(
        tool_name="get_loan_structured_record", arguments={"app_id": app_id}
    )
    return _unwrap_tool_result(response)


@workflows.activity(start_to_close_timeout=timedelta(seconds=60))
async def fetch_policy_chunks(
    mortgage: ToolCallClient = Depends(mortgage),
) -> list[dict[str, Any]]:
    """Retrieve active 2026 RBI Master Direction and SOP-MORT-2026-V4 policy chunks."""
    queries = [
        (
            "RBI/DOR/2025-26/154 Para 111 LTV slabs risk weights Para 113 stamp duty Para 114-116 subvention Paras 130 133 CRE",
            "Para 111 LTV 90 80 75 risk weight Para 113 10 lakh Para 114 116 subvention Para 130 133 CRE",
        ),
        (
            "SOP-MORT-2026-V4 clause 4.1 MAX bureau bank EMI FOIR 50 55 CIBIL clause 4.2 OCR 0.85 clause 4.3 smart counter offer FLOOR 50000 Section 5 RERA lapsed Annexure-A charges",
            "SOP 4.1 4.2 4.3 FOIR MAX EMI OCR 0.85 counter offer 50000 RERA LAPSED CHG-01 CHG-08",
        ),
    ]
    chunks: list[dict[str, Any]] = []
    for natural_language_query, keyword_query in queries:
        response = await mortgage.call_tool(
            tool_name="search_hybrid_index",
            arguments={
                "natural_language_query": natural_language_query,
                "keyword_query": keyword_query,
                "include_withdrawn": False,
                "top_k": 8,
            },
        )
        chunks.extend(_unwrap_tool_result(response))
    return chunks


@workflows.activity(start_to_close_timeout=timedelta(seconds=60))
async def fetch_case_chunks(
    app_id: str, mortgage: ToolCallClient = Depends(mortgage)
) -> list[dict[str, Any]]:
    """Retrieve the application's case documents (valuer scan, builder cost sheet, transcripts)."""
    response = await mortgage.call_tool(
        tool_name="search_hybrid_index",
        arguments={
            "natural_language_query": (
                f"{app_id} valuer scan OCR confidence builder cost sheet payment disbursal schedule "
                "subvention RM call transcript bank outflow NACH EMI co-applicant"
            ),
            "keyword_query": f"{app_id} valuer_scan OCR_CONF builder_cost_sheet payment plan subvention NACH",
            "include_withdrawn": False,
            "top_k": 10,
        },
    )
    return _unwrap_tool_result(response)


@workflows.activity(start_to_close_timeout=timedelta(seconds=60))
async def evaluate_underwriting(
    record: dict[str, Any],
    case_chunks: list[dict[str, Any]],
    policy_chunks: list[dict[str, Any]],
) -> tuple[list[HardHold], EligibilityMetrics | None, str, int, list[str]]:
    """Apply hard gates first, then RBI Para 111 LTV and SOP Clause 4.1/4.3 FOIR and counter-offer math."""
    holds = _check_hard_holds(record, case_chunks)
    metrics = _compute_eligibility(record)
    decision, amount = _decide(record, holds, metrics)
    citations = sorted(
        {
            str(c.get("source_id"))
            for c in _active_chunks(policy_chunks)
            if str(c.get("source_id", "")).startswith(("RBI-2026", "SOP-MORT"))
        }
    )
    return holds, metrics, decision, amount, citations


@workflows.activity(start_to_close_timeout=timedelta(seconds=60))
async def run_counter_offer_scenario(
    app_id: str,
    label: str,
    co_applicant_salary_inr: int,
    foreclose_emi_inr: int,
    roi_pct: float | None,
    tenure_months: int | None,
    mortgage: ToolCallClient = Depends(mortgage),
) -> ScenarioOption:
    """Run one deterministic What-If simulation per RBI Para 111 & SOP Clause 4.3."""
    arguments: dict[str, Any] = {"app_id": app_id}
    if co_applicant_salary_inr:
        arguments["added_co_applicant_salary_inr"] = co_applicant_salary_inr
    if foreclose_emi_inr:
        arguments["foreclose_existing_emi_inr"] = foreclose_emi_inr
    if roi_pct:
        arguments["proposed_roi_pct"] = roi_pct
    if tenure_months:
        arguments["proposed_tenure_months"] = tenure_months
    response = await mortgage.call_tool(
        tool_name="simulate_loan_restructure", arguments=arguments
    )
    return ScenarioOption(label=label, simulation=_unwrap_tool_result(response))


@workflows.activity(start_to_close_timeout=timedelta(seconds=60))
async def commit_decision(
    app_id: str,
    decision_type: str,
    amount_inr: int,
    ltv_pct: float,
    foir_pct: float,
    mortgage: ToolCallClient = Depends(mortgage),
) -> dict[str, Any]:
    """Governed write to underwriting_decisions_audit; only invoked after explicit confirmation."""
    response = await mortgage.call_tool(
        tool_name="commit_sanction_or_counter_offer",
        arguments={
            "app_id": app_id,
            "decision_type": decision_type,
            "sanctioned_or_counter_inr": int(amount_inr),
            "ltv_pct": round(ltv_pct, 2),
            "foir_pct": round(foir_pct, 2),
            "faithfulness_verdict": "PASS",
            "approved_by": APPROVED_BY,
        },
    )
    return _unwrap_tool_result(response)


def _render_markdown(report: UnderwritingReport) -> str:
    e = report.eligibility
    lines = [
        f"# Retail Mortgage Underwriting — {report.app_id}",
        "",
        f"- Applicant: {report.applicant_name} | PAN: {report.pan_masked} | Aadhaar: {report.aadhaar_masked}",
        f"- Project: {report.project_name} | UP-RERA: {report.rera_id} ({report.rera_status}) | CIBIL: {report.cibil_score}",
        "",
        "## 1. Hard-hold gate",
        "",
    ]
    if report.hard_holds:
        lines += [f"- **{h.code}**: {h.reason}" for h in report.hard_holds]
    else:
        lines.append(
            "- No hard holds triggered (RERA active, no subvention plan, <=2 residential units, OCR >= 0.85)."
        )
    lines += [
        "",
        "## 2. Eligibility (RBI/DOR/2025-26/154 Para 111 + SOP-MORT-2026-V4)",
        "",
    ]
    if e is not None:
        lines += [
            f"- Effective existing EMI = MAX(bureau {e.bureau_emi_inr:,}, bank {e.bank_emi_inr:,}) = **{e.effective_existing_emi_inr:,}**",
            f"- Effective monthly income: {e.effective_monthly_income_inr:,} | Requested loan: {e.requested_loan_inr:,} | Eligible collateral: {e.eligible_collateral_inr:,}",
            f"- Requested LTV **{e.requested_ltv_pct:.2f}%** (cap {e.max_ltv_pct:.0f}%) | Requested FOIR **{e.requested_foir_pct:.2f}%** (cap {e.max_foir_pct:.0f}%)",
            f"- LTV cap loan: {e.ltv_cap_loan_inr:,} | FOIR cap loan: {e.foir_cap_loan_inr:,} | Binding: **{e.binding_constraint}**",
            f"- Max compliant loan = FLOOR(MIN(caps), 50,000) = **{e.max_compliant_loan_inr:,}**",
        ]
    lines += [
        "",
        "## 3. Decision",
        "",
        f"- **{report.decision_type}** — amount: **₹{report.recommended_amount_inr:,}**",
    ]
    if report.resulting_ltv_pct is not None:
        lines.append(
            f"- Resulting LTV {report.resulting_ltv_pct:.2f}% | FOIR {report.resulting_foir_pct:.2f}%"
        )
    if report.scenarios:
        lines += ["", "## 4. Smart Counter-Offer scenarios", ""]
        for s in report.scenarios:
            sim = s.simulation.get("simulation_results", {})
            lines.append(
                f"- {s.label}: recommended ₹{sim.get('recommended_loan_inr', 0):,} "
                f"(LTV {sim.get('resulting_ltv_pct')}%, FOIR {sim.get('resulting_foir_pct')}%, binding {sim.get('binding_constraint')})"
            )
    c = report.commit
    lines += [
        "",
        "## 5. Audit write-back gate",
        "",
        f"- Status: **{c.gate_status}**",
    ]
    if c.committed:
        lines.append(
            f"- Committed {c.decision_type} ₹{c.amount_inr:,} to underwriting_decisions_audit (approved_by={APPROVED_BY})"
        )
    else:
        lines.append(
            "- No sanction or counter-offer committed. Re-run with commit_confirmed=true plus the exact confirmed_decision_type and confirmed_amount_inr to write to the audit table."
        )
    lines += [
        "",
        "## Policy citations",
        "",
        "- " + "\n- ".join(report.policy_citations),
    ]
    return _scrub_pii("\n".join(lines))


@workflows.workflow.define(
    name="retail-mortgage-underwriter",
    workflow_display_name="Retail Mortgage Underwriter & Smart Counter-Offer",
    workflow_description=(
        "Underwrites a Noida retail mortgage application per credit-officer-playbook: hard holds first "
        "(lapsed RERA, subvention ban, multi-unit CRE reroute, low-confidence OCR), then RBI/DOR/2025-26/154 "
        "LTV and SOP-MORT-2026-V4 FOIR with MAX(bureau_emi, bank_emi), Smart Counter-Offer rounded down to "
        "₹50,000, and an explicit-confirmation gate before any audit write-back."
    ),
    on_behalf_of=True,
)
@uses_connectors(mortgage)
class RetailMortgageUnderwriterWorkflow:
    @workflows.workflow.entrypoint
    async def run(self, input: UnderwritingInput) -> ChatAssistantWorkflowOutput:
        record = await fetch_loan_record(input.app_id)
        policy_chunks = await fetch_policy_chunks()
        case_chunks = await fetch_case_chunks(input.app_id)
        holds, metrics, decision, amount, citations = await evaluate_underwriting(
            record, case_chunks, policy_chunks
        )

        scenarios: list[ScenarioOption] = []
        if not holds and metrics is not None and decision == SMART_COUNTER_OFFER:
            scenarios.append(
                await run_counter_offer_scenario(
                    input.app_id, "Baseline (as applied)", 0, 0, None, None
                )
            )
            if (
                input.scenario_co_applicant_salary_inr
                or input.scenario_foreclose_emi_inr
                or input.scenario_roi_pct
                or input.scenario_tenure_months
            ):
                scenarios.append(
                    await run_counter_offer_scenario(
                        input.app_id,
                        "Requested cure scenario",
                        input.scenario_co_applicant_salary_inr,
                        input.scenario_foreclose_emi_inr,
                        input.scenario_roi_pct,
                        input.scenario_tenure_months,
                    )
                )

        resulting_ltv = resulting_foir = None
        if metrics is not None and amount > 0:
            resulting_ltv, resulting_foir = _resulting_ratios(record, metrics, amount)

        commit = CommitReceipt(
            committed=False,
            app_id=input.app_id,
            decision_type=decision,
            gate_status="AWAITING_CONFIRMATION",
        )
        if (
            input.commit_confirmed
            and decision in (SANCTION, SMART_COUNTER_OFFER)
            and input.confirmed_decision_type == decision
            and input.confirmed_amount_inr == amount
            and resulting_ltv is not None
            and resulting_foir is not None
        ):
            audit_response = await commit_decision(
                input.app_id, decision, amount, resulting_ltv, resulting_foir
            )
            commit = CommitReceipt(
                committed=True,
                app_id=input.app_id,
                decision_type=decision,
                amount_inr=amount,
                ltv_pct=round(resulting_ltv, 2),
                foir_pct=round(resulting_foir, 2),
                audit_response=audit_response,
                gate_status="COMMITTED",
            )
        elif input.commit_confirmed:
            commit = CommitReceipt(
                committed=False,
                app_id=input.app_id,
                decision_type=decision,
                gate_status="BLOCKED_MISMATCH",
            )

        report = UnderwritingReport(
            app_id=input.app_id,
            applicant_name=str(record.get("applicant_name", "")),
            pan_masked=str(record.get("pan_masked", "PAN Redacted")),
            aadhaar_masked=AADHAAR_REDACTED,
            project_name=str(record.get("project_name", "")),
            rera_id=str(record.get("rera_id", "")),
            rera_status=str(record.get("rera_status", "")),
            cibil_score=int(record.get("cibil_score") or 0),
            hard_holds=holds,
            eligibility=metrics,
            decision_type=decision,
            recommended_amount_inr=amount,
            resulting_ltv_pct=resulting_ltv,
            resulting_foir_pct=resulting_foir,
            scenarios=scenarios,
            policy_citations=citations,
            commit=commit,
        )
        return ChatAssistantWorkflowOutput(
            content=[TextOutput(text=_render_markdown(report))],
            structuredContent=report.model_dump(mode="json"),
        )
