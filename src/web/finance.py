"""Transparent affordability calculations; thresholds are demo assumptions only."""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class DemoPolicy:
    max_total_debt_ratio: float = 0.35
    high_risk_review_threshold: float = 0.30
    low_risk_threshold: float = 0.10


def monthly_payment(principal: float, annual_rate_pct: float, months: int) -> float:
    if not math.isfinite(principal) or principal < 0:
        raise ValueError("Le capital doit être positif ou nul.")
    if not math.isfinite(annual_rate_pct) or annual_rate_pct < 0:
        raise ValueError("Le taux annuel doit être positif ou nul.")
    if isinstance(months, bool) or int(months) != months or months <= 0:
        raise ValueError("La durée doit être un nombre entier de mois strictement positif.")
    if principal == 0:
        return 0.0
    rate = annual_rate_pct / 100.0 / 12.0
    if rate == 0:
        return principal / months
    discount = (1 + rate) ** (-int(months))
    payment = principal * rate / (1 - discount)
    if not math.isfinite(payment):
        raise ValueError("La mensualité calculée dépasse la plage numérique représentable.")
    return payment


def max_principal(monthly_capacity: float, annual_rate_pct: float, months: int) -> float:
    if monthly_capacity <= 0:
        return 0.0
    rate = annual_rate_pct / 100.0 / 12.0
    if rate == 0:
        return monthly_capacity * months
    amount = monthly_capacity * (1 - (1 + rate) ** (-int(months))) / rate
    if not math.isfinite(amount):
        raise ValueError("Le montant maximal calculé dépasse la plage numérique représentable.")
    return amount


def calculate_finances(features: dict, financial_context: dict | None = None,
                       probability_default: float | None = None,
                       policy: DemoPolicy | None = None) -> dict:
    """Return auditable arithmetic and a non-binding proposal, never an approval."""
    ctx = financial_context or {}
    policy = policy or DemoPolicy()
    income = float(features["MONTHLY_INCOME_MAD"] or 0) + float(features["ADDITIONAL_MONTHLY_INCOME_MAD"] or 0)
    expenses = float(features["MONTHLY_EXPENSES_MAD"] or 0)
    # Other monthly payments are the only documented periodic debt-payment field.
    monthly_debt = float(features["OTHER_MONTHLY_PAYMENTS_MAD"] or 0)
    family_expenses = float(features["MONTHLY_FAMILY_EXPENSES_MAD"] or 0)
    existing_debt_stock = float(features["EXISTING_DEBT_MAD"] or 0)
    savings = float(features["SAVINGS_MAD"] or 0)
    amount = float(features["AMOUNT_REQUESTED_MAD"])
    term = int(features["CREDIT_TERM_MONTHS"])
    annual_rate = float(ctx.get("annual_rate_pct", 0) or 0)
    if any(not math.isfinite(v) or v < 0 for v in (income, expenses, monthly_debt, family_expenses, existing_debt_stock, savings, amount, annual_rate)):
        raise ValueError("Les valeurs financières doivent être finies et positives ou nulles.")
    if income <= 0:
        raise ValueError("Le revenu mensuel doit être strictement positif pour calculer la capacité.")
    if not 0 < policy.max_total_debt_ratio <= 1:
        raise ValueError("Le plafond DTI de démonstration doit être compris entre 0 et 1.")
    disposable = income - expenses - monthly_debt
    current_dti = monthly_debt / income
    available_by_dti = income * policy.max_total_debt_ratio - monthly_debt
    monthly_capacity = max(0.0, min(disposable, available_by_dti))
    payment = monthly_payment(amount, annual_rate, term)
    total_repayment = payment * term
    maximum_amount = max_principal(monthly_capacity, annual_rate, term)
    remaining = disposable - payment
    affordability = (payment / income) if income else None
    total_dti_after = (monthly_debt + payment) / income
    risk = probability_default
    if risk is not None and risk >= policy.high_risk_review_threshold:
        proposal = "REVUE_HUMAINE"
        reason = "Le score de risque dépasse le seuil expérimental de revue humaine."
    elif maximum_amount <= 0:
        proposal = "REVUE_HUMAINE"
        reason = "La capacité calculée est nulle ou négative; examen humain requis."
    elif amount <= maximum_amount and remaining >= 0 and total_dti_after <= policy.max_total_debt_ratio:
        proposal = "FINANCEMENT_COMPLET_A_ETUDIER"
        reason = "Le montant respecte les hypothèses de capacité configurées; validation humaine obligatoire."
    elif maximum_amount > 0:
        proposal = "FINANCEMENT_PARTIEL_A_ETUDIER"
        reason = "Un montant réduit respecte mieux les hypothèses de capacité; validation humaine obligatoire."
    else:
        proposal = "REVUE_HUMAINE"
        reason = "Les contraintes appellent un examen humain."
    proposed_amount = min(amount, maximum_amount)
    proposed_payment = monthly_payment(proposed_amount, annual_rate, term)
    return {
        "currency": "MAD", "monthly_income_used_mad": income,
        "monthly_expenses_mad": expenses, "family_expenses_informational_mad": family_expenses,
        "existing_debt_stock_informational_mad": existing_debt_stock,
        "existing_monthly_debt_payments_mad": monthly_debt,
        "disposable_income_mad": disposable, "current_dti_pct": current_dti * 100,
        "monthly_capacity_mad": monthly_capacity, "requested_amount_mad": amount,
        "annual_rate_pct": annual_rate, "rate_convention": "taux nominal annuel / 12; hors frais et assurance",
        "term_months": term, "estimated_monthly_payment_mad": payment,
        "total_repayment_mad": total_repayment, "total_interest_mad": total_repayment - amount,
        "remaining_income_after_credit_mad": remaining,
        "loan_affordability_ratio_pct": affordability * 100 if affordability is not None else None,
        "post_credit_dti_pct": total_dti_after * 100,
        "max_affordable_amount_mad": maximum_amount,
        "proposed_amount_mad": proposed_amount, "proposed_monthly_payment_mad": proposed_payment,
        "proposal": proposal, "proposal_reason": reason,
        "policy_assumptions": {"max_total_debt_ratio_pct": policy.max_total_debt_ratio * 100,
            "high_risk_human_review_pct": policy.high_risk_review_threshold * 100,
            "low_risk_band_pct": policy.low_risk_threshold * 100,
            "status": "hypothèses configurables de démonstration, non validées par une banque"},
        "formula_notes": {
            "disposable_income": "Revenu mensuel + revenu supplémentaire - dépenses déclarées - paiements mensuels existants. Les charges familiales sont informatives et ne sont pas retranchées séparément pour éviter un double comptage non documenté.",
            "dti": "Paiements mensuels existants / revenu mensuel utilisé; EXISTING_DEBT_MAD est un encours sans périodicité documentée et n'est pas traité comme une mensualité.",
            "maximum_affordable_loan": "Valeur actuelle de l'annuité dont le paiement est le minimum de (revenu disponible, revenu × plafond DTI - paiements existants), bornée à zéro. Hypothèses: mensualités constantes, taux nominal annuel/12, hors frais/assurance.",
        },
        "human_review_required": True,
    }
