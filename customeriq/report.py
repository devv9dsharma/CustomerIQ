"""Render the self-contained, offline CustomerIQ dashboard."""

from html import escape
from pathlib import Path
from string import Template

import pandas as pd

from .data import OUTREACH, TEST

MODELS = {"recency_baseline": "Recency baseline", "behavioral_logistic": "Behavioral logistic"}


def display(value: float | None, fmt: str) -> str:
    return "—" if value is None else format(value, fmt)


def render_report(path: Path, result: dict, queue: pd.DataFrame) -> None:
    all_holdout = result["holdout"]["all"]["behavioral_logistic"]
    stability = result["segment_stability"]
    outreach = result["outreach"]
    cohorts = []
    for cohort, models in result["holdout"].items():
        for name, metrics in models.items():
            ap = metrics["average_precision"]
            width = 0 if ap is None else ap * 100
            lift = display(metrics["lift_at_budget"], ".2f")
            cohorts.append(f"""
            <tr><td>{cohort.title()}</td><td>{MODELS[name]}</td><td>{metrics['customers']:,}</td>
            <td>{metrics['churners']:,}</td><td><div class="ap"><span>{display(ap, '.3f')}</span>
            <span class="track" aria-hidden="true"><span class="{name}" style="--width:{width:.2f}%"></span></span>
            </div></td><td>{lift}{'×' if lift != '—' else ''}</td>
            <td>{metrics['churners_in_budget']:,} / {metrics['contact_budget']:,}</td></tr>""")
    profiles = []
    options = []
    for profile in result["segment_profiles"]:
        name = escape(profile["segment"])
        options.append(f"<option>{name}</option>")
        profiles.append(f"""
        <tr><th scope="row"><span class="segment">{name}</span></th><td>{profile['customers']:,}</td>
        <td>{profile['median_recency_days']:.1f} days</td><td>{profile['median_orders_90d']:g}</td>
        <td>${profile['median_spend_90d_usd']:,.2f}</td><td>{profile['never_purchased_pct']:.1f}%</td>
        <td>{profile['test_churners']:,} / {profile['test_customers']:,}</td></tr>""")
    contacts = []
    for row in queue.loc[queue.selected].itertuples():
        name = escape(row.segment)
        contacts.append(f"""
        <tr data-segment="{name}"><td>{row.rank:,}</td><th scope="row">C{row.customer_id:06d}</th>
        <td>{name}</td><td>{row.churn_score:.1%}</td><td>{row.recency_days:.1f} days</td>
        <td>{row.orders_90d:,}</td><td>${row.spend_90d_usd:,.2f}</td></tr>""")
    template = Template(Path(__file__).with_name("dashboard.html").read_text(encoding="utf-8"))
    page = template.substitute(
        holdout_date=TEST.strftime("%d %b %Y"), outreach_date=OUTREACH.strftime("%d %b %Y"),
        holdout_n=f"{all_holdout['customers']:,}", holdout_k=f"{all_holdout['churners']:,}",
        ari=f"{stability['mean_ari']:.4f}", population=f"{outreach['customers']:,}",
        budget=f"{outreach['contact_budget']:,}", percent=outreach["budget_percent"],
        cohorts="".join(cohorts), profiles="".join(profiles), options="".join(options), contacts="".join(contacts),
    )
    (path / "index.html").write_text(page, encoding="utf-8")
