import html
import re
from urllib.parse import quote_plus
import numpy as np
import pandas as pd
from pypdf import PdfReader
from docx import Document
from fpdf import FPDF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.stats import norm

SKILL_DISPLAY_NAMES = {
    "python": "Python",
    "sql": "SQL",
    "r": "R",
    "excel": "Excel",
    "power bi": "Power BI",
    "tableau": "Tableau",
    "dashboards & reporting": "Dashboards & Reporting",
    "data analysis": "Data Analysis",
    "data cleaning & etl": "Data Cleaning & ETL",
    "forecasting & modeling": "Forecasting & Modeling",
    "statistics & metrics": "Statistics & Metrics (KPIs)",
    "people & hr analytics": "HR & People Analytics",
    "workforce & headcount": "Workforce & Headcount Planning",
    "payroll & timekeeping": "Payroll & Timekeeping",
    "recruiting & onboarding": "Recruiting & Onboarding",
    "retention & engagement": "Retention & Engagement",
    "scheduling & shifts": "Scheduling & Shift Coordination",
    "labor & cost control": "Labor & Cost Control",
    "operations & logistics": "Operations & Logistics",
    "process improvement": "Process Improvement",
    "compliance & quality": "Compliance & Quality Assurance",
    "leadership & supervision": "Leadership & Supervision",
    "communication & decks": "Stakeholder Communication & Reporting",
    "strategy & consulting": "Strategic Planning & Consulting"
}

def format_skill_label(skill_key: str) -> str:
    return SKILL_DISPLAY_NAMES.get(skill_key.lower(), skill_key.title())

COMPETENCY_TAXONOMY = {
    "Data & BI Tools": {
        "python": ["python", "pandas", "numpy", "streamlit"],
        "sql": ["sql", "postgresql", "mysql", "sqlite", "db"],
        "r": ["r"],
        "excel": ["excel", "spreadsheets", "vlookup", "pivot tables", "macros"],
        "power bi": ["power bi", "dax", "power query"],
        "tableau": ["tableau"],
        "dashboards & reporting": ["dashboard", "dashboards", "reporting", "reports", "bi", "business intelligence"]
    },
    "Analytics & Forecasting": {
        "data analysis": ["data analysis", "data analyst", "data analytics", "data & reporting", "analyze", "analytical"],
        "data cleaning & etl": ["data cleaning", "etl", "data preparation", "wrangling", "data quality"],
        "forecasting & modeling": ["forecasting", "forecasts", "modeling", "predictive", "demand planning"],
        "statistics & metrics": ["statistics", "statistical", "kpi", "kpis", "metrics", "variance"]
    },
    "HR & People Analytics": {
        "people & hr analytics": ["hr analytics", "people analytics", "human resources", "hr", "shrm", "hrci"],
        "workforce & headcount": ["workforce planning", "workforce", "headcount", "staffing"],
        "payroll & timekeeping": ["payroll", "timekeeping", "compensation", "work-rule compliance"],
        "recruiting & onboarding": ["recruiting", "talent acquisition", "onboarding", "training"],
        "retention & engagement": ["retention", "turnover", "attrition", "employee engagement", "performance management"]
    },
    "Workforce & Labor Ops": {
        "scheduling & shifts": ["scheduling", "schedules", "shift", "crew coordination"],
        "labor & cost control": ["labor", "labor cost", "cost reduction", "operating expenses", "budgeting", "utilization"],
        "operations & logistics": ["operations", "logistics", "event staffing", "vendor management", "service operations"]
    },
    "Process & Compliance": {
        "process improvement": ["process improvement", "efficiency", "lean", "six sigma", "workflow"],
        "compliance & quality": ["compliance", "work rules", "quality assurance", "audit", "recordkeeping", "sop"]
    },
    "Leadership & Strategy": {
        "leadership & supervision": ["leadership", "supervised", "supervisor", "manager", "mentoring", "coaching", "lead"],
        "communication & decks": ["communication", "present", "presentations", "clear reports", "stakeholder", "client relations"],
        "strategy & consulting": ["strategic planning", "strategic", "consulting", "advisory", "change management", "cross-functional"]
    }
}

def extract_text_from_file(uploaded_file) -> str:
    if uploaded_file is None:
        return ""
    file_name = uploaded_file.name.lower()
    text = ""

    if file_name.endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        for page in reader.pages:
            extracted = page.extract_text()
            if extracted:
                text += extracted + "\n"
    elif file_name.endswith(".docx"):
        doc = Document(uploaded_file)
        for para in doc.paragraphs:
            text += para.text + "\n"
    elif file_name.endswith(".txt"):
        text = uploaded_file.read().decode("utf-8", errors="ignore")

    return clean_text(text)

def clean_text(text: str) -> str:
    lines = [re.sub(r'[ \t]+', ' ', line).strip() for line in text.splitlines()]
    cleaned = "\n".join([line for line in lines if line])
    return cleaned.strip()

def extract_skills_by_category(text: str) -> dict:
    text_lower = text.lower()
    found = {}
    for category, skill_map in COMPETENCY_TAXONOMY.items():
        matched_canonical = set()
        for canonical_skill, aliases in skill_map.items():
            for alias in aliases:
                if re.search(rf'\b{re.escape(alias)}\b', text_lower):
                    matched_canonical.add(canonical_skill)
                    break
        found[category] = matched_canonical
    return found

def build_highlighted_html(
    text: str,
    green_canonical: list[str],
    secondary_canonical: list[str],
    secondary_color: str = "blue"
) -> str:
    escaped_text = html.escape(text)
    alias_to_style = {}

    for category, skill_map in COMPETENCY_TAXONOMY.items():
        for canonical_skill, aliases in skill_map.items():
            if canonical_skill in green_canonical:
                for alias in aliases:
                    alias_to_style[alias] = (
                        "background-color: rgba(0, 204, 150, 0.28); "
                        "border-bottom: 2px solid #00CC96; "
                        "padding: 1px 4px; border-radius: 4px; font-weight: 600;"
                    )
            elif canonical_skill in secondary_canonical:
                for alias in aliases:
                    if secondary_color == "red":
                        alias_to_style[alias] = (
                            "background-color: rgba(239, 85, 59, 0.28); "
                            "border-bottom: 2px solid #EF553B; "
                            "padding: 1px 4px; border-radius: 4px; font-weight: 600;"
                        )
                    else:
                        alias_to_style[alias] = (
                            "background-color: rgba(99, 110, 250, 0.25); "
                            "border-bottom: 2px solid #636EFA; "
                            "padding: 1px 4px; border-radius: 4px; font-weight: 500;"
                        )

    if not alias_to_style:
        return escaped_text.replace("\n", "<br>")

    sorted_aliases = sorted(alias_to_style.keys(), key=len, reverse=True)
    pattern = re.compile(
        r'\b(' + '|'.join(re.escape(html.escape(a)) for a in sorted_aliases) + r')\b',
        flags=re.IGNORECASE
    )

    def _replace(match):
        matched_word = match.group(0)
        style = alias_to_style.get(matched_word.lower(), "")
        return f'<mark style="color: inherit; {style}">{matched_word}</mark>'

    highlighted = pattern.sub(_replace, escaped_text)
    return highlighted.replace("\n", "<br>")

def estimate_experience_signals(resume_text: str, jd_text: str) -> dict:
    year_matches = re.findall(r'(\d{1,2})\+?\s*(?:years?|yrs?)\s+(?:of\s+)?(?:[\w\s,&/-]{0,30}?)(?:experience|exp)', resume_text.lower())
    years_found = max([int(y) for y in year_matches], default=0)

    jd_year_matches = re.findall(r'(\d{1,2})\+?\s*(?:years?|yrs?)\s+(?:of\s+)?(?:[\w\s,&/-]{0,30}?)(?:experience|exp)', jd_text.lower())
    jd_years_req = max([int(y) for y in jd_year_matches], default=0)

    return {
        "resume_years": years_found,
        "jd_years": jd_years_req,
        "exp_gap": (years_found - jd_years_req) if (jd_years_req > 0 and years_found > 0) else 0
    }

def build_company_brief(jd_text: str, company_name: str, role_title: str) -> dict:
    jd_lower = jd_text.lower()
    detected_name = (company_name or "").strip()

    if not detected_name:
        patterns = [
            r'(?:about\s+us|who\s+we\s+are|join\s+)[:\-\s]*([A-Z][A-Za-z0-9&.,\s]{2,40}?)(?:\s+is\b|\s+seeks\b|\s+offers\b|\.)',
            r'([A-Z][A-Za-z0-9&.-]+(?:\s+[A-Z][A-Za-z0-9&.-]+){0,3})\s+is\s+(?:a\s+leading|an\s+innovative|a\s+fast-growing|looking\s+for)'
        ]
        for pat in patterns:
            m = re.search(pat, jd_text)
            if m:
                candidate = m.group(1).strip(" .,-")
                if len(candidate.split()) <= 5 and candidate.lower() not in {"the role", "this position", "we", "our team"}:
                    detected_name = candidate
                    break

    company_label = detected_name if detected_name else "the hiring organization"

    about_match = re.search(
        r'(?:about\s+(?:the\s+company|us|organization)|who\s+we\s+are)[:\s\-]*([^\n]+(?:\n[^\n]+){0,2})',
        jd_text,
        flags=re.IGNORECASE
    )
    jd_excerpt = re.sub(r'\s+', ' ', about_match.group(1)).strip() if about_match else ""

    themes = []
    if any(k in jd_lower for k in ["hospitality", "hotel", "resort", "guest", "event", "convention"]):
        themes.append("hospitality, guest/event operations, or high-touch service delivery")
    if any(k in jd_lower for k in ["payroll", "hris", "workforce", "headcount", "scheduling", "human resources", "people"]):
        themes.append("workforce management, scheduling/payroll accuracy, and people analytics")
    if any(k in jd_lower for k in ["sql", "power bi", "tableau", "python", "dashboard", "forecast", "analytics", "bi"]):
        themes.append("data-driven reporting, BI visualization, and operational forecasting")
    if any(k in jd_lower for k in ["compliance", "audit", "process improvement", "efficiency", "cost", "budget"]):
        themes.append("cost discipline, compliance rigor, and repeatable process improvement")

    theme_summary = (
        f"Based on the job description, {company_label} is hiring for **{role_title or 'this role'}** with emphasis on "
        + (", ".join(themes[:-1]) + f", and {themes[-1]}" if len(themes) > 1 else (themes[0] if themes else "structured analytics and cross-functional execution"))
        + "."
    )

    research_checks = [
        f"Review {company_label}'s recent news, leadership priorities, and core products/services to tie your analytics recommendations directly to their revenue and cost goals.",
        f"Look up the team structure on LinkedIn to see how {role_title or 'this role'} partners with Operations, HR/People, Finance, and leadership.",
        "Note specific metrics, software platforms, or compliance rules mentioned in the posting so you can reference them naturally in conversation."
    ]

    return {
        "company_label": company_label,
        "theme_summary": theme_summary,
        "jd_excerpt": jd_excerpt,
        "research_checks": research_checks
    }

def build_tell_me_about_yourself(
    role_title: str,
    company_label: str,
    unique_matched: list[str],
    top_axis: str,
    percentile: float,
    exp_info: dict
) -> dict:
    role_label = (role_title or "this analyst role").strip()
    matched_top = [format_skill_label(s) for s in unique_matched[:4]]
    tools_phrase = ", ".join(matched_top) if matched_top else "Excel, SQL, Power BI, and Python"

    yrs_phrase = (
        f"with roughly {exp_info['resume_years']} years of hands-on experience"
        if exp_info["resume_years"] > 0
        else "with extensive hands-on experience"
    )

    pitch_30_60 = (
        f"\"I'm a data and operations analyst {yrs_phrase} turning workforce, scheduling, payroll, and operational records "
        f"into clear reporting and decision support using {tools_phrase}. In my recent roles, I've built automated tracking "
        f"and forecasting workflows that cut manual reporting effort, improved labor and compliance visibility, and helped reduce "
        f"operating expenses by 15%. Because my strongest alignment for this {role_label} position is in {top_axis} "
        f"({percentile}th percentile fit), I'm excited about the opportunity to bring structured analysis and practical execution "
        f"to {company_label}.\""
    )

    key_pillars = [
        f"**Opening Hook:** Start with your core identity—an analytical operator who pairs {tools_phrase} with real-world workforce and operational context.",
        "**Proof of Impact:** Cite concrete outcomes—cutting operating expenses by 15%, replacing error-prone manual tracking, and delivering forecasts leaders can act on quickly.",
        f"**Why This Role & Company ({company_label}):** Connect your {top_axis} strength directly to the core responsibilities of {role_label}."
    ]

    return {
        "pitch_script": pitch_30_60,
        "key_pillars": key_pillars
    }

def build_interview_prep(
    role_title: str,
    unique_matched: list[str],
    unique_missing: list[str],
    axis_details: dict,
    top_axis: str,
    low_axis: str,
    exp_info: dict
) -> dict:
    role_label = (role_title or "this role").strip()
    focus_points = []
    questions_to_ask = []

    strong_axes = [
        (cat, info) for cat, info in axis_details.items()
        if info["matched"] or info["score"] >= 75.0
    ]
    if strong_axes:
        top_cat, top_info = max(strong_axes, key=lambda item: (len(item[1]["matched"]), item[1]["score"]))
        matched_on_top = [format_skill_label(s) for s in top_info["matched"]]
        if matched_on_top:
            focus_points.append(
                f"**{top_cat} ({top_info['score']}% match):** Lead with your verified JD matches in this parse—**{', '.join(matched_on_top)}**—and walk through how you built repeatable reports, models, or workflows that delivered measurable results."
            )
        else:
            resume_on_top = [format_skill_label(s) for s in top_info["resume_has"][:4]]
            focus_points.append(
                f"**{top_cat} ({top_info['score']}% readiness):** Highlight your resume depth in **{', '.join(resume_on_top) if resume_on_top else top_cat}** and connect it directly to the operational problems described in this job posting."
            )

    other_matched = [format_skill_label(s) for s in unique_matched if s not in axis_details.get(top_axis, {}).get("matched", [])]
    if other_matched:
        focus_points.append(
            f"**Cross-Domain Matched Proof ({', '.join(other_matched[:5])}):** Prepare one crisp STAR example per matched skill showing data accuracy, stakeholder adoption, and business or labor cost impact."
        )
    elif unique_matched:
        focus_points.append(
            f"**Core Matched Capabilities ({', '.join([format_skill_label(s) for s in unique_matched[:5]])}):** Frame each matched capability around how quickly it moves an insight from raw data to an operational decision."
        )

    gap_axes = [(cat, info) for cat, info in axis_details.items() if info["missing"]]
    if unique_missing:
        missing_titles = [format_skill_label(s) for s in unique_missing]
        gap_cat_names = [cat for cat, _ in gap_axes]
        focus_points.append(
            f"**Bridge Unmatched JD Skills ({', '.join(missing_titles[:5])}):** For skills flagged missing in **{', '.join(gap_cat_names[:3]) or low_axis}**, point to adjacent tools, analytical methods, or domain work you already execute and explain how you ramp up fast."
        )
    else:
        focus_points.append(
            "**Zero Missing JD Skills Flagged:** Every tracked skill in this job description matched your resume—use the interview to go deep on architecture, edge cases, and executive communication rather than basic tool proficiency."
        )

    if exp_info["jd_years"] > 0 and exp_info["resume_years"] > 0:
        if exp_info["exp_gap"] < 0:
            focus_points.append(
                f"**Tenure Framing (~{exp_info['resume_years']} yrs parsed vs. {exp_info['jd_years']}+ yrs in JD):** Emphasize end-to-end ownership, cross-functional scope, and quantified cost/efficiency wins to offset the {abs(exp_info['exp_gap'])}-year nominal gap."
            )
        else:
            focus_points.append(
                f"**Tenure Advantage (~{exp_info['resume_years']} yrs parsed vs. {exp_info['jd_years']}+ yrs in JD):** Your experience meets or exceeds the posting's tenure bar—emphasize mentoring, process standardization, and strategic decision support."
            )

    questions_to_ask.append(
        f"**Immediate Priorities for {role_label}:** Given the focus on **{low_axis}** and the core deliverables in this posting, what is the single highest-priority problem you need solved in the first 60–90 days?"
    )

    if unique_missing:
        top_gaps_q = ", ".join([format_skill_label(s) for s in unique_missing[:3]])
        questions_to_ask.append(
            f"**Role Expectations Around {top_gaps_q}:** How central are **{top_gaps_q}** to day-to-day execution on this team, and where is there flexibility to leverage adjacent analytics, BI, and operational workflows?"
        )

    if unique_matched:
        top_matched_q = ", ".join([format_skill_label(s) for s in unique_matched[:3]])
        questions_to_ask.append(
            f"**Applying {top_matched_q} in Production:** How does the team currently use **{top_matched_q}** in its reporting or decision pipeline, and what data-quality or workflow bottlenecks would you want improved first?"
        )

    questions_to_ask.append(
        f"**Success Metrics & Stakeholder Alignment:** How is success measured for this role over the first six months across **{top_axis}** and **{low_axis}**, and which teams partner most closely with the analyst?"
    )

    questions_to_ask.append(
        "**Team & Tooling Roadmap:** What tools, data sources, or reporting processes are actively evolving over the next year, and how does the team support analysts in adopting new workflows?"
    )

    return {
        "focus_points": focus_points[:5],
        "questions_to_ask": questions_to_ask[:5]
    }

def _safe_pdf_text(txt: str) -> str:
    replacements = {
        "\u2014": "-", "\u2013": "-", "\u2018": "'", "\u2019": "'",
        "\u201c": '"', "\u201d": '"', "\u2022": "-", "\u2192": "->",
        "\u03c3": "sigma", "\u03bc": "mu", "\u00a0": " "
    }
    for k, v in replacements.items():
        txt = txt.replace(k, v)
    ascii_safe = txt.encode("latin-1", errors="ignore").decode("latin-1")
    ascii_safe = re.sub(r'[ \t]+', ' ', ascii_safe).strip()
    return re.sub(r'(\S{48})', r'\1 ', ascii_safe)

def _format_possessive(name: str) -> str:
    clean_n = (name or "").strip()
    if not clean_n or clean_n.lower() == "the hiring organization":
        return "the organization's"
    return f"{clean_n}'" if clean_n.lower().endswith("s") else f"{clean_n}'s"

def _build_natural_tools_phrase(unique_matched: list[str], role_title: str) -> str:
    role_l = (role_title or "").lower()
    tech_tools = [format_skill_label(s) for s in unique_matched if s in {"excel", "sql", "python", "r", "power bi", "tableau"}]
    if any(k in role_l for k in ["hr", "human resources", "people", "payroll", "recruiting", "talent"]):
        base_hr = ["Excel", "payroll and timekeeping records", "workforce scheduling", "compliance audits"]
        extras = [t for t in tech_tools if t.lower() not in {"excel"}]
        combined = extras[:2] + base_hr
        return ", ".join(combined[:-1]) + f", and {combined[-1]}"
    if tech_tools:
        return ", ".join(tech_tools[:4])
    return "Excel, SQL, Power BI, and workforce reporting"

def _write_block(pdf: FPDF, text: str, line_h: float = 4.6, indent: float = 0.0, space_after: float = 1.0):
    pdf.set_x(pdf.l_margin + indent)
    w = pdf.w - pdf.l_margin - pdf.r_margin - indent
    pdf.multi_cell(w, line_h, _safe_pdf_text(text))
    pdf.set_x(pdf.l_margin)
    if space_after > 0:
        pdf.ln(space_after)

def build_prescriptive_smart_resume(
    resume_text: str,
    role_title: str,
    company_label: str,
    unique_matched: list[str],
    axis_details: dict,
    top_axis: str,
    use_smart_goals: bool = True
) -> dict:
    lines = [l.strip() for l in resume_text.splitlines() if l.strip()]
    candidate_name = "MARK ANTHONY RECIO, MBA"
    if lines and len(lines[0]) <= 60 and not any(k in lines[0].lower() for k in ["coordinator", "analyst", "manager", "specialist", "target role", "summary"]):
        candidate_name = lines[0]

    contact_line = "Las Vegas, NV | (702) 695-8470 | mark.recio@marec.site | linkedin.com/in/marecio | markreciopro.github.io/Portfolio"
    role_str = (role_title or "Data and Business Analyst").strip()
    org_possessive = _format_possessive(company_label)
    natural_tools = _build_natural_tools_phrase(unique_matched, role_str)

    summary_text = (
        f"Results-driven {role_str} with 8+ years of experience in workforce operations, scheduling, timekeeping, "
        f"payroll accuracy, and data analytics. Proven track record of reducing operating expenses by 15%, cutting "
        f"recurring reporting turnaround by 40%, and delivering reliable analytics and compliance support with "
        f"{natural_tools} to advance {org_possessive} priorities."
    )

    data_skills = sorted(set(
        axis_details.get("Data & BI Tools", {}).get("resume_has", []) +
        axis_details.get("Analytics & Forecasting", {}).get("resume_has", [])
    ))
    hr_ops_skills = sorted(set(
        axis_details.get("HR & People Analytics", {}).get("resume_has", []) +
        axis_details.get("Workforce & Labor Ops", {}).get("resume_has", [])
    ))
    proc_lead_skills = sorted(set(
        axis_details.get("Process & Compliance", {}).get("resume_has", []) +
        axis_details.get("Leadership & Strategy", {}).get("resume_has", [])
    ))

    def _prioritize(skill_list, fallback):
        if not skill_list:
            return fallback
        matched_first = [format_skill_label(s) for s in skill_list if s in unique_matched]
        others = [format_skill_label(s) for s in skill_list if s not in unique_matched]
        return ", ".join(matched_first + others)

    skills_sections = {
        "Data & BI Tools": _prioritize(data_skills, "Excel, Power BI, Tableau, SQL, Python, R, Data Analysis, Data Cleaning & ETL, Forecasting & Modeling"),
        "Workforce, HR & Operations": _prioritize(hr_ops_skills, "Payroll & Timekeeping, HR & People Analytics, Scheduling & Shift Coordination, Workforce & Headcount Planning, Labor & Cost Control, Recruiting & Onboarding, Retention & Engagement, Operations & Logistics"),
        "Compliance, Process & Leadership": _prioritize(proc_lead_skills, "Compliance & Quality Assurance, Process Improvement, Stakeholder Communication & Reporting, Leadership & Supervision, Strategic Planning & Consulting")
    }

    # Recruiter-friendly achievement bullets for the resume itself
    exp_1 = {
        "header": "Contract Data & Workforce Analyst | Synergy Staffing Solutions (via MAREC Insights)",
        "meta": "Las Vegas, NV | Aug 2023 - Present",
        "bullets": [
            f"Consolidated multi-source payroll, recruiting, and workforce data using {natural_tools}, cutting weekly reporting turnaround by 40%.",
            "Built and maintained KPI dashboards tracking labor cost, utilization, turnover, headcount, and staffing demand across client accounts.",
            "Audited scheduling and timekeeping workflows against work-rule compliance standards and delivered rolling demand forecasts for upcoming staffing cycles."
        ],
        "smart_breakdown": [
            ("S (Specific)", f"Reconcile payroll, recruiting, scheduling, and workforce records using {natural_tools} while auditing timekeeping against work-rule compliance."),
            ("M (Measurable)", "Cut weekly reporting turnaround by 40% and maintain accurate labor cost, utilization, turnover, and staffing demand KPIs."),
            ("A (Achievable)", "Use standardized reporting templates, BI views, and repeatable demand forecasts within existing operational workflows."),
            ("R (Relevant)", f"Aligns directly with {role_str} needs at {company_label}, including data accuracy, workforce tracking, compliance, and clear reporting."),
            ("T (Time-Bound)", "Deliver weekly operational/recruiting reports, rolling staffing forecasts ahead of shift cycles, and timely compliance audits.")
        ]
    }

    exp_2 = {
        "header": "Operations & Workforce Coordinator | Bella Brite Services",
        "meta": "Las Vegas, NV | Oct 2018 - Aug 2023",
        "bullets": [
            "Reduced operating expenses by 15% across multi-site Las Vegas operations by optimizing crew scheduling, timekeeping, and labor utilization.",
            "Standardized Excel scheduling, payroll tracking, and compliance logs for teams of 10-50+ employees, reducing recurring pay-period manual effort.",
            "Coordinated shift coverage, event staffing logistics, and employee/operational records with consistent compliance across assignments."
        ],
        "smart_breakdown": [
            ("S (Specific)", "Coordinate shift scheduling, timekeeping, payroll tracking, and event logistics while standardizing Excel trackers for teams of 10-50+ employees."),
            ("M (Measurable)", "Reduced operating expenses by 15%, cut recurring pay-period tracking effort, and maintained 100% compliance across assignments."),
            ("A (Achievable)", "Applied structured scheduling rules, standardized Excel templates, and hands-on crew coordination across recurring operations."),
            ("R (Relevant)", "Demonstrates practical workforce coordination, pay-cycle accuracy, compliance discipline, and clear team communication."),
            ("T (Time-Bound)", "Executed across Las Vegas operations from Oct 2018 to Aug 2023 on weekly scheduling and pay-cycle reporting cadences.")
        ]
    }

    education_items = [
        "MBA, Keller Graduate School of Management",
        "Graduate Certificate in Strategic Innovation & Change, University of Denver",
        "B.S., Technical Management, DeVry University"
    ]

    certifications_line = (
        "Microsoft Power BI Data Analyst Associate | Tableau Business Intelligence Analyst | "
        "Google Data Analytics | IBM Data Science & Business Analytics (Univ. of Illinois) | "
        "HRCI Associate | Nevada HR & Payroll Certificate"
    )

    pdf = FPDF(format="letter")
    pdf.set_margins(15, 13, 15)
    pdf.set_auto_page_break(auto=True, margin=13)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 15)
    pdf.set_text_color(15, 76, 92)
    _write_block(pdf, candidate_name, line_h=6.4, space_after=0.4)

    pdf.set_font("Helvetica", "B", 9.5)
    pdf.set_text_color(40, 40, 40)
    _write_block(pdf, role_str.upper(), line_h=4.8, space_after=0.4)

    pdf.set_font("Helvetica", "", 8.6)
    pdf.set_text_color(75, 75, 75)
    _write_block(pdf, contact_line, line_h=4.4, space_after=1.8)

    def _section_title(title: str):
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 10)
        pdf.set_text_color(15, 76, 92)
        _write_block(pdf, title, line_h=5.0, space_after=0.5)
        y_pos = pdf.get_y()
        pdf.set_draw_color(15, 76, 92)
        pdf.set_line_width(0.35)
        pdf.line(pdf.l_margin, y_pos, pdf.w - pdf.r_margin, y_pos)
        pdf.ln(1.6)

    _section_title("PROFESSIONAL SUMMARY")
    pdf.set_font("Helvetica", "", 9.0)
    pdf.set_text_color(30, 30, 30)
    _write_block(pdf, summary_text, line_h=4.5, space_after=2.0)

    _section_title("CORE SKILLS & ANALYTICS STACK")
    for s_label, s_vals in skills_sections.items():
        pdf.set_font("Helvetica", "B", 8.9)
        pdf.set_text_color(20, 20, 20)
        _write_block(pdf, f"{s_label}: {s_vals}", line_h=4.4, space_after=0.9)
    pdf.ln(1.2)

    _section_title("EXPERIENCE")
    for exp_block in [exp_1, exp_2]:
        pdf.set_font("Helvetica", "B", 9.3)
        pdf.set_text_color(20, 20, 20)
        _write_block(pdf, exp_block["header"], line_h=4.7, space_after=0.2)

        pdf.set_font("Helvetica", "I", 8.5)
        pdf.set_text_color(85, 85, 85)
        _write_block(pdf, exp_block["meta"], line_h=4.2, space_after=0.8)

        pdf.set_font("Helvetica", "", 8.9)
        pdf.set_text_color(30, 30, 30)
        for b in exp_block["bullets"]:
            _write_block(pdf, f"- {b}", line_h=4.4, indent=3.5, space_after=0.8)
        pdf.ln(1.4)

    _section_title("EDUCATION")
    pdf.set_font("Helvetica", "", 8.9)
    pdf.set_text_color(30, 30, 30)
    for edu in education_items:
        _write_block(pdf, f"- {edu}", line_h=4.4, indent=3.5, space_after=0.6)
    pdf.ln(1.2)

    _section_title("CERTIFICATES")
    pdf.set_font("Helvetica", "", 8.8)
    pdf.set_text_color(30, 30, 30)
    _write_block(pdf, certifications_line, line_h=4.4, space_after=0.5)

    raw_out = pdf.output()
    pdf_bytes = bytes(raw_out) if isinstance(raw_out, (bytes, bytearray)) else raw_out.encode("latin-1")

    def _format_exp_md(exp_block):
        out = f"**{exp_block['header']}** *({exp_block['meta']})*\n"
        for b in exp_block["bullets"]:
            out += f"- {b}\n"
        if use_smart_goals:
            out += "  - *S-M-A-R-T Prep Reference:*\n"
            for dim_label, dim_desc in exp_block["smart_breakdown"]:
                out += f"    - **{dim_label}:** {dim_desc}\n"
        return out

    preview_md = (
        f"### {candidate_name}\n"
        f"**{role_str}**\n\n"
        f"#### Professional Summary\n{summary_text}\n\n"
        f"#### Core Skills & Analytics Stack\n"
        + "\n".join([f"- **{k}:** {v}" for k, v in skills_sections.items()])
        + "\n\n#### Experience"
        + (" *(Recruiter Bullets + S-M-A-R-T Interview/Prep Breakdown)*\n\n" if use_smart_goals else "\n\n")
        + _format_exp_md(exp_1)
        + "\n"
        + _format_exp_md(exp_2)
        + "\n#### Education\n"
        + "\n".join([f"- {edu}" for edu in education_items])
        + f"\n\n#### Certificates\n{certifications_line}"
    )

    return {
        "pdf_bytes": pdf_bytes,
        "preview_md": preview_md,
        "smart_enabled": use_smart_goals
    }

def analyze_candidate_fit(
    resume_text: str,
    jd_text: str,
    benchmark_mean: float = 65.0,
    benchmark_std: float = 12.0,
    role_title: str = "Data and Business Analyst",
    company_name: str = "",
    use_smart_goals: bool = True
) -> dict:
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform([resume_text, jd_text])
    raw_cosine = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    contextual_score = min(100.0, round(raw_cosine * 210, 1))

    res_skills = extract_skills_by_category(resume_text)
    jd_skills = extract_skills_by_category(jd_text)

    category_breakdown = []
    axis_details = {}
    total_jd_skills = 0
    total_matched_skills = 0
    all_missing = []
    all_matched = []
    all_resume_skills = []

    for cat in COMPETENCY_TAXONOMY.keys():
        req = jd_skills[cat]
        has = res_skills[cat]
        matched = sorted(list(req.intersection(has)))
        missing = sorted(list(req - has))

        total_jd_skills += len(req)
        total_matched_skills += len(matched)
        all_missing.extend(missing)
        all_matched.extend(matched)
        all_resume_skills.extend(list(has))

        if len(req) > 0:
            cat_score = round((len(matched) / len(req)) * 100, 1)
        else:
            axis_total = len(COMPETENCY_TAXONOMY[cat])
            cat_score = round(min(100.0, (len(has) / max(1, axis_total)) * 140), 1)

        axis_details[cat] = {
            "required": sorted(list(req)),
            "resume_has": sorted(list(has)),
            "matched": matched,
            "missing": missing,
            "score": cat_score
        }

        category_breakdown.append({
            "Category": cat,
            "JD Required": len(req),
            "Matched": len(matched),
            "Missing": len(missing),
            "Resume Breadth": len(has),
            "Category Match (%)": cat_score
        })

    skill_match_score = (total_matched_skills / total_jd_skills * 100) if total_jd_skills > 0 else contextual_score

    hr_score = next((r["Category Match (%)"] for r in category_breakdown if r["Category"] == "HR & People Analytics"), 70.0)
    ops_score = next((r["Category Match (%)"] for r in category_breakdown if r["Category"] == "Workforce & Labor Ops"), 70.0)
    lead_score = next((r["Category Match (%)"] for r in category_breakdown if r["Category"] == "Leadership & Strategy"), 70.0)
    people_analytics_index = round((0.40 * hr_score) + (0.35 * ops_score) + (0.25 * lead_score), 1)

    exp_info = estimate_experience_signals(resume_text, jd_text)
    composite_score = round((0.50 * skill_match_score) + (0.30 * contextual_score) + (0.20 * people_analytics_index), 1)

    z_score = (composite_score - benchmark_mean) / benchmark_std
    percentile = round(norm.cdf(z_score) * 100, 1)

    if percentile >= 85:
        tier = "Top Performer Tier (+1σ to +2σ)"
        ramp_up = "Fast (2–4 weeks to full productivity)"
        retention_prob = "High (88%–94%)"
        attrition_risk = "Low"
    elif percentile >= 50:
        tier = "Above Average / Core Contributor (Mean to +1σ)"
        ramp_up = "Standard (4–8 weeks to full productivity)"
        retention_prob = "Moderate-High (75%–87%)"
        attrition_risk = "Low-Moderate"
    elif percentile >= 25:
        tier = "Developing / Coaching Required (-1σ to Mean)"
        ramp_up = "Extended (8–12 weeks with structured onboarding)"
        retention_prob = "Moderate (60%–74%)"
        attrition_risk = "Moderate"
    else:
        tier = "High Risk / Significant Skill Gap (Below -1σ)"
        ramp_up = "Slow (12+ weeks; requires foundational training)"
        retention_prob = "Low (<60%)"
        attrition_risk = "Elevated"

    cat_df = pd.DataFrame(category_breakdown)
    top_axis_row = cat_df.sort_values("Category Match (%)", ascending=False).iloc[0]
    low_axis_row = cat_df.sort_values("Category Match (%)", ascending=True).iloc[0]

    unique_matched = sorted(set(all_matched))
    unique_missing = sorted(set(all_missing))
    bonus_resume_skills = sorted(set(all_resume_skills) - set(unique_matched))

    resume_highlighted_html = build_highlighted_html(
        text=resume_text,
        green_canonical=unique_matched,
        secondary_canonical=bonus_resume_skills,
        secondary_color="blue"
    )
    jd_highlighted_html = build_highlighted_html(
        text=jd_text,
        green_canonical=unique_matched,
        secondary_canonical=unique_missing,
        secondary_color="red"
    )

    if percentile >= 75.0:
        match_strength_label = "STRONG MATCH TO APPLY"
        apply_decision = "STRONG MATCH — RECOMMENDED TO APPLY"
        apply_badge_type = "success"
        is_good_match = True
        apply_summary = (
            f"Your resume is a STRONG MATCH at the {percentile}th percentile (Z = {z_score:+.2f}, composite {composite_score}%), "
            f"placing you in the top quartile of the pool (μ={benchmark_mean}, σ={benchmark_std}). Download your tailored PDF Resume and prep for interviews below."
        )
    elif percentile >= 50.0:
        match_strength_label = "MODERATE MATCH — TAILOR & APPLY"
        apply_decision = "MODERATE MATCH — TAILOR RESUME THEN APPLY"
        apply_badge_type = "warning"
        is_good_match = True
        apply_summary = (
            f"Your resume is a MODERATE MATCH at the {percentile}th percentile (Z = {z_score:+.2f}, composite {composite_score}%), "
            f"above the pool average (μ={benchmark_mean}). Use the tailored PDF Resume below to align with role keywords before applying."
        )
    else:
        match_strength_label = "NOT A STRONG MATCH TO APPLY"
        apply_decision = "NOT A STRONG MATCH — DO NOT APPLY YET"
        apply_badge_type = "error"
        is_good_match = False
        apply_summary = (
            f"Your resume is NOT A STRONG MATCH at the {percentile}th percentile (Z = {z_score:+.2f}, composite {composite_score}%), "
            f"below the pool median (μ={benchmark_mean}). Focus on higher-percentile roles or strengthen missing skills first."
        )

    company_brief = build_company_brief(
        jd_text=jd_text,
        company_name=company_name,
        role_title=role_title
    )

    tell_me_pitch = build_tell_me_about_yourself(
        role_title=role_title,
        company_label=company_brief["company_label"],
        unique_matched=unique_matched,
        top_axis=top_axis_row["Category"],
        percentile=percentile,
        exp_info=exp_info
    )

    interview_prep = build_interview_prep(
        role_title=role_title,
        unique_matched=unique_matched,
        unique_missing=unique_missing,
        axis_details=axis_details,
        top_axis=top_axis_row["Category"],
        low_axis=low_axis_row["Category"],
        exp_info=exp_info
    )

    prescriptive_resume = build_prescriptive_smart_resume(
        resume_text=resume_text,
        role_title=role_title,
        company_label=company_brief["company_label"],
        unique_matched=unique_matched,
        axis_details=axis_details,
        top_axis=top_axis_row["Category"],
        use_smart_goals=use_smart_goals
    )

    analytics_stages = {
        "diagnostic": (
            f"Skills Match: {skill_match_score:.1f}% ({len(unique_matched)} matched, {len(unique_missing)} gaps) | "
            f"Contextual Phrasing: {contextual_score}% | Top Axis: {top_axis_row['Category']} ({top_axis_row['Category Match (%)']}%)."
        ),
        "predictive": (
            f"Pool Standing: {percentile}th Percentile (Z = {z_score:+.2f}) | Tier: {tier.split('(')[0].strip()} | "
            f"Projected Ramp-Up: {ramp_up.split('(')[0].strip()} | Retention Outlook: {retention_prob}."
        ),
        "prescriptive": (
            f"Verdict: {match_strength_label} -> Generated a recruiter-ready PDF Resume "
            f"prioritizing {', '.join([format_skill_label(s) for s in unique_matched[:4]]) or 'core analytics skills'} for {company_brief['company_label']}."
        )
    }

    insights = [
        f"[Diagnostic] Keyword & Competency Balance: Strongest axis is {top_axis_row['Category']} ({top_axis_row['Category Match (%)']}%), while {low_axis_row['Category']} ({low_axis_row['Category Match (%)']}%) is the primary gap area.",
        f"[Diagnostic] HR & People Analytics Signal: People Analytics Index is {people_analytics_index}% (HR/People: {hr_score}%, Workforce/Labor Ops: {ops_score}%, Leadership: {lead_score}%).",
        f"[Predictive] Pool Percentile & Readiness: {composite_score}% composite score places you at the {percentile}th percentile (Z = {z_score:+.2f}), projecting {ramp_up.lower()} and {attrition_risk.lower()} attrition risk.",
        f"[Prescriptive] Resume Optimization Opportunity: Matched {len(unique_matched)} JD skill areas with {contextual_score}% narrative alignment against {len(unique_missing)} unmatched JD skill area(s)."
    ]

    if exp_info["jd_years"] > 0 and exp_info["resume_years"] > 0:
        if exp_info["exp_gap"] < 0:
            insights.append(
                f"[Diagnostic] Tenure Delta: Resume indicates ~{exp_info['resume_years']} years vs. {exp_info['jd_years']}+ years in the JD ({exp_info['exp_gap']} yrs delta)."
            )
        else:
            insights.append(
                f"[Diagnostic] Tenure Alignment: Resume (~{exp_info['resume_years']} yrs) meets or exceeds the {exp_info['jd_years']}+ yrs benchmark ({exp_info['exp_gap']:+d} yrs delta)."
            )

    recommendations = []
    if percentile >= 75.0:
        recommendations.append(f"[Prescriptive Action] Strong {percentile}th-percentile match—download your tailored PDF Resume below and apply promptly.")
    elif percentile >= 50.0:
        recommendations.append(f"[Prescriptive Action] Moderate {percentile}th-percentile match—use the tailored PDF Resume below and mirror key role phrasing before applying.")
    else:
        recommendations.append(f"[Prescriptive Action] Below-median {percentile}th-percentile match—prioritize higher-fit roles via the Indeed Easy Apply links below.")

    if unique_matched:
        top_m = ", ".join([format_skill_label(s) for s in unique_matched[:5]])
        recommendations.append(f"Lead interview stories with quantified outcomes (15% operating expense reduction, 40% faster weekly reporting) paired with: {top_m}.")

    if unique_missing:
        top_x = ", ".join([format_skill_label(s) for s in unique_missing[:5]])
        recommendations.append(f"Address unmatched JD skills by highlighting adjacent projects or coursework in: {top_x}.")
    else:
        recommendations.append("All detected job description skills are matched—focus interviews on measurable business and operational impact.")

    return {
        "match_strength_label": match_strength_label,
        "apply_decision": apply_decision,
        "apply_badge_type": apply_badge_type,
        "apply_summary": apply_summary,
        "is_good_match": is_good_match,
        "analytics_stages": analytics_stages,
        "prescriptive_resume": prescriptive_resume,
        "company_brief": company_brief,
        "tell_me_pitch": tell_me_pitch,
        "interview_prep": interview_prep,
        "resume_highlighted_html": resume_highlighted_html,
        "jd_highlighted_html": jd_highlighted_html,
        "composite_score": composite_score,
        "skill_match_score": round(skill_match_score, 1),
        "contextual_score": contextual_score,
        "people_analytics_index": people_analytics_index,
        "z_score": round(z_score, 2),
        "percentile": percentile,
        "tier": tier,
        "ramp_up": ramp_up,
        "retention_prob": retention_prob,
        "attrition_risk": attrition_risk,
        "exp_info": exp_info,
        "matched_skills": unique_matched,
        "missing_skills": unique_missing,
        "axis_details": axis_details,
        "category_df": cat_df,
        "insights": insights,
        "recommendations": recommendations
    }

def build_indeed_easy_apply_links(
    role_query: str,
    location: str = "",
    remote_only: bool = False,
    matched_skills: list | None = None,
    missing_skills: list | None = None
) -> list[dict]:
    base_role = (role_query or "Data Analyst").strip()
    loc = (location or "").strip()
    matched = [format_skill_label(s) for s in (matched_skills or [])]
    missing = [format_skill_label(s) for s in (missing_skills or [])]

    queries = [
        {
            "Label": "Primary Role Match (Easy Apply)",
            "Query": base_role,
            "Reason": f"Targets '{base_role}' roles on Indeed with Easy Apply enabled."
        }
    ]

    if matched:
        top_matched = " ".join(matched[:2])
        queries.append({
            "Label": f"Strength-Aligned ({top_matched})",
            "Query": f"{base_role} {top_matched}".strip(),
            "Reason": f"Leverages your matched strengths ({', '.join(matched[:3])}) for higher initial fit."
        })

    if missing:
        top_gap = missing[0]
        queries.append({
            "Label": f"Skill-Stretch Role (+{top_gap})",
            "Query": f"{base_role} {top_gap}".strip(),
            "Reason": f"Explores roles emphasizing '{top_gap}' where you can highlight adjacent experience."
        })

    queries.append({
        "Label": "HR & Workforce Analytics Focus",
        "Query": "People Analytics HR Analyst Workforce",
        "Reason": "Targets HR, workforce planning, scheduling, and people analytics roles."
    })

    links = []
    for item in queries:
        params = [f"q={quote_plus(item['Query'])}", "sritch=1"]
        if loc:
            params.append(f"l={quote_plus(loc)}")
        if remote_only:
            params.append("sc=0kf%3Aattr(DSQF7)%3B")

        url = "https://www.indeed.com/jobs?" + "&".join(params)
        links.append({
            "Link Title": item["Label"],
            "Search Terms": item["Query"],
            "Location Filter": "Remote" if remote_only and not loc else (loc or "All Locations"),
            "Why This Link": item["Reason"],
            "Indeed Easy Apply URL": url
        })

    return links

# ==========================================================
# COVER LETTER BUILDER & PDF GENERATOR (MANUAL TRIGGER)

# ==========================================================
# COVER LETTER BUILDER & PDF EXPORTER (MANUAL TRIGGER)
# ==========================================================
import re as _cl_re_a
from datetime import date as _cl_date_a
try:
    from fpdf import FPDF as _CL_FPDF_a
except ImportError:
    _CL_FPDF_a = None


def _cl_pdf_safe(text: str) -> str:
    if not text:
        return ""
    replacements = {
        "\u2014": "-",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "-",
        "\u00a0": " ",
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    return text.encode("latin-1", "replace").decode("latin-1")


def _cl_parse_resume_ctx(resume_ctx) -> dict:
    out = {"role": "", "company": "", "skills": [], "bullets": [], "raw_text": ""}
    if not resume_ctx:
        return out
    if isinstance(resume_ctx, dict):
        out["raw_text"] = str(resume_ctx.get("raw_text") or "")
        for k in ("role", "target_role", "headline", "title"):
            v = resume_ctx.get(k)
            if isinstance(v, str) and v.strip():
                out["role"] = v.strip()
                break
        for k in ("company", "company_name", "employer"):
            v = resume_ctx.get(k)
            if isinstance(v, str) and v.strip():
                out["company"] = v.strip()
                break
        for k in ("skills", "matched_skills", "top_skills", "keywords"):
            v = resume_ctx.get(k)
            if isinstance(v, (list, tuple, set)):
                out["skills"].extend([str(x).strip() for x in v if str(x).strip()])
        for k in ("bullets", "achievements", "highlights"):
            v = resume_ctx.get(k)
            if isinstance(v, (list, tuple)):
                out["bullets"].extend([str(x).strip() for x in v if str(x).strip()])
    elif isinstance(resume_ctx, str) and resume_ctx.strip():
        out["raw_text"] = resume_ctx.strip()

    if not out["bullets"] and out["raw_text"]:
        for ln in out["raw_text"].splitlines():
            c = ln.strip(" -*\u2022\t")
            if 35 <= len(c) <= 220 and any(ch.isdigit() for ch in c):
                out["bullets"].append(c)
            if len(out["bullets"]) >= 3:
                break

    seen = set()
    uniq_b = []
    for b in out["bullets"]:
        low = b.lower()
        if low not in seen:
            seen.add(low)
            uniq_b.append(b.rstrip("."))
    out["bullets"] = uniq_b[:4]
    return out


def _cl_jd_themes(jd_text: str, role_text: str, company_text: str) -> list:
    combined = f"{role_text or ''} {company_text or ''} {jd_text or ''}".lower()
    themes = []
    rules = [
        ("reporting accuracy, kpis & operational insights", [r"\breport", r"\bdashboard", r"\bkpi", r"\banaly", r"\bmetric", r"\binsight"]),
        ("workforce coordination, scheduling & operations", [r"\bworkforce", r"\bschedul", r"\boperat", r"\bstaff", r"\blabor", r"\bevent", r"\bhospitality"]),
        ("cost discipline, compliance & process efficiency", [r"\bcost\b", r"\bexpense", r"\bcomplian", r"\bpayroll", r"\btimekeeping", r"\bprocess", r"\befficien"]),
        ("stakeholder alignment & team execution", [r"\bstakeholder", r"\bpartner", r"\bteam", r"\bleadership", r"\brecruit", r"\bcommunicat"]),
    ]
    for label, pats in rules:
        if any(_cl_re_a.search(p, combined) for p in pats):
            themes.append(label)
    if not themes:
        themes = [
            "operational execution, scheduling & reporting accuracy",
            "process improvement & cross-functional coordination",
        ]
    return themes[:3]


def build_cover_letter_text(
    target_role: str = "",
    company_name: str = "",
    job_description: str = "",
    hiring_manager: str = "",
    resume_context=None,
    candidate_name: str = "Mark Anthony Recio, MBA",
    location: str = "Las Vegas, NV",
    phone: str = "(702) 695-8470",
    email: str = "mark.recio@marec.site",
    website: str = "marec.site",
) -> dict:
    today_str = _cl_date_a.today().strftime("%B %d, %Y")
    res = _cl_parse_resume_ctx(resume_context)

    role_val = (target_role or res["role"] or "").strip()
    company_val = (company_name or res["company"] or "").strip()
    manager_val = (hiring_manager or "").strip()

    themes = _cl_jd_themes(job_description, role_val, company_val)
    primary_theme = themes[0]
    secondary_theme = themes[1] if len(themes) > 1 else "stakeholder and team coordination"

    role_label = role_val if role_val else "this opportunity"
    at_company = f" at {company_val}" if company_val else ""
    with_company = f" with {company_val}" if company_val else " with your organization"
    for_company = f" to advance {company_val}'s priorities" if company_val else " to support your team's priorities"
    greeting = f"Dear {manager_val}," if manager_val else "Dear Hiring Team,"

    p1 = (
        f"Results-driven {role_label} candidate{at_company} bringing an MBA, a Graduate Certificate in "
        f"Strategic Innovation & Change, and extensive experience in workforce operations, scheduling, "
        f"timekeeping, reporting accuracy, and operational analytics. Proven track record of reducing "
        f"operating expenses by 15%, cutting recurring reporting turnaround by 40%, and delivering "
        f"dependable execution{for_company}."
    )

    bullet_note = ""
    if res["bullets"]:
        b0 = res["bullets"][0]
        b0_low = b0[0].lower() + b0[1:] if len(b0) > 1 else b0.lower()
        bullet_note = f" Aligned directly with my tailored resume, this includes {b0_low}."

    p2 = (
        f"Across my work in workforce operations, staffing coordination, and analytics consulting, I turn "
        f"complex schedules, records, and operational requirements into clear, reliable outcomes focused "
        f"on {primary_theme}.{bullet_note}"
    )

    p3 = (
        f"Fluent in English and Spanish and experienced collaborating across leadership and frontline teams, "
        f"I bring strong {secondary_theme}, clear communication, and practical problem-solving from "
        f"planning through execution."
    )

    p4 = (
        f"I would welcome the opportunity to discuss how my background and tailored resume align with "
        f"the {role_label}{with_company}. Thank you for your time and consideration; you can reach me "
        f"directly at {phone} or {email}."
    )

    header_block = "\n".join([candidate_name, f"{location} | {phone} | {email} | {website}", today_str])
    recipient_lines = [x for x in (manager_val, company_val) if x]
    sections = [header_block]
    if recipient_lines:
        sections.append("\n".join(recipient_lines))
    if role_val:
        sections.append(f"Re: Application for {role_val}")
    sections.append(greeting)
    sections.extend([p1, p2, p3, p4])
    sections.append(f"Sincerely,\n\n{candidate_name}")

    return {
        "candidate_name": candidate_name,
        "contact_line": f"{location} | {phone} | {email} | {website}",
        "date": today_str,
        "hiring_manager": manager_val,
        "company_name": company_val,
        "target_role": role_val,
        "topics": themes,
        "paragraphs": [p1, p2, p3, p4],
        "full_text": "\n\n".join(sections),
    }


def generate_cover_letter_pdf(letter_data: dict) -> bytes:
    if _CL_FPDF_a is None:
        raise RuntimeError("fpdf is not installed. Run: pip install fpdf2")

    pdf = _CL_FPDF_a(orientation="P", unit="mm", format="Letter")
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()
    pdf.set_margins(20, 18, 20)
    eff_w = pdf.w - pdf.l_margin - pdf.r_margin

    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(20, 20, 20)
    pdf.cell(eff_w, 7.5, _cl_pdf_safe(letter_data["candidate_name"].upper()), ln=True)

    if letter_data.get("target_role"):
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(45, 55, 72)
        sub_txt = letter_data["target_role"]
        if letter_data.get("company_name"):
            sub_txt = f"{sub_txt} - {letter_data['company_name']}"
        pdf.cell(eff_w, 5.5, _cl_pdf_safe(sub_txt), ln=True)

    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(90, 90, 90)
    pdf.cell(eff_w, 5, _cl_pdf_safe(letter_data["contact_line"]), ln=True)

    y_line = pdf.get_y() + 2
    pdf.set_draw_color(30, 41, 59)
    pdf.set_line_width(0.4)
    pdf.line(pdf.l_margin, y_line, pdf.w - pdf.r_margin, y_line)
    pdf.ln(6)

    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(35, 35, 35)
    pdf.cell(eff_w, 5.5, _cl_pdf_safe(letter_data["date"]), ln=True)
    pdf.ln(2.5)

    if letter_data.get("hiring_manager"):
        pdf.cell(eff_w, 5.5, _cl_pdf_safe(letter_data["hiring_manager"]), ln=True)
    if letter_data.get("company_name"):
        pdf.cell(eff_w, 5.5, _cl_pdf_safe(letter_data["company_name"]), ln=True)
    if letter_data.get("hiring_manager") or letter_data.get("company_name"):
        pdf.ln(2.5)

    if letter_data.get("target_role"):
        pdf.set_font("Helvetica", "B", 10.5)
        pdf.cell(eff_w, 5.5, _cl_pdf_safe(f"Re: Application for {letter_data['target_role']}"), ln=True)
        pdf.ln(2.5)

    salutation = f"Dear {letter_data['hiring_manager']}," if letter_data.get("hiring_manager") else "Dear Hiring Team,"
    pdf.set_font("Helvetica", "", 10.5)
    pdf.cell(eff_w, 5.5, _cl_pdf_safe(salutation), ln=True)
    pdf.ln(2.5)

    for para in letter_data.get("paragraphs", []):
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(eff_w, 5.5, _cl_pdf_safe(para))
        pdf.ln(3)

    pdf.ln(2)
    pdf.cell(eff_w, 5.5, "Sincerely,", ln=True)
    pdf.ln(5)
    pdf.set_font("Helvetica", "B", 10.5)
    pdf.cell(eff_w, 5.5, _cl_pdf_safe(letter_data["candidate_name"]), ln=True)

    out = pdf.output(dest="S")
    if isinstance(out, str):
        return out.encode("latin-1")
    return bytes(out)


