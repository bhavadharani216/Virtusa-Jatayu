"""Generate the synthetic HR demonstration dataset for TruthGuard.

Includes:
1. Resolved conflict example (10 vs 15 vs 12 leave days; Revision v2 supersedes Policy v1).
2. Unresolved conflict example (two authoritative policies with conflicting meal allowances).
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import get_settings

SAMPLE_DOCUMENTS: dict[str, str] = {
    "HR_Policy_v1.txt": """HR Leave Carry-Forward Policy
Document Type: Official Policy
Version: v1
Publication Date: January 2025
Effective Date: January 1, 2025
Issued By: Human Resources Department
Applies To: All full-time employees

Section 4.2 - Annual Leave Carry-Forward
Employees can carry forward 10 leave days into the next calendar year.
Unused leave beyond 10 days expires on December 31 unless approved by HR.
""",
    "HR_FAQ.txt": """Human Resources Frequently Asked Questions (FAQ)
Document Type: Informational FAQ
Version: v1
Publication Date: February 2025
Effective Date: February 1, 2025
Issued By: Employee Helpdesk
Applies To: All employees

Q: How many unused leave days can I carry forward to next year?
A: Employees can carry forward 15 leave days at the end of the year.
Please contact HR Operations for leave balance inquiries.
""",
    "HR_Policy_Revision_v2.txt": """HR Leave Carry-Forward Policy - Revision v2
Document Type: Policy Revision
Version: v2
Publication Date: March 2025
Effective Date: March 1, 2025
Issued By: Human Resources Department
Applies To: All full-time employees
Supersedes: HR Policy v1

Section 4.2 - Revised Annual Leave Carry-Forward
Employees can carry forward 12 leave days into the next calendar year.
This revision explicitly supersedes HR Policy v1 dated January 2025.
""",
    "Travel_Expense_Policy_Global.txt": """Global Corporate Travel Expense Policy
Document Type: Official Policy
Version: v1
Publication Date: February 2025
Effective Date: February 1, 2025
Issued By: Finance & Travel Compliance
Applies To: All employees

Section 3.1 - Domestic Business Travel Meals
Employees on domestic business travel may claim a daily meal allowance of up to $60 per day.
Itemized receipts must be submitted within 14 days of trip completion.
""",
    "Travel_Reimbursement_Policy_Corp.txt": """Corporate Travel Reimbursement Standard
Document Type: Official Policy
Version: v1
Publication Date: February 2025
Effective Date: February 1, 2025
Issued By: Corporate Accounting Office
Applies To: All employees

Section 2.4 - Domestic Meal Reimbursement Cap
Employees on domestic business travel are reimbursed up to $45 per day for meals.
Claims exceeding $45 per day require VP Finance sign-off prior to reimbursement.
""",
}


def create_sample_documents(output_dir: Path | None = None) -> list[Path]:
    """Write synthetic HR policy documents to data/sample_documents/."""
    settings = get_settings()
    target_dir = output_dir or settings.sample_docs_dir
    target_dir.mkdir(parents=True, exist_ok=True)

    created_paths: list[Path] = []
    for filename, content in SAMPLE_DOCUMENTS.items():
        path = target_dir / filename
        path.write_text(content.strip() + "\n", encoding="utf-8")
        created_paths.append(path)

    return created_paths


if __name__ == "__main__":
    paths = create_sample_documents()
    print(f"Created {len(paths)} sample documents in {paths[0].parent}:")
    for p in paths:
        print(f"  - {p.name}")
