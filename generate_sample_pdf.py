"""
Script to create sample company_policy.pdf document for RAG testing.
"""
import os
import fitz  # PyMuPDF

def generate_pdf():
    project_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(project_dir, "data")
    os.makedirs(data_dir, exist_ok=True)
    pdf_path = os.path.join(data_dir, "company_policy.pdf")

    doc = fitz.open()

    # Page 1
    page1 = doc.new_page()
    p1_text = """ACME GLOBAL SOLUTIONS - EMPLOYEE HANDBOOK & COMPANY POLICY
Effective Date: January 1, 2025

SECTION 1: WORKING HOURS & ANNUAL LEAVE
Standard Working Hours: Standard working hours are 9:00 AM to 5:00 PM EST, Monday through Friday, totaling 40 hours per week.
Annual Leave Policy: All full-time employees are entitled to 18 days of paid annual leave per calendar year. Annual leave requests must be submitted at least 2 weeks in advance through the HR portal.
Probation Period: All newly hired full-time employees undergo a mandatory 90-day probation period starting on their first date of employment. Performance reviews are conducted at 30, 60, and 90 days.
"""
    rect = fitz.Rect(50, 50, 550, 750)
    page1.insert_textbox(rect, p1_text, fontsize=11)

    # Page 2
    page2 = doc.new_page()
    p2_text = """SECTION 2: REMOTE WORK & EXPENSE REIMBURSEMENT
Remote Work Policy: Hybrid employees may work remotely up to 2 days per week (Tuesdays and Thursdays) with prior manager approval. Full-time remote work arrangements require executive approval from department directors.
Home Office Stipend: Eligible full-time employees receive a one-time home office setup reimbursement of up to $500 after successfully completing their 90-day probation period.
Expense Reimbursement: All business-related travel and equipment expenses exceeding $50 require prior supervisor authorization. Itemized receipts must be submitted within 30 days of purchase for approval and reimbursement.
"""
    page2.insert_textbox(rect, p2_text, fontsize=11)

    # Page 3
    page3 = doc.new_page()
    p3_text = """SECTION 3: CODE OF CONDUCT & HEALTH BENEFITS
Code of Conduct: Acme Global Solutions maintains a strict zero-tolerance policy against workplace harassment, discrimination, and unauthorized disclosure of confidential company information.
Health Insurance: Health insurance benefits coverage begins on the 1st day of the calendar month following 30 days of continuous employment.
Parental Leave: Primary caregivers receive 12 weeks of fully paid parental leave, while secondary caregivers receive 4 weeks of fully paid parental leave following the birth or adoption of a child.
"""
    page3.insert_textbox(rect, p3_text, fontsize=11)

    doc.save(pdf_path)
    doc.close()
    print(f"Sample PDF created successfully at: {pdf_path}")

if __name__ == "__main__":
    generate_pdf()
