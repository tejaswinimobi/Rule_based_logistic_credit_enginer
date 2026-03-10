from pydantic import BaseModel


class CreditInput(BaseModel):

    age: float
    total_dependents: int
    monthly_income: float
    monthly_installments: float
    monthly_saving: float
    industry_risk: float

    device: str
    currency: str
    gender: str
    city: str
    cc_code: str

    marital_status: str
    highest_education: str
    employee_type: str
    industry: str
    industry_segment: str