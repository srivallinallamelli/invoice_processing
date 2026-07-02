import json
import pdfplumber
from openai import OpenAI
from pydantic import BaseModel
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, LLMTestCaseParams

class Invoice(BaseModel):
    date: str
    name: str
    total: float
    taxes: float
    country: str

doc_path = input("Enter the path to the invoice PDF: ")
gt_path = input("Enter the path to the ground truth JSON file: ")

with pdfplumber.open(doc_path) as pdf:
    text = "\n".join(page.extract_text() or "" for page in pdf.pages)

print(text)

prompt = f"""
Extract the following information from the invoice text:
(date, name, total, taxes, country)

Return it in JSON format.

Invoice Text:
{text}
"""

client = OpenAI()

models = {
    "gpt-4o": "gpt-4o",
    "gpt-4o-mini": "gpt-4o-mini"
}

preds = {}

for model_name in models.values():

    response = client.beta.chat.completions.parse(
        model=model_name,
        messages=[
            {"role": "user", "content": prompt}
        ],
        response_format=Invoice
    )

    parsed = response.choices[0].message.parsed

    preds[model_name] = parsed

    print(parsed)

with open(gt_path, "r") as f:
    gt_data = json.load(f)

gt = Invoice(**gt_data)

metric = GEval(
    name="field-accuracy",
    criteria="""
    Evaluate how correctly the data model is filled.
    Formatting is irrelevant.
    The truth/content matters.
    Divide correctly filled fields by total fields.
    """,
    threshold=0.8,
    evaluation_params=[
        LLMTestCaseParams.EXPECTED_OUTPUT,
        LLMTestCaseParams.ACTUAL_OUTPUT
    ],
)

scores = {}

for m, p in preds.items():

    test_case = LLMTestCase(
        input=text,
        expected_output=gt.model_dump_json(),
        actual_output=p.model_dump_json(),
    )

    metric.measure(test_case)

    scores[m] = metric.score

print("\nG-Eval Scores:")

for name, sc in scores.items():
    print(f"{name} Score: {sc:.3f}")