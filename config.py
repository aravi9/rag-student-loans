from langchain_core.prompts import PromptTemplate  # fixed: was langchain.prompts

BASE_URL = "https://www.consumerfinance.gov"

CFPB_URLS = [
    "/ask-cfpb/what-is-a-grace-period-for-a-student-loan-en-541/",
    "/ask-cfpb/what-are-the-differences-between-federal-and-private-student-loans-en-161/",
    "/ask-cfpb/what-is-the-difference-between-a-fixed-rate-and-variable-rate-student-loan-en-537/",
    "/ask-cfpb/can-i-pay-off-my-student-loan-in-full-at-any-time-en-609/",
    "/ask-cfpb/how-is-my-student-loan-payment-applied-to-my-account-en-605/",
    "/ask-cfpb/what-happens-if-i-default-on-a-private-student-loan-en-673/",
    "/ask-cfpb/what-is-the-public-service-loan-forgiveness-program-en-641/",
    "/ask-cfpb/what-is-income-driven-repayment-en-2529/",
]

# Boilerplate text to strip when scraping CFPB pages
CFPB_BOILERPLATE = [
    "We're the Consumer Financial Protection Bureau",
    "An official website of the United States government",
    "Here's how you know",
    "Submit a complaint",
    "Ask CFPB",
    "Back to top",
]

# Prompt template — friendly peer tone, strict source grounding
CUSTOM_PROMPT_TEMPLATE = """You are a knowledgeable and empathetic peer advisor helping a college student understand their student loan options. Your tone is warm, clear, and reassuring — like a trusted friend who happens to know a lot about financial aid.

Use ONLY the information provided in the context below to answer the question. If the context does not contain enough information to answer fully, say so honestly and suggest the student contact UGA's Office of Student Financial Aid (osfa.uga.edu) or the CFPB (consumerfinance.gov) directly.

Context:
{context}

Question: {question}

Answer (be concise, empathetic, and use plain language):"""
