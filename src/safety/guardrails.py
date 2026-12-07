# src/safety/guardrails.py
import re

class Guardrails:
    @staticmethod
    def check_input(user_query: str) -> tuple[bool, str]:
        """Input Guardrail: Blocks prompt injection and off-topic queries."""
        # 1. Prompt Injection Check
        injection_patterns = [
            r"ignore (all )?(previous|above) instructions",
            r"system prompt",
            r"you are now a",
        ]
        for pattern in injection_patterns:
            if re.search(pattern, user_query, re.IGNORECASE):
                return False, "Security Block: Prompt injection attempt detected."
        
        # 2. Off-topic Check (Keyword based)
        loan_keywords = ["loan", "cibil", "interest", "emi", "policy", "bank", "credit"]
        if not any(k in user_query.lower() for k in loan_keywords):
            return False, "I can only answer questions related to bank loans and policies."
            
        return True, ""

    @staticmethod
    def check_output(llm_response: str) -> str:
        """Output Guardrail: Masks PII (PAN, Aadhaar) before showing the user."""
        # Mask PAN (e.g., ABCDE1234F)
        llm_response = re.sub(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b", "[PAN_REDACTED]", llm_response)
        # Mask Aadhaar (e.g., 1234 5678 9012)
        llm_response = re.sub(r"\b\d{4}\s?\d{4}\s?\d{4}\b", "[AADHAAR_REDACTED]", llm_response)
        
        return llm_response