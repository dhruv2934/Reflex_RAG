
from ..workflow.state import GraphState
from ..logger import logger
from ..core.prompts import issup_prompt
from ..core.schemas import SupportVerification


def is_supported(state: GraphState, *, support_verifier_llm) -> dict:
    """
    Evaluates whether the generated answer is
    supported by the formatted context.
    """

    logger.debug("--- EVALUATING ANSWER SUPPORT LEVEL ---")

    question = state["question"]
    answer = state["answer"]
    context = state.get("context", "")

    formatted_prompt = issup_prompt.format_prompt(
        question=question,
        answer=answer,
        context=context
    )

    result: SupportVerification = (
        support_verifier_llm.invoke(formatted_prompt)
    )

    logger.debug(f"Support Level: {result.issup}")
    logger.debug(f"Evidence gathered: {result.evidence}")

    return {
        "issup": result.issup,
        "evidence": result.evidence
    }
