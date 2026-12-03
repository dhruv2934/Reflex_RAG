from ..workflow.state import GraphState
from ..logger import logger
from ..core.prompts import isuse_prompt
from ..core.schemas import UsefulnessEvaluation


def assess_usefulness(state: GraphState, *, usefulness_verifier_llm) -> dict:
    """
    Evaluates whether the generated answer is helpful and directly answers the core question.
    """
    logger.debug("--- ASSESSING ANSWER USEFULNESS ---")
    question = state["question"]
    answer = state["answer"]

    # Format and invoke the structured evaluation LLM
    formatted_prompt = isuse_prompt.format_prompt(question=question, answer=answer)
    result: UsefulnessEvaluation = usefulness_verifier_llm.invoke(formatted_prompt)

    logger.debug(f"Usefulness Level: {result.is_use}")
    logger.debug(f"Reason: {result.reason}")

    return {
        "is_use": result.is_use,
        "use_reason": result.reason
    }
