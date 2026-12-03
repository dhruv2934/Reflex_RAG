"""Notebook case 1: successful grounded retrieval."""
from types import SimpleNamespace
from unittest.mock import Mock
from langchain_core.documents import Document
from reflex_rag.core.schemas import RetrievalDecision, RelevanceDecision, SupportVerification, UsefulnessEvaluation
from reflex_rag.workflow.graph import build_graph
from reflex_rag.workflow.state import initial_state


def test_successful_grounded_retrieval():
    question = "How many employees does NexaAI have and where is the headquarters?"
    evidence = ["Headquarters: Bengaluru, India", "Employees: 85+"]
    expected = "NexaAI has 85+ employees and its headquarters is in Bengaluru, India."
    retriever = Mock()
    retriever.invoke.return_value = [Document(page_content="\n".join(evidence)), Document(page_content="Unrelated A"), Document(page_content="Unrelated B")]
    llm = Mock()
    responses = {
        RetrievalDecision: Mock(invoke=Mock(return_value=RetrievalDecision(should_retrieve=True))),
        RelevanceDecision: Mock(invoke=Mock(side_effect=[RelevanceDecision(is_relevant=x) for x in (True, False, False)])),
        SupportVerification: Mock(invoke=Mock(return_value=SupportVerification(issup="fully_supported", evidence=evidence))),
        UsefulnessEvaluation: Mock(invoke=Mock(return_value=UsefulnessEvaluation(is_use="useful", reason="Both details answered."))),
    }
    llm.with_structured_output.side_effect = lambda schema: responses.get(schema, Mock())
    llm.invoke.return_value = SimpleNamespace(content=expected)
    result = build_graph(llm, retriever).invoke(initial_state(question))
    assert result["need_retrieval"] is True
    assert result["answer"] == expected
    assert result["issup"] == "fully_supported"
    assert result["is_use"] == "useful"
    assert result["evidence"] == evidence
    assert len(result["relevant_docs"]) == 1
    assert result["retry_count"] == result["re_write_counter"] == 0
    retriever.invoke.assert_called_once_with(question)
    llm.invoke.assert_called_once()
