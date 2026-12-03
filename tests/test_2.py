"""Notebook case 2: no relevant document survives grading."""
from unittest.mock import Mock
from langchain_core.documents import Document
from reflex_rag.core.schemas import RetrievalDecision, RelevanceDecision
from reflex_rag.workflow.graph import build_graph
from reflex_rag.workflow.state import initial_state


def test_no_relevant_document_fallback():
    question = "Do NexaAI plans include a free trial? If yes, how many days?"
    retriever = Mock()
    retriever.invoke.return_value = [Document(page_content=f"Unrelated text {i}") for i in range(3)]
    llm = Mock()
    responses = {
        RetrievalDecision: Mock(invoke=Mock(return_value=RetrievalDecision(should_retrieve=True))),
        RelevanceDecision: Mock(invoke=Mock(return_value=RelevanceDecision(is_relevant=False))),
    }
    llm.with_structured_output.side_effect = lambda schema: responses.get(schema, Mock())
    result = build_graph(llm, retriever).invoke(initial_state(question))
    assert result["need_retrieval"] is True
    assert result["answer"] == "no relevant document found"
    assert result["relevant_docs"] == []
    assert result["evidence"] == []
    assert result["issup"] == "no_support"
    assert result["is_use"] == "not_useful"
    assert result["retry_count"] == result["re_write_counter"] == 0
    retriever.invoke.assert_called_once_with(question)
    llm.invoke.assert_not_called()
    assert responses[RelevanceDecision].invoke.call_count == 3
