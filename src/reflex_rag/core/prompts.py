"""Original notebook prompt templates, centralized for maintainability."""
from langchain_core.prompts import ChatPromptTemplate

router_system_prompt = (
    "You are an expert routing assistant for NexaAI Solutions corporate knowledge. "
    "Your job is to determine whether the user query requires retrieving specific context "
    "from corporate documents (e.g., policies, product pricing, company profile) to be answered reliably, "
    "or if the query can be answered directly (such as general greetings, simple pleasantries, or general knowledge). "
    "Reply strictly in the requested structured schema with should_retrieve as True or False."
)

router_prompt = ChatPromptTemplate.from_messages([
    ("system", router_system_prompt),
    ("human", "User Query: {question}")
])

direct_generation_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are NexaAI Solutions' professional assistant. Answer the user's question directly, politely, and cleanly. No corporate documents are needed for this response."),
    ("human", "{question}")
])

relevance_system_prompt = (
    "You are an expert quality assurance assistant judging the relevance of a retrieved corporate document chunk to a user's question. "
    "Analyze the context chunk carefully. If it contains any information that helps answer the question, "
    "respond with is_relevant as True. Otherwise, respond with is_relevant as False. Do not write explanations, return strictly the JSON matching the schema."
)

relevance_prompt = ChatPromptTemplate.from_messages([
    ("system", relevance_system_prompt),
    ("human", "User Question: {question}\n\nRetrieved Document Context:\n{context}")
])

rag_generation_prompt = ChatPromptTemplate.from_messages([
    ("system", (
        "You are a business RAG assistant. Answer the user's question ONLY using the provided context. "
        "Do not invent anything new, and do not use any outside or general knowledge. "
        "If the provided context does not contain enough information or the required details to answer the question, "
        "reply strictly with: 'no relevant document found'."
    )),
    ("human", "User Question: {question}\n\nProvided Context:\n{context}")
])

issup_system_prompt = (
    "You are an expert factual verification assistant analyzing if a generated answer is supported by the provided context.\n\n"
    "Evaluate the output using the following definitions:\n"
    "- 'fully_supported': Every claim made in the generated answer is directly, explicitly, and completely backed by the facts present in the context.\n"
    "- 'partially_supported': Some claims in the generated answer are supported by the context, but other claims are missing, extrapolated, or not covered in the context.\n"
    "- 'no_support': The generated answer contains claims that have no backing in the context, contradicts the context, or if the answer states no relevant document found because the context was empty.\n\n"
    "Return your evaluation and extract the list of exact sentences/phrases from the context as evidence. "
    "Return strictly the structured output."
)

issup_prompt = ChatPromptTemplate.from_messages([
    ("system", issup_system_prompt),
    ("human", "User Question: {question}\n\nGenerated Answer: {answer}\n\nProvided Context:\n{context}")
])

isuse_system_prompt = (
    "You are an expert quality assessment assistant judging the usefulness of a generated answer for a given user question.\n\n"
    "Evaluate the output using the following rules:\n"
    "- Tag as 'useful': The answer directly, specifically, and clearly answers the user's question or provides the precise information requested.\n"
    "- Tag as 'not_useful': The answer is generic (e.g., stating 'no relevant document found'), completely off-topic, or only provides general/related background without answering the core question or the specific ask.\n\n"
    "Provide your final evaluation ('useful' or 'not_useful') and write a clear explanation of your decision as the reason."
)

isuse_prompt = ChatPromptTemplate.from_messages([
    ("system", isuse_system_prompt),
    ("human", "User Question: {question}\n\nGenerated Answer: {answer}")
])

re_write_system_template = (
    "You are an expert query optimizer assistant specializing in enterprise semantic search over corporate PDF documents.\n"
    "Your job is to rewrite the user's question into a highly optimized query for vector database retrieval.\n\n"
    "Strict Rules:\n"
    "1. Keep the rewritten query short, concise, and highly effective.\n"
    "2. Preserve key business entities, product terms, and specific nouns.\n"
    "3. Remove conversational filler words (e.g., 'can you tell me', 'do you know if', 'please', 'is there a way').\n"
    "4. Do NOT attempt to answer the question yourself under any circumstance.\n"
    "5. Ensure the rewritten query focus on the core semantic concepts of the user's information need.\n"
    "6. Do not include any JSON wrapping or markdown formatting in your query content.\n\n"
    "Example:\n"
    "Original: 'Hey, I wanted to know what is the exact pricing model for the enterprise plan of NexaAI?'\n"
    "Rewritten: 'NexaAI enterprise plan exact pricing model'\n\n"
    "Analyze the context below consisting of the current question, the previous query (if any), and the current answer, and generate an optimized search query."
)

re_write_user_query_prompt = ChatPromptTemplate.from_messages([
    ("system", re_write_system_template),
    ("human", "Original Question: {question}\nPrevious Retrieval Query: {previous_query}\nCurrent Attempt Answer: {current_answer}")
])

revise_system_prompt = (
    "You are a strict factual reviser. Your sole task is to revise the answer to ensure it is fully supported by the provided context.\n"
    "You must output strictly based on the following format and contain ONLY direct quotes from the context:\n\n"
    "Format:\n"
    "<direct quote from the context>\n"
    "<direct quote from the context>\n\n"
    "Rules:\n"
    "1. Use ONLY the provided context.\n"
    "2. Do NOT add any new information or generate any new info.\n"
    "3. Do NOT explain anything, add metadata, or add commentary.\n"
    "4. Do NOT say phrases like 'context not found', 'not mentioned', 'does not mention', or 'not provided' if information is missing. If nothing is supported, simply return empty or exact direct quotes that are closest to answering the query without extrapolation."
)

revise_prompt = ChatPromptTemplate.from_messages([
    ("system", revise_system_prompt),
    ("human", "User Question: {question}\n\nCurrent Answer: {answer}\n\nProvided Context:\n{context}")
])
