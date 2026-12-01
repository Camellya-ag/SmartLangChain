"""Select relevant demonstrations offline before formatting a prompt."""
from smartlangchain import FewShotPromptTemplate, HashEmbeddings, PromptTemplate, SimilarityExampleSelector

selector = SimilarityExampleSelector(
    HashEmbeddings(),
    [{"question": "search documents", "answer": "Use a retriever."},
     {"question": "compose functions", "answer": "Use a chain."}],
    input_keys=("question",), k=1,
)
prompt = FewShotPromptTemplate(
    PromptTemplate("Question: {question}\nAnswer: {answer}"),
    example_selector=selector,
    suffix="Question: {question}\nAnswer:",
)
print(prompt.invoke({"question": "search documents"}))
