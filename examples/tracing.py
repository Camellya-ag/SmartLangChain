"""Observe lifecycle events without recording prompts or model responses."""
from smartlangchain import FakeChatModel, PromptTemplate, TracedRunnable


def observe(event):
    print(f"{event.name}: {event.operation} / {event.phase}")


if __name__ == "__main__":
    prompt = TracedRunnable(PromptTemplate("解释{topic}"), observe, name="prompt")
    model = TracedRunnable(FakeChatModel("链将步骤组合起来。"), observe, name="model")
    print((prompt | model).invoke({"topic": "链"}))
