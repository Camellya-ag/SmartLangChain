import io
import json
import inspect
import unittest
from unittest.mock import patch

from smartlangchain import (ChatPromptTemplate, FakeChatModel, InMemoryChatHistory, Message, MessagesPlaceholder,
                            OpenAICompatibleChatModel, RunnableWithMessageHistory, StringOutputParser)


class ChatTest(unittest.TestCase):
    def test_chat_template_history_and_chain(self):
        history = [Message("user", "你好"), Message("assistant", "你好！")]
        prompt = ChatPromptTemplate([("system", "你是{role}"), MessagesPlaceholder("history"),
                                     ("user", "{question}")])
        chain = prompt | FakeChatModel(lambda messages: messages[-1].content) | StringOutputParser()
        inputs = {"role": "助手", "history": history, "question": "继续"}
        self.assertEqual(chain.invoke(inputs), "继续")
        self.assertEqual(prompt.invoke(inputs), [Message("system", "你是助手"), *history,
                                                  Message("user", "继续")])
        self.assertEqual(len(history), 2)

    def test_invalid_messages_and_missing_variables(self):
        with self.assertRaises(ValueError):
            Message("tool", "result")
        with self.assertRaises(TypeError):
            Message("user", 1)
        with self.assertRaises(ValueError):
            ChatPromptTemplate([])
        prompt = ChatPromptTemplate([MessagesPlaceholder("history")])
        with self.assertRaises(KeyError):
            prompt.invoke({})
        with self.assertRaises(TypeError):
            prompt.invoke({"history": ["not a message"]})
        with self.assertRaises(ValueError):
            FakeChatModel("ok").invoke([])

    def test_optional_history_can_be_omitted_but_is_validated_when_present(self):
        prompt = ChatPromptTemplate([("system", "助手"), MessagesPlaceholder("history", optional=True),
                                     ("user", "{question}")])
        first = {"question": "你好"}
        self.assertEqual(prompt.invoke(first), [Message("system", "助手"), Message("user", "你好")])
        history = [Message("user", "你好"), Message("assistant", "你好！")]
        self.assertEqual(prompt.invoke({**first, "history": history}),
                         [Message("system", "助手"), *history, Message("user", "你好")])
        with self.assertRaises(TypeError):
            prompt.invoke({**first, "history": None})
        with self.assertRaises(TypeError):
            MessagesPlaceholder("history", optional=1)

    def test_model_serializes_roles_in_order(self):
        messages = [Message("system", "规则"), Message("user", "你好"), Message("assistant", "你好！"),
                    Message("user", "再见")]
        model = OpenAICompatibleChatModel("test", "secret", "https://example.test/v1")
        response = io.BytesIO(b'{"choices":[{"message":{"content":"goodbye"}}]}')
        with patch("urllib.request.urlopen", return_value=response) as send:
            self.assertEqual(model.invoke(messages), "goodbye")
        payload = json.loads(send.call_args.args[0].data)
        self.assertEqual(payload["messages"], [{"role": m.role, "content": m.content} for m in messages])
        with patch("urllib.request.urlopen") as send:
            with self.assertRaises(TypeError):
                model.invoke([{"role": "user", "content": "hello"}])
            send.assert_not_called()

    def test_fake_model_rejects_invalid_responses_and_preserves_history(self):
        for value in (None, 1, ["answer"]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                FakeChatModel(value)
        with self.assertRaises(TypeError):
            FakeChatModel(lambda _: 123).invoke("q")
        with self.assertRaises(TypeError):
            list(FakeChatModel(lambda _: None).stream("q"))
        self.assertEqual(FakeChatModel("").invoke("q"), "")
        history = InMemoryChatHistory()
        prompt = ChatPromptTemplate([MessagesPlaceholder("history"), ("user", "{question}")])
        conversation = RunnableWithMessageHistory(prompt | FakeChatModel(lambda _: 1), history)
        with self.assertRaises(TypeError):
            conversation.invoke({"session_id": "a", "question": "q"})
        self.assertEqual(history.get_messages("a"), [])

    def test_fake_model_rejects_async_callbacks_and_closes_accidental_coroutines(self):
        async def response(value):
            return "answer"
        class AsyncResponse:
            async def __call__(self, value):
                return "answer"
        for callback in (response, AsyncResponse()):
            with self.subTest(callback=callback), self.assertRaises(TypeError):
                FakeChatModel(callback)
        created = []
        def mistaken(value):
            coroutine = response(value)
            created.append(coroutine)
            return coroutine
        with self.assertRaises(TypeError):
            FakeChatModel(mistaken).invoke("q")
        self.assertEqual(inspect.getcoroutinestate(created[0]), inspect.CORO_CLOSED)


if __name__ == "__main__":
    unittest.main()
