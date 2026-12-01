import io
import json
import unittest
from unittest.mock import patch

from smartlangchain import (ChatPromptTemplate, FakeChatModel, Message, MessagesPlaceholder,
                            OpenAICompatibleChatModel, StringOutputParser)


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


if __name__ == "__main__":
    unittest.main()
