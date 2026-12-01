import unittest

from smartlangchain import (ChatPromptTemplate, FakeChatModel, InMemoryChatHistory, Message,
                            MessagesPlaceholder, RunnableLambda, RunnableWithMessageHistory)


class MemoryTest(unittest.TestCase):
    def setUp(self):
        self.store = InMemoryChatHistory()
        prompt = ChatPromptTemplate([("system", "助手"), MessagesPlaceholder("history"),
                                     ("user", "{question}")])
        self.seen = []

        def respond(messages):
            self.seen.append(messages)
            return "回答 " + messages[-1].content

        self.chain = RunnableWithMessageHistory(prompt | FakeChatModel(respond), self.store)

    def test_turns_and_session_isolation(self):
        self.assertEqual(self.chain.invoke({"session_id": "a", "question": "第一问"}), "回答 第一问")
        self.chain.invoke({"session_id": "b", "question": "另一会话"})
        self.chain.invoke({"session_id": "a", "question": "第二问"})
        self.assertEqual(self.seen[-1], [Message("system", "助手"), Message("user", "第一问"),
                                         Message("assistant", "回答 第一问"), Message("user", "第二问")])
        self.assertEqual(len(self.store.get_messages("a")), 4)
        self.assertEqual(len(self.store.get_messages("b")), 2)
        snapshot = self.store.get_messages("a")
        snapshot.clear()
        self.store.clear("b")
        self.assertEqual(len(self.store.get_messages("a")), 4)
        self.assertEqual(self.store.get_messages("b"), [])

    def test_window_limits_context_without_deleting_history(self):
        for number in range(3):
            self.chain.invoke({"session_id": "a", "question": str(number)})
        windowed = RunnableWithMessageHistory(self.chain.runnable, self.store, max_turns=1)
        windowed.invoke({"session_id": "a", "question": "new"})
        self.assertEqual(self.seen[-1][1:-1], [Message("user", "2"), Message("assistant", "回答 2")])
        self.assertEqual(len(self.store.get_messages("a")), 8)
        empty_window = RunnableWithMessageHistory(self.chain.runnable, self.store, max_turns=0)
        empty_window.invoke({"session_id": "a", "question": "last"})
        self.assertEqual(len(self.seen[-1]), 2)

    def test_failure_never_adds_partial_turn(self):
        self.chain.invoke({"session_id": "a", "question": "ok"})
        before = self.store.get_messages("a")

        def fail(_):
            raise RuntimeError("model failed")

        with self.assertRaises(RuntimeError):
            RunnableWithMessageHistory(RunnableLambda(fail), self.store).invoke({"session_id": "a", "question": "bad"})
        with self.assertRaises(TypeError):
            RunnableWithMessageHistory(RunnableLambda(lambda _: None), self.store).invoke({"session_id": "a", "question": "bad"})
        self.assertEqual(self.store.get_messages("a"), before)

    def test_invalid_inputs_and_custom_keys(self):
        for bad in ("", " ", None):
            with self.assertRaises(ValueError):
                self.chain.invoke({"session_id": bad, "question": "x"})
        with self.assertRaises(ValueError):
            self.chain.invoke({"session_id": "a", "question": "x", "history": []})
        with self.assertRaises(TypeError):
            self.chain.invoke({"session_id": "a", "question": 123})
        with self.assertRaises(ValueError):
            RunnableWithMessageHistory(self.chain.runnable, self.store, max_turns=-1)
        custom = RunnableWithMessageHistory(RunnableLambda(lambda data: data["input"]), self.store,
                                            input_key="input", history_key="past", session_key="session")
        self.assertEqual(custom.invoke({"session": "custom", "input": "hello"}), "hello")
        self.assertEqual(len(self.store.get_messages("custom")), 2)


if __name__ == "__main__":
    unittest.main()
