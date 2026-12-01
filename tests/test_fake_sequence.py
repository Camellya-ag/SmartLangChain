import unittest

from smartlangchain import (ChatPromptTemplate, FakeSequenceChatModel, InMemoryChatHistory,
                            Message, MessagesPlaceholder, RunnableWithMessageHistory)


class FakeSequenceTest(unittest.IsolatedAsyncioTestCase):
    async def test_sequence_validation_exhaustion_and_reset(self):
        responses = ["one", "two"]
        model = FakeSequenceChatModel(responses)
        responses[0] = "changed"
        with self.assertRaises(ValueError):
            model.invoke([])
        self.assertEqual(model.invoke("q"), "one")
        self.assertEqual(await model.ainvoke([Message("user", "q")]), "two")
        with self.assertRaisesRegex(RuntimeError, "exhausted"):
            model.invoke("q")
        model.reset()
        self.assertEqual(list(model.stream("q")), ["one"])
        for invalid in ([], ["ok", None], "bad"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                FakeSequenceChatModel(invalid)
        with self.assertRaises(TypeError):
            FakeSequenceChatModel(["ok"], repeat=1)

    async def test_repeat_and_concurrent_allocation(self):
        model = FakeSequenceChatModel(["a", "b"], repeat=True)
        self.assertEqual([model.invoke("q") for _ in range(3)], ["a", "b", "a"])
        model.reset()
        self.assertCountEqual(await model.abatch(["q"] * 10, max_concurrency=5), ["a", "b"] * 5)

    async def test_conversation_exhaustion_does_not_save_failed_turn(self):
        prompt = ChatPromptTemplate([MessagesPlaceholder("history"), ("user", "{question}")])
        store = InMemoryChatHistory()
        conversation = RunnableWithMessageHistory(prompt | FakeSequenceChatModel(["answer"]), store)
        self.assertEqual(conversation.invoke({"session_id": "a", "question": "first"}), "answer")
        with self.assertRaises(RuntimeError):
            conversation.invoke({"session_id": "a", "question": "second"})
        self.assertEqual(store.get_messages("a"), [Message("user", "first"), Message("assistant", "answer")])


if __name__ == "__main__":
    unittest.main()
