import unittest

from smartlangchain import (ChatPromptTemplate, FakeChatModel, Message, MessagesPlaceholder,
                            PromptTemplate, StructuredOutputParser)


class PartialPromptTest(unittest.IsolatedAsyncioTestCase):
    async def test_text_binding_composes_without_reformatting_values(self):
        parser = StructuredOutputParser({"answer": str})
        original = PromptTemplate("{instructions}\n{text}")
        prompt = original.partial(instructions=parser.format_instructions())
        chain = prompt | FakeChatModel('{"answer":"yes"}') | parser
        self.assertEqual(chain.invoke({"text": "question"}), {"answer": "yes"})
        self.assertEqual(await chain.ainvoke({"text": "question"}), {"answer": "yes"})
        self.assertIn('"answer"', prompt.invoke({"text": "question"}))
        self.assertEqual(original.invoke({"instructions": "different", "text": "question"}), "different\nquestion")
        with self.assertRaises(ValueError):
            prompt.invoke({"instructions": "override", "text": "question"})
        with self.assertRaises(KeyError):
            prompt.invoke({})

    async def test_chat_binding_messages_and_conflicts(self):
        original = ChatPromptTemplate([("system", "你是{role}"), MessagesPlaceholder("history"),
                                       ("user", "{question}")])
        prompt = original.partial(role="助手").partial(history=[Message("user", "你好")])
        expected = [Message("system", "你是助手"), Message("user", "你好"), Message("user", "继续")]
        self.assertEqual(prompt.invoke({"question": "继续"}), expected)
        self.assertEqual(await prompt.ainvoke({"question": "继续"}), expected)
        with self.assertRaises(ValueError):
            prompt.partial(role="其他")
        with self.assertRaises(ValueError):
            prompt.invoke({"question": "继续", "history": []})
        with self.assertRaises(TypeError):
            original.partial(history=["bad"]).invoke({"role": "助手", "question": "继续"})
        with self.assertRaises(ValueError):
            original.partial(**{"": "bad"})


if __name__ == "__main__":
    unittest.main()
