import asyncio
import unittest

from smartlangchain import (AsyncRunnableLambda, FakeChatModel, FewShotPromptTemplate,
                            PromptTemplate, StringOutputParser)


class FewShotTest(unittest.IsolatedAsyncioTestCase):
    async def test_format_examples_partial_and_chain(self):
        examples = [{"q": "first", "a": "{literal}"}, {"q": "second", "a": "yes"}]
        prompt = FewShotPromptTemplate(PromptTemplate("Q:{q} A:{a}"), examples,
                                       prefix="Language: {language}", suffix="Q:{question} A:")
        examples[0]["a"] = "modified"
        configured = prompt.partial(language="中文")
        expected = "Language: 中文\n\nQ:first A:{literal}\n\nQ:second A:yes\n\nQ:now A:"
        self.assertEqual(configured.invoke({"question": "now"}), expected)
        self.assertEqual(await configured.ainvoke({"question": "now"}), expected)
        self.assertEqual((configured | FakeChatModel(lambda value: value) | StringOutputParser())
                         .invoke({"question": "now"}), expected)
        with self.assertRaises(ValueError):
            configured.invoke({"question": "now", "language": "override"})

    async def test_example_inputs_are_isolated_and_missing_input_checked_first(self):
        examples = [{"nested": ["original"]}]
        calls = []
        def render(value):
            calls.append(value["nested"][:])
            value["nested"].append("changed")
            return "example"
        prompt = FewShotPromptTemplate(render, examples, suffix="{question}")
        with self.assertRaises(KeyError):
            prompt.invoke({})
        self.assertEqual(calls, [])
        self.assertEqual(prompt.invoke({"question": "q"}), "example\n\nq")
        self.assertEqual(prompt.invoke({"question": "q"}), "example\n\nq")
        self.assertEqual(calls, [["original"], ["original"]])
        self.assertEqual(examples[0]["nested"], ["original"])

    async def test_async_examples_and_invalid_inputs(self):
        calls = []
        async def render(example):
            await asyncio.sleep(0)
            calls.append(example["q"])
            return example["q"].upper()
        prompt = FewShotPromptTemplate(AsyncRunnableLambda(render), [{"q": "a"}, {"q": "b"}],
                                       suffix="{question}", separator=" | ")
        self.assertEqual(await prompt.ainvoke({"question": "c"}), "A | B | c")
        self.assertEqual(calls, ["a", "b"])
        with self.assertRaises(TypeError):
            prompt.invoke({"question": "c"})
        with self.assertRaises(TypeError):
            FewShotPromptTemplate(lambda _: 42, [{}]).invoke({})
        with self.assertRaises(TypeError):
            FewShotPromptTemplate(lambda _: "x", ["bad"])
        self.assertEqual(FewShotPromptTemplate(lambda _: "x", [], suffix="{q}").invoke({"q": "only"}), "only")


if __name__ == "__main__":
    unittest.main()
