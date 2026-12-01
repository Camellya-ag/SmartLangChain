import unittest

from smartlangchain import (FakeChatModel, OutputParserError, PromptTemplate, Runnable,
                            StructuredOutputParser)


class StructuredOutputTest(unittest.TestCase):
    def setUp(self):
        self.parser = StructuredOutputParser({"name": str, "count": int, "score": float, "ok": bool},
                                             optional=("score",))

    def test_valid_output_schema_and_chain(self):
        output = '{"name":"测试","count":2,"score":3,"ok":true}'
        self.assertEqual(self.parser.invoke(output), {"name": "测试", "count": 2, "score": 3, "ok": True})
        self.assertEqual(self.parser.invoke('{"name":"a","count":0,"ok":false}')["count"], 0)
        schema = self.parser.json_schema()
        self.assertEqual(schema["required"], ["name", "count", "ok"])
        schema["properties"].clear()
        self.assertIn("name", self.parser.json_schema()["properties"])
        self.assertIn("JSON Schema", self.parser.format_instructions())
        chain = PromptTemplate("{question}\n{format}") | FakeChatModel(output) | self.parser
        self.assertEqual(chain.invoke({"question": "提取", "format": self.parser.format_instructions()})["name"], "测试")

    def test_reject_invalid_shapes_types_and_non_json(self):
        bad = ['not json secret', '[]', '{"name":"a","count":1}',
               '{"name":"a","count":true,"ok":true}',
               '{"name":"a","count":1,"ok":true,"extra":"secret"}',
               '{"name":"a","name":"b","count":1,"ok":true}',
               '{"name":"a","count":1,"score":NaN,"ok":true}',
               '{"name":"a","count":1,"score":1e999,"ok":true}']
        for value in bad:
            with self.subTest(value=value), self.assertRaises(OutputParserError) as error:
                self.parser.invoke(value)
            self.assertNotIn("secret", str(error.exception))
        with self.assertRaises(TypeError):
            self.parser.invoke(None)

    def test_configuration_validation(self):
        with self.assertRaises(ValueError):
            StructuredOutputParser({})
        with self.assertRaises(TypeError):
            StructuredOutputParser({"name": list})
        with self.assertRaises(ValueError):
            StructuredOutputParser({"name": str}, optional=("unknown",))
        with self.assertRaises(ValueError):
            StructuredOutputParser({"name": str}, optional=("name", "name"))

    def test_stream_buffers_until_complete(self):
        class ChunkModel(Runnable):
            def invoke(self, value):
                return '{"name":"a","count":1,"ok":true}'

            def stream(self, value):
                yield '{"name":"a",'
                yield '"count":1,"ok":true}'

        self.assertEqual(list((ChunkModel() | self.parser).stream(None)), [{"name": "a", "count": 1, "ok": True}])


class AsyncStructuredOutputTest(unittest.IsolatedAsyncioTestCase):
    async def test_async_parser(self):
        parser = StructuredOutputParser({"ok": bool})
        self.assertEqual(await parser.ainvoke('{"ok":true}'), {"ok": True})


if __name__ == "__main__":
    unittest.main()
