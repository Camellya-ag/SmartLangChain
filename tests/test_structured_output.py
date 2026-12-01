import unittest
from typing import List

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

    def test_primitive_arrays_schema_and_strict_values(self):
        parser = StructuredOutputParser({"names": list[str], "counts": list[int],
                                         "scores": list[float], "flags": List[bool]}, optional=("flags",))
        valid = '{"names":["甲","乙"],"counts":[1,2],"scores":[1,2.5],"flags":[true,false]}'
        self.assertEqual(parser.invoke(valid)["names"], ["甲", "乙"])
        self.assertEqual(parser.invoke('{"names":[],"counts":[],"scores":[]}'),
                         {"names": [], "counts": [], "scores": []})
        schema = parser.json_schema()
        self.assertEqual(schema["properties"]["names"], {"type": "array", "items": {"type": "string"}})
        self.assertEqual(schema["properties"]["scores"]["items"], {"type": "number"})
        schema["properties"]["names"]["items"]["type"] = "bad"
        self.assertEqual(parser.json_schema()["properties"]["names"]["items"]["type"], "string")
        bad = ['{"names":[1],"counts":[],"scores":[]}',
               '{"names":[],"counts":[true],"scores":[]}',
               '{"names":[],"counts":[],"scores":[1e999]}',
               '{"names":[],"counts":[],"scores":[],"flags":[1]}',
               '{"names":null,"counts":[],"scores":[]}']
        for value in bad:
            with self.subTest(value=value), self.assertRaises(OutputParserError):
                parser.invoke(value)
        for field_type in (list, list[list[str]], list[dict], list[str | int]):
            with self.subTest(field_type=field_type), self.assertRaises(TypeError):
                StructuredOutputParser({"value": field_type})

    def test_stream_buffers_until_complete(self):
        class ChunkModel(Runnable):
            def invoke(self, value):
                return '{"name":"a","count":1,"ok":true}'

            def stream(self, value):
                yield '{"name":"a",'
                yield '"count":1,"ok":true}'

        self.assertEqual(list((ChunkModel() | self.parser).stream(None)), [{"name": "a", "count": 1, "ok": True}])

    def test_nested_object_and_list_schemas(self):
        reference = StructuredOutputParser({"title": str, "page": int}, optional=("page",))
        profile = StructuredOutputParser({"name": str, "references": [reference]})
        wrapper = [reference]
        parser = StructuredOutputParser({"author": profile, "references": wrapper})
        wrapper.clear()
        value = ('{"author":{"name":"甲","references":[{"title":"指南","page":3}]},'
                 '"references":[{"title":"教程"}]}')
        result = parser.invoke(value)
        self.assertEqual(result["author"]["references"][0]["page"], 3)
        self.assertEqual(result["references"][0]["title"], "教程")
        schema = parser.json_schema()
        self.assertEqual(schema["properties"]["references"]["items"]["required"], ["title"])
        self.assertFalse(schema["properties"]["author"]["additionalProperties"])
        schema["properties"]["references"]["items"]["properties"].clear()
        self.assertIn("title", parser.json_schema()["properties"]["references"]["items"]["properties"])
        self.assertIn('"references"', parser.format_instructions())

    def test_nested_validation_rejects_invalid_objects_without_leaking_values(self):
        child = StructuredOutputParser({"name": str, "score": float}, optional=("score",))
        parser = StructuredOutputParser({"primary": child, "items": [child]})
        bad = ['{"primary":null,"items":[]}', '{"primary":{},"items":[]}',
               '{"primary":{"name":"x","extra":"secret"},"items":[]}',
               '{"primary":{"name":"x"},"items":[{"name":"x","score":1e999}]}',
               '{"primary":{"name":"x"},"items":[{"name":"x","name":"secret"}]}',
               '{"primary":{"name":"x"},"items":["secret"]}',
               '{"primary":{"name":"x"},"items":{}}']
        for value in bad:
            with self.subTest(value=value), self.assertRaises(OutputParserError) as captured:
                parser.invoke(value)
            self.assertNotIn("secret", str(captured.exception))
        for invalid in ([], [child, child], [str], [[child]]):
            with self.subTest(invalid=invalid), self.assertRaises(TypeError):
                StructuredOutputParser({"items": invalid})


class AsyncStructuredOutputTest(unittest.IsolatedAsyncioTestCase):
    async def test_async_parser(self):
        parser = StructuredOutputParser({"ok": bool})
        self.assertEqual(await parser.ainvoke('{"ok":true}'), {"ok": True})

    async def test_nested_async_and_stream(self):
        parser = StructuredOutputParser({"items": [StructuredOutputParser({"name": str})]})
        response = '{"items":[{"name":"x"}]}'
        self.assertEqual(await parser.ainvoke(response), {"items": [{"name": "x"}]})
        self.assertEqual(list((FakeChatModel(response) | parser).stream("q")), [{"items": [{"name": "x"}]}])


if __name__ == "__main__":
    unittest.main()
