import asyncio
import unittest
import warnings

from smartlangchain import (AssistantTurn, AsyncTool, Tool, ToolAgent, ToolCall, ToolCallingModel,
                            ToolRegistry, TracedToolCallingModel, TracedToolRegistry)


class DemoModel(ToolCallingModel):
    def complete(self, messages, tools):
        if messages[-1]["role"] == "tool":
            return AssistantTurn(messages[-1]["content"])
        return AssistantTurn(None, (ToolCall("id", "action", '{"value":"secret"}'),))


class AgentTracingTest(unittest.IsolatedAsyncioTestCase):
    async def test_sync_and_async_events_do_not_include_contents(self):
        def action(value: str):
            return value.upper()

        for asynchronous in (False, True):
            events = []
            model = TracedToolCallingModel(DemoModel(), events.append)
            registry = TracedToolRegistry(ToolRegistry([Tool(action)]), events.append)
            agent = ToolAgent(model, registry)
            result = await agent.ainvoke("private question") if asynchronous else agent.invoke("private question")
            self.assertEqual(result, "SECRET")
            self.assertEqual([(event.name, event.phase) for event in events],
                             [("agent.model", "start"), ("agent.model", "end"),
                              ("agent.tool.action", "start"), ("agent.tool.action", "end"),
                              ("agent.model", "start"), ("agent.model", "end")])
            self.assertTrue(all(events[index].run_id == events[index + 1].run_id for index in (0, 2, 4)))
            self.assertNotIn("secret", repr(events).lower())
            self.assertNotIn("private", repr(events).lower())

    async def test_failure_is_traced_even_when_agent_recovers(self):
        def action(value: str):
            raise ValueError("secret failure")
        events = []
        agent = ToolAgent(TracedToolCallingModel(DemoModel(), events.append),
                          TracedToolRegistry(ToolRegistry([Tool(action)]), events.append),
                          tool_error_handler=lambda request, error: "recovered")
        self.assertEqual(agent.invoke("q"), "recovered")
        failure = next(event for event in events if event.phase == "error")
        self.assertEqual((failure.name, failure.error_type), ("agent.tool.action", "ValueError"))
        self.assertNotIn("secret", repr(events).lower())

    async def test_async_tool_cancellation_and_observer_failure(self):
        started = asyncio.Event()
        async def action(value: str):
            started.set()
            await asyncio.Event().wait()
        events = []
        agent = ToolAgent(DemoModel(), TracedToolRegistry(ToolRegistry([AsyncTool(action)]), events.append))
        task = asyncio.create_task(agent.ainvoke("q"))
        await asyncio.wait_for(started.wait(), 2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual([event.phase for event in events], ["start", "cancelled"])

        def broken(event):
            raise RuntimeError("private")
        def success(value: str):
            return "ok"
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            agent = ToolAgent(TracedToolCallingModel(DemoModel(), broken),
                              TracedToolRegistry(ToolRegistry([Tool(success, name="action")]), broken))
            self.assertEqual(agent.invoke("q"), "ok")
        self.assertTrue(captured)
        self.assertTrue(all("private" not in str(warning.message) for warning in captured))


if __name__ == "__main__":
    unittest.main()
