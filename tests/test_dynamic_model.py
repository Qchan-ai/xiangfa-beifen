from __future__ import annotations

import unittest

from dihong.core.model import DihongModel


def tensor_ref(parameter_id: str, kind: str, module: str, byte_size: int, version: str = "v1"):
    from dihong.core.parameters import TensorRef

    return TensorRef(
        parameter_id=parameter_id,
        kind=kind,
        module=module,
        byte_size=byte_size,
        shape=(1,),
        dtype="float32",
        version=version,
        address=f"test://{kind}/{parameter_id}/{version}",
    )


class DynamicMeetingTests(unittest.TestCase):
    def test_raw_input_opens_meeting_and_experiences_freely_share_knowledge(self) -> None:
        model = DihongModel(parameter_budget_bytes=100)
        seen_knowledge = []

        def experience_operator(state, parameters, recall):
            knowledge = recall("k1")
            seen_knowledge.append(knowledge)
            text = f"{parameters['prefix']}:{state['input']['text']}:{knowledge['answer']}"
            return {"output": text, "stream": (text,)}

        for name, prefix in (("e1", "A"), ("e2", "B")):
            model.register_parameter(
                tensor_ref(name, "experience", "reasoning", 20),
                lambda prefix=prefix: {"operator": "recall_text", "parameters": {"prefix": prefix}},
            )
        model.register_parameter(
            tensor_ref("k1", "knowledge", "facts", 30),
            lambda: {"answer": "shared"},
        )
        meeting = model.open_meeting(
            "direct", {"text": "raw"}, operators={"recall_text": experience_operator}
        )
        outputs = meeting.run_step(
            "reasoning", 2, score=lambda ref: {"e1": 2.0, "e2": 1.0}[ref.parameter_id]
        )

        self.assertEqual(outputs, ("A:raw:shared", "B:raw:shared"))
        self.assertIs(seen_knowledge[0], seen_knowledge[1])
        self.assertEqual(list(meeting.knowledge_view), ["k1@v1"])
        self.assertEqual(list(meeting.stream_output()), ["A:raw:shared", "B:raw:shared"])
        snapshot = model.shared_pool.snapshot()
        self.assertEqual(snapshot["used_bytes"], {"experience": 40, "knowledge": 30})
        self.assertEqual(snapshot["limits_bytes"], {"experience": 40, "knowledge": 60})
        self.assertEqual(snapshot["loads"], 3)
        self.assertEqual(snapshot["hits"], 0)
        self.assertEqual(model.planner, None)
        self.assertEqual(
            [event["event_type"] for event in meeting.events[:2]],
            ["meeting_started", "experiences_selected"],
        )

        meeting.release_knowledge("k1")
        self.assertEqual(model.shared_pool.snapshot()["used_bytes"]["knowledge"], 0)
        reacquired = meeting.recall_knowledge("e1", "k1")
        self.assertEqual(reacquired, seen_knowledge[0])
        self.assertEqual(model.shared_pool.snapshot()["reacquire_after_eviction"], 1)
        model.knowledge_graph.update(
            tensor_ref("k1", "knowledge", "facts", 30, version="v2"),
            lambda: {"answer": "new"},
        )
        meeting.release_knowledge("k1")
        self.assertEqual(meeting.knowledge_view, {})
        self.assertEqual(meeting.recall_knowledge("e1", "k1"), {"answer": "new"})
        self.assertEqual(list(meeting.knowledge_view), ["k1@v2"])
        meeting.finish()
        self.assertEqual(model.shared_pool.snapshot()["used_bytes"], {"experience": 0, "knowledge": 0})

    def test_fixed_budget_denies_before_loading_and_preserves_visible_state(self) -> None:
        model = DihongModel(parameter_budget_bytes=100)
        denied_loads = []

        def noop(state, parameters, recall):
            return {"output": state["input"]}

        for name in ("e1", "e2"):
            model.register_parameter(
                tensor_ref(name, "experience", "reasoning", 20),
                lambda: {"operator": "noop", "parameters": {}},
            )
        model.register_parameter(
            tensor_ref("e3", "experience", "extra", 1),
            lambda: denied_loads.append("e3") or {"operator": "noop", "parameters": {}},
        )
        model.register_parameter(
            tensor_ref("base", "knowledge", "facts", 20), lambda: {"value": 1}
        )
        model.register_parameter(
            tensor_ref("heavy", "knowledge", "facts", 50),
            lambda: denied_loads.append("heavy") or {"value": 2},
        )
        meeting = model.open_meeting("budget", "input", operators={"noop": noop})
        self.assertEqual(meeting.run_step("reasoning", 2, score=lambda ref: 1.0), ("input", "input"))
        meeting.recall_knowledge("e1", "base")
        before = meeting.snapshot()

        from dihong.core.parameters import BudgetError

        with self.assertRaises(BudgetError):
            meeting.run_step("extra", 1, score=lambda ref: 1.0)
        with self.assertRaises(BudgetError):
            meeting.recall_knowledge("e2", "heavy")
        self.assertEqual(denied_loads, [])
        self.assertEqual(meeting.snapshot(), before)
        self.assertEqual(model.shared_pool.snapshot()["used_bytes"], {"experience": 40, "knowledge": 20})

    def test_graph_updates_are_hot_and_each_experience_module_caps_at_256(self) -> None:
        from dihong.core.parameters import ParameterError, ParameterGraph

        graph = ParameterGraph("experience")
        for index in range(256):
            graph.register(tensor_ref(f"e{index}", "experience", "full", 1), lambda: {})
        with self.assertRaises(ParameterError):
            graph.register(tensor_ref("overflow", "experience", "full", 1), lambda: {})
        graph.register(tensor_ref("other", "experience", "other", 1), lambda: {})
        self.assertEqual(graph.snapshot()["modules"], {"full": 256, "other": 1})
        with self.assertRaises(ParameterError):
            graph.update(
                tensor_ref("other", "experience", "full", 1, version="v2"), lambda: {}
            )
        self.assertEqual(graph.get("other").module, "other")

        model = DihongModel(parameter_budget_bytes=100)
        model.register_parameter(
            tensor_ref("hot", "experience", "reasoning", 1),
            lambda: {"operator": "version", "parameters": {"version": "old"}},
        )
        meeting = model.open_meeting(
            "hot", "input",
            operators={"version": lambda state, parameters, recall: {"output": parameters["version"]}},
        )
        model.experience_graph.update(
            tensor_ref("hot", "experience", "reasoning", 1, version="v2"),
            lambda: {"operator": "version", "parameters": {"version": "new"}},
        )
        self.assertEqual(meeting.run_step("reasoning", 1, score=lambda ref: 1.0), ("new",))
        self.assertEqual(meeting.seats["hot"].ref.version, "v2")
        self.assertEqual(model.experience_graph.get("hot", "v1").version, "v1")

    def test_pinned_experience_can_leave_agenda_without_unloading(self) -> None:
        model = DihongModel(parameter_budget_bytes=100)
        loads = []

        def load():
            loads.append("loaded")
            return {"operator": "noop", "parameters": {}}

        model.register_parameter(tensor_ref("e1", "experience", "reasoning", 20), load)
        noop = lambda state, parameters, recall: {"output": state["input"]}
        first = model.open_meeting("first", "one", operators={"noop": noop})
        first.run_step("reasoning", 1, score=lambda ref: 1.0)
        first.pin_experience("e1")
        first.release_experience("e1")
        self.assertEqual(first.seats, {})
        self.assertEqual(model.shared_pool.snapshot()["used_bytes"]["experience"], 20)

        second = model.open_meeting("second", "two", operators={"noop": noop})
        self.assertEqual(second.run_step("reasoning", 1, score=lambda ref: 1.0), ("two",))
        self.assertEqual(loads, ["loaded"])
        self.assertEqual(model.shared_pool.snapshot()["hits"], 1)

    def test_same_name_in_two_libraries_cannot_share_a_pool_entry(self) -> None:
        model = DihongModel(parameter_budget_bytes=100)
        model.register_parameter(
            tensor_ref("same", "experience", "reasoning", 10),
            lambda: {"operator": "read_same", "parameters": {}},
        )
        model.register_parameter(
            tensor_ref("same", "knowledge", "facts", 10), lambda: {"answer": 42}
        )

        def read_same(state, parameters, recall):
            return {"output": recall("same")["answer"]}

        meeting = model.open_meeting("isolated", "input", operators={"read_same": read_same})
        self.assertEqual(meeting.run_step("reasoning", 1, score=lambda ref: 1.0), (42,))
        self.assertEqual(model.shared_pool.snapshot()["used_bytes"], {"experience": 10, "knowledge": 10})


if __name__ == "__main__":
    unittest.main()
