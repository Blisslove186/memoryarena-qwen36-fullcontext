"""Check model arguments before MAGE dispatches the action and completes a task."""

import inspect
import json


class _CheckedTool:
    def __init__(self, tool):
        self.tool = tool
        # Travel's public callable forwards its keywords to a typed _run.
        self.travel = tool.action_name in {
            "RestaurantSearch", "AccommodationSearch", "SelectRestaurant", "SelectHotel", "CurrentCost",
        }
        self.signature = inspect.signature(tool._run if self.travel else tool)

    def __getattr__(self, key):
        return getattr(self.tool, key)

    def parameter_error(self, params):
        if self.travel:
            # The native Travel action deliberately ignores these reserved keys.
            params = {k: v for k, v in params.items() if k != "session_id" and not k.startswith("_")}
        try:
            self.signature.bind(**params)
        except TypeError as error:
            return str(error)
        if self.action_name == "Think" and set(params) != {"response"}:
            return "Think requires exactly one parameter named response."
        if self.action_name == "CodeExecutor" and "code" not in params:
            return "CodeExecutor requires a code parameter."
        if self.action_name == "SymbolicReasoning" and "reasoning" not in params:
            return "SymbolicReasoning requires a reasoning parameter."
        for key, value in params.items():
            if self.travel and key == "day":
                try:
                    int(value)
                except (ValueError, TypeError, OverflowError):
                    return "day must be an integer."
            elif self.travel and key == "constraints":
                # Travel natively accepts dictionaries, serialized dictionaries,
                # and None. Preserve its own recoverable JSON/filter errors.
                if value is not None and not isinstance(value, (str, dict)):
                    return "constraints must be a JSON object."
                try:
                    filters = self.tool.runtime._parse_constraints(value)
                    for name in ("min_price", "max_price", "min_rating", "max_rating", "min_occupancy",
                                 "max_occupancy", "min_minimum_nights", "max_minimum_nights"):
                        if isinstance(filters.get(name), int):
                            float(filters[name])
                    if isinstance(filters.get("limit"), float):
                        int(filters["limit"])
                except (RecursionError, OverflowError):
                    return "constraints contain a value exceeding the tool's supported range."
                except ValueError:
                    pass
            elif self.travel and key == "option_id" and type(value) is int:
                continue
            elif key == "docid" or (key == "query" and self.action_name == "search"):
                # Both Search tools support a wrapped value and get_document
                # additionally accepts an integer. Keep those upstream forms.
                candidate = value.get(key) if isinstance(value, dict) else value
                if key == "docid" and isinstance(candidate, int):
                    continue
                if not isinstance(candidate, str) or not candidate.strip():
                    return f"{key} must be a non-empty string."
            elif key in {"button", "product"} and type(value) in (int, float):
                # WebShop formats these arguments as page text. Numeric button
                # labels (for example a size) work with the unmodified tool.
                continue
            elif (self.travel or self.action_name in {
                "Think", "Finish", "CodeExecutor", "SymbolicReasoning", "click", "search",
            }) and not isinstance(value, str):
                return f"{key} must be a string."
        return None

    def __call__(self, **params):
        # The signature has already been checked. Do not let BaseAgent.forward
        # catch an internal tool TypeError and report it as a bad model argument.
        try:
            result = self.tool(**params)
        except TypeError as error:
            raise RuntimeError(f"{self.action_name} tool execution failed") from error
        if not isinstance(result, str):
            raise RuntimeError(f"{self.action_name} returned a non-text observation")
        return result


class ModelActionGuard:
    """Keep native prompts, action parsing, valid dispatch and step accounting."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.actions = [_CheckedTool(tool) for tool in self.actions]
        self._model_tools = {tool.action_name: tool for tool in self.actions}

    def __action_parser__(self, raw_action):
        from agentcore.agents.agent_utils import _truncate_tokens
        from agentcore.commons import AgentAct

        def invalid_action():
            visible = _truncate_tokens(raw_action).encode("utf-8", "backslashreplace").decode("utf-8")
            return AgentAct(name=visible, params={}, valid=False)

        try:
            action = super().__action_parser__(raw_action)
        except RecursionError:
            # The upstream JSON decoder raises this for excessively nested input.
            return invalid_action()
        if action.valid:
            try:
                # Python's decoder accepts NaN, overflowed numbers and lone
                # UTF-16 surrogates, which cannot enter these UTF-8 JSON traces.
                json.dumps(action.params, ensure_ascii=False, allow_nan=False).encode("utf-8")
            except (ValueError, RecursionError):
                return invalid_action()
        else:
            try:
                action.name.encode("utf-8")
            except UnicodeEncodeError:
                return invalid_action()
        return action

    def forward(self, task, action):
        tool = self._model_tools.get(action.name)
        if not action.valid:
            self.action_input_status = "parse_error"
        elif tool is None:
            self.action_input_status = "unknown_action"
        else:
            error = tool.parameter_error(action.params)
            if error:
                self.action_input_status = "invalid_parameters"
                return f"Wrong action parameters: {error} Check the action's parameter documentation in [Action_Doc]."
            self.action_input_status = "dispatched"
        return super().forward(task, action)
