"""Environment for operator selection and prompt optimization.

This environment manages the interaction between the policy model and
the operator selector tool. It extracts operator selection calls,
executes them, and returns formatted prompts for solving.
"""

import re
import json
from typing import List, Dict, Tuple, Any, Optional

from promptr1_agent.tool.base import BaseToolEnv, BaseTool


class OperatorSelectionEnv(BaseToolEnv):
    """Environment for operator-based prompt optimization.

    This environment:
    1. Extracts operator selection calls from model output
    2. Executes the operator selector tool
    3. Returns formatted prompts for the model to solve the question
    """

    def __init__(self, tools: List[BaseTool], max_tool_response_length: int):
        """Initialize the operator selection environment.

        Args:
            tools: List of tools (should include OperatorSelectorTool)
            max_tool_response_length: Maximum length of tool response
        """
        self.tools = tools
        self.tool_map = {tool.name: tool for tool in tools}
        self.tool_call_start = "<operator_selection>"
        self.tool_call_end = "</operator_selection>"
        self.tool_response_start = "<operator_result>"
        self.tool_response_end = "</operator_result>"
        self.eos_token = "<|im_end|>"
        self.max_tool_response_length = max_tool_response_length
        self.parallel_tool_calls = False

    def step(
        self,
        raw_response: str,
        conversation_messages: Optional[List[Dict[str, str]]] = None
    ) -> Tuple[str, List[bool], bool]:
        """Execute one step of operator selection.

        Args:
            raw_response: Raw text from the model
            conversation_messages: Optional conversation history

        Returns:
            Tuple of (tool_response, tool_successes, active)
        """
        # Extract operator selection calls
        tool_calls = self.extract_tool_calls(raw_response)

        if len(tool_calls) == 0:
            return "", [], False

        # Process first tool call only (one-shot operator selection)
        tool_call = tool_calls[0]
        tool_responses = []
        tool_successes = []

        if tool_call is None:
            tool_responses.append(json.dumps({"error": "JSONDecodeError"}))
            tool_successes.append(False)
        else:
            tool_name = tool_call.get("name")
            if tool_name not in self.tool_map:
                tool_responses.append(json.dumps({"error": "ToolNotFoundError"}))
                tool_successes.append(False)
            else:
                tool = self.tool_map[tool_name]

                # Enhanced args with conversation history
                enhanced_args = tool_call["arguments"].copy()
                if conversation_messages:
                    enhanced_args["conversation_messages"] = conversation_messages

                # Execute tool to get operator selection + formatted prompt
                tool_result = tool.execute(enhanced_args)
                tool_responses.append(tool_result["content"])
                tool_successes.append(tool_result["success"])

        # Format response for continuation
        tool_response = self.format_tool_response(tool_responses)
        return tool_response, tool_successes, True

    def batch_step(
        self,
        raw_responses: List[str],
        conversation_message_histories: Optional[List[List[Dict[str, str]]]] = None
    ) -> Tuple[List[str], List[List[bool]], List[bool]]:
        """Execute batch of operator selections.

        This method aggregates tool calls by tool name for efficient batch execution.

        Args:
            raw_responses: List of raw model outputs
            conversation_message_histories: Optional list of conversation histories

        Returns:
            Tuple of (formatted_responses, batch_tool_successes, batch_active)
        """
        if conversation_message_histories is None:
            conversation_message_histories = [[]] * len(raw_responses)

        batch_tool_responses = []
        batch_tool_successes = []
        batch_active = []

        # Collect all tool calls for batch execution
        success_tool_calls_arguments = {}
        success_tool_calls_index = {}
        success_tool_calls_message_histories = {}

        for i, (raw_response, messages) in enumerate(zip(raw_responses, conversation_message_histories)):
            tool_calls = self.extract_tool_calls(raw_response)

            if len(tool_calls) == 0:
                batch_tool_responses.append([])
                batch_tool_successes.append([])
                batch_active.append(False)
                continue

            # Process first tool call only
            tool_call = tool_calls[0]
            batch_active.append(True)

            if tool_call is None or "name" not in tool_call:
                batch_tool_responses.append([json.dumps({"error": "Invalid tool call"})])
                batch_tool_successes.append([False])
            else:
                tool_name = tool_call["name"]
                if tool_name not in self.tool_map:
                    batch_tool_responses.append([json.dumps({"error": "ToolNotFoundError"})])
                    batch_tool_successes.append([False])
                else:
                    # Aggregate for batch execution
                    if tool_name not in success_tool_calls_arguments:
                        success_tool_calls_arguments[tool_name] = []
                        success_tool_calls_index[tool_name] = []
                        success_tool_calls_message_histories[tool_name] = []

                    enhanced_args = tool_call["arguments"].copy()
                    if messages:
                        enhanced_args["conversation_messages"] = messages

                    success_tool_calls_arguments[tool_name].append(enhanced_args)
                    success_tool_calls_index[tool_name].append(i)
                    success_tool_calls_message_histories[tool_name].append(messages)

                    # Placeholder
                    batch_tool_responses.append(["Executing..."])
                    batch_tool_successes.append([False])

        # Batch execute tools
        for tool_name, args_list in success_tool_calls_arguments.items():
            tool = self.tool_map[tool_name]
            batch_results = tool.batch_execute(args_list)

            # Map results back to original indices
            for batch_result, idx in zip(batch_results, success_tool_calls_index[tool_name]):
                batch_tool_responses[idx] = [batch_result["content"]]
                batch_tool_successes[idx] = [batch_result["success"]]

        # Format responses
        formatted_responses = []
        for i, tool_responses in enumerate(batch_tool_responses):
            if batch_active[i]:
                formatted_responses.append(self.format_tool_response(tool_responses))
            else:
                formatted_responses.append("")

        return formatted_responses, batch_tool_successes, batch_active

    def stop(self, raw_response: str) -> bool:
        """Check if the interaction should stop.

        Args:
            raw_response: Raw model output

        Returns:
            True if no operator selection call is present
        """
        tool_calls = self.extract_tool_calls(raw_response)
        return len(tool_calls) == 0

    def extract_tool_calls(self, raw_response: str) -> List[Any]:
        """Extract tool calls from raw model output.

        Args:
            raw_response: Raw model output

        Returns:
            List of tool call dicts or None for invalid JSON
        """
        tool_calls = []
        pattern = re.compile(
            f"{re.escape(self.tool_call_start)}(.*?){re.escape(self.tool_call_end)}",
            re.DOTALL
        )

        for tool_call in re.findall(pattern, raw_response):
            try:
                tool_calls.append(json.loads(tool_call))
            except json.JSONDecodeError:
                tool_calls.append(None)

        return tool_calls

    def format_tool_response(self, tool_responses: List[str]) -> str:
        """Format tool responses for model continuation.

        Args:
            tool_responses: List of tool response strings

        Returns:
            Formatted string to append to conversation
        """
        tool_message = "<|im_end|>\n<|im_start|>user\n"

        for i, tool_response in enumerate(tool_responses):
            # Truncate if too long
            if len(tool_response) > self.max_tool_response_length:
                tool_response = tool_response[:self.max_tool_response_length] + "..."

            tool_message += f"{self.tool_response_start}\n{tool_response}\n{self.tool_response_end}"
            if i < len(tool_responses) - 1:
                tool_message += "\n"

        tool_message += "<|im_end|>\n<|im_start|>assistant\n"
        return tool_message
