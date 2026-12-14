import json
import time
import traceback
import uuid
from copy import deepcopy
from dataclasses import dataclass, field
from logging import Logger
from typing import Any, Generator

from openai import APIConnectionError
from universal_ml_utils.io import load_json
from universal_ml_utils.logging import get_logger

from grasp.configs import GraspConfig, LLMConfig, Modality
from grasp.examples import ExampleIndex
from grasp.functions import call_function, kg_functions
from grasp.manager import KgManager, format_kgs, load_kg_manager
from grasp.manager.utils import (
    EmbeddingModel,
    describe_index_type,
    get_common_sparql_prefixes,
)
from grasp.model import (
    LimitUsage,
    Message,
    Model,
    Response,
    ToolCall,
    ToolCallResult,
    get_model,
)
from grasp.provenance.state import ProvenanceState
from grasp.tasks import get_task, multimodal_rules
from grasp.tasks import rules as general_rules
from grasp.tasks.base import GraspTask
from grasp.tasks.feedback import Feedback, format_feedback
from grasp.tasks.sparql_qa.examples import find_examples
from grasp.utils import (
    format_enumerate,
    format_error,
    format_message,
    format_notes,
    format_prefixes,
    format_response,
    format_section,
)
from grasp.multimodal.utils import (
    image_file_to_base64,
    image_url_to_base64,
    is_multimodal_payload,
    media_reference_hint,
)


@dataclass
class Limits:
    max_steps: int
    max_time: float | None = None
    start: float = field(default_factory=time.monotonic)
    # model responses only
    steps: int = 0

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self.start

    @property
    def reached(self) -> bool:
        return self.steps >= self.max_steps or (
            self.max_time is not None and self.elapsed >= self.max_time
        )

    def usage(self) -> LimitUsage:
        return LimitUsage(
            steps=self.steps,
            max_steps=self.max_steps,
            elapsed=self.elapsed,
            max_time=self.max_time,
        )

    def format(self) -> str:
        return self.usage().format()


def system_instructions(
    task: GraspTask,
    managers: list[KgManager],
    kg_notes: dict[str, list[str]],
    notes: list[str],
    example_indices: dict | None = None,
) -> str:
    index_types = set()
    for manager in managers:
        for idx in manager.indices.values():
            if idx.index is not None:
                index_types.add(idx.index.index_type)

    index_infos = []
    for index_type in sorted(index_types):
        desc = describe_index_type(index_type)
        index_infos.append(f'"{index_type}": {desc}')

    blocks = [task.system_information()]

    if index_infos:
        blocks.append(
            format_section(
                "Knowledge graph index types",
                "\n".join(index_infos),
            )
        )

    if managers:
        blocks.append(
            format_section(
                "Available knowledge graphs",
                format_kgs(managers, kg_notes, example_indices),
            )
        )

    if notes:
        blocks.append(
            format_section(
                "General notes across knowledge graphs",
                format_notes(notes, enumerated=True),
            )
        )

    common_prefixes = get_common_sparql_prefixes()
    if common_prefixes:
        blocks.append(
            format_section(
                "Common SPARQL prefixes",
                format_prefixes(common_prefixes, bullet=""),
            )
        )

    if common_prefixes or any(manager.kg_prefixes for manager in managers):
        blocks.append(
            "All common and knowledge-graph-specific SPARQL prefixes above "
            "can be used implicitly in SPARQL queries and function calls."
        )

    rules = general_rules(task.config) + task.rules()
    if rules:
        blocks.append(format_section("Rules to follow", format_enumerate(rules)))

    if task.config.get_vision_models or task.config.get_audio_models or task.config.audio_caption:
        rules_multimodal = multimodal_rules(Modality.IMAGE in task.config.get_default_model.modality and task.config.load_user_input)
        blocks.append(format_section("Rules regarding Multimodal Inputs", format_enumerate(rules_multimodal)))
        vision_model_list = [f'{model.model}: ({model.description})' for model in task.config.get_vision_models]
        audio_model_list = [f'{model.model}: ({model.description})' for model in task.config.get_audio_models]
        if task.config.audio_caption and not task.config.get_audio_models:
            audio_model_list.append(
                f"{task.config.audio_caption.model} (local fallback for sound captions)")
        blocks.append(
            format_section(
                "Vision Models to Choose from for 'analyze()'",
                format_enumerate(vision_model_list)
            ),
        )
        blocks.append(
            format_section(
                "Audio Models to Choose from for 'analyze()'",
                format_enumerate(audio_model_list),
            )
        )

    return "\n\n".join(blocks)


def setup(config: GraspConfig) -> tuple[list[KgManager], dict[str, EmbeddingModel]]:
    models: dict[str, EmbeddingModel] = {}
    managers: list[KgManager] = []
    for kg in config.knowledge_graphs:
        manager = load_kg_manager(kg)
        manager.max_image_dimension = config.max_image_dimension
        models = manager.load_models(
            models,
            embedding_model=config.embedding_model,
            clip_model=config.clip_model,
        )
        managers.append(manager)

    return managers, models


def load_notes(config: GraspConfig) -> tuple[list[str], dict[str, list[str]]]:
    if config.notes_file is None:
        general_notes = []
    else:
        general_notes = load_json(config.notes_file)

    kg_notes = {}
    for kg in config.knowledge_graphs:
        if kg.notes_file is None:
            continue

        kg_notes[kg.kg] = load_json(kg.notes_file)

    return general_notes, kg_notes  # type: ignore


def generate_feedback(
    task_name: str,
    inputs: list[str],
    output: dict,
    config: GraspConfig,
    managers: list[KgManager],
    kg_notes: dict[str, list[str]],
    notes: list[str],
    example_indices: dict[str, ExampleIndex] | None,
    logger: Logger,
    custom_model: Model | None,
) -> Feedback:
    # the feedback task is a run of its own, with the notes, its own number
    # of steps and without feedback
    config = config.model_copy(deep=True)
    config.feedback = False
    config.notes_only_for_feedback = False
    config.max_steps = config.feedback_max_steps

    *_, run = generate(
        task_name,
        {"inputs": inputs, "output": output},
        config,
        managers,
        kg_notes,
        notes,
        example_indices,
        logger=logger,
        yield_output=True,
        custom_model=custom_model,
    )

    feedback = run["output"]
    if feedback is None:
        error = run["error"]
        reason = error["content"] if error else "no valid feedback given"
        raise RuntimeError(f"Feedback task {task_name} failed: {reason}")

    return Feedback(
        status=feedback["status"],
        feedback=feedback["feedback"],
        trace=run["messages"],
    )


def generate(
    task_name: str,
    input: Any,
    config: GraspConfig,
    managers: list[KgManager],
    kg_notes: dict[str, list[str]] | None = None,
    notes: list[str] | None = None,
    example_indices: dict[str, ExampleIndex] | None = None,
    past_messages: list[Message] | None = None,
    past_provenance: ProvenanceState | None = None,
    logger: Logger = get_logger("GRASP"),
    yield_output: bool = False,
    custom_model: Model | None = None,
) -> Generator[dict, None, dict]:

    if task_name != "sparql-qa" and task_name != "general-qa":
        # disable examples for tasks other than sparql-qa and general-qa
        # to avoid errors due to missing implementations
        config = deepcopy(config)
        config.force_examples = None
        logger.debug(f"Disabling examples for {task_name} task")
    if task_name == "general-qa":
        config = deepcopy(config)
        logger.debug("Setting tool choice to auto for general-qa task")

    feedback_notes = notes
    feedback_kg_notes = kg_notes
    if config.notes_only_for_feedback:
        notes = None
        kg_notes = None

    task = get_task(
        task_name,
        managers,
        config,
        past_provenance,
        example_indices,
        kg_notes,
        notes,
    )

    # save the raw input, in case an image is attached
    raw_input = input

    # Keep media transport separate from the task's native input type.
    task_input = raw_input["input"] if is_multimodal_payload(raw_input) else raw_input

    # Setup task first, so tasks can configure based on input
    # (e.g. auto-setup accesses self.input in function_definitions).
    print(task_input)
    text_input = task.setup(task_input)

    enable_load = (
        bool(config.models)
        and Modality.IMAGE in config.get_default_model.modality
        and config.load_user_input
    )

    image_urls: list[str] = []
    audio_inputs: list[str] = []

    if isinstance(raw_input, dict):
        raw_images = raw_input.get("image_input")
        if not raw_images:
            raw_images = raw_input.get("image_url")

        if isinstance(raw_images, str):
            raw_images = [raw_images]
        if isinstance(raw_images, list):
            image_urls = [x for x in raw_images if isinstance(x, str) and x.strip()]

        raw_audio = raw_input.get("audio_input")
        if isinstance(raw_audio, str):
            raw_audio = [raw_audio]
        if isinstance(raw_audio, list):
            audio_inputs = [x for x in raw_audio if isinstance(x, str) and x.strip()]

    normalized_images: list[str] = []
    for image in image_urls:
        if image.startswith("http"):
            normalized_images.append(image_url_to_base64(image, config.max_image_dimension))
        elif image.startswith("data:"):
            normalized_images.append(image)
        else:
            normalized_images.append(image_file_to_base64(image, config.max_image_dimension))

    image_urls = normalized_images
    media_inputs: list[str] | None = None
    if image_urls or audio_inputs:
        media_inputs = [*image_urls, *audio_inputs]
    media_hint = media_reference_hint(len(image_urls), len(audio_inputs))

    # items the setup made known were shown by no tool call
    task.provenance.attribute_known()

    # setup functions (after setup so tasks can configure based on input)
    fns = []
    if task.kg_functions:
        fns = kg_functions(
            managers,
            config.fn_set,
            config.list_k,
            config.search_k,
            config.search_max_pages,
            enable_load=enable_load,
            enable_analyze=bool(
                config.get_vision_models or config.get_audio_models or config.audio_caption
            ),
        )
    fns.extend(task.function_definitions())
    task.provenance.add_functions(fns)

    yield {"type": "input", "input": text_input}

    model = custom_model or get_model(config.get_default_model)

    # setup messages
    system_instruction = system_instructions(
        task,
        managers,
        kg_notes or {},
        notes or [],
        example_indices,
    )
    yield {
        "type": "system",
        "config": config.model_dump(),
        "functions": [fn.schema() for fn in fns],
        "system_message": system_instruction,
    }

    # log stuff
    config_msg = Message(role="config", content=config.model_dump_json(indent=2))
    logger.debug(format_message(config_msg))

    fn_msg = Message(
        role="functions",
        content=json.dumps([fn.name for fn in fns], indent=2),
    )
    logger.debug(format_message(fn_msg))

    # handle past
    if past_messages:
        first, *others = past_messages
        assert isinstance(first.content, str)
        assert first.role == "system", "First past message should be system"
        messages = [Message.system(content=first.content), *others]
    else:
        messages = [Message.system(content=system_instruction)]

    limits = Limits(config.max_steps, config.max_time)

    supports_image_input = (
        bool(config.models) and Modality.IMAGE in config.get_default_model.modality
    )

    # add user input
    if image_urls and config.load_user_input:
        if not supports_image_input:
            raise ValueError(
                "Direct user-context loading is enabled, but the default model "
                f"'{config.get_default_model.model}' does not support image inputs"
            )

        text_content = text_input + media_hint if audio_inputs else text_input
        content = [{"type": "text", "text": text_content}]
        content.extend(
            {"type": "image_url", "image_url": {"url": image_url}}
            for image_url in image_urls
        )
        messages.append(
            Message(
                role="user",
                content=content,
            )
        )

    elif image_urls or audio_inputs:
        messages.append(
            Message.user(
                content=text_input + media_hint
            )
        )
    else:
        messages.append(Message.user(content=text_input))

    if (
        config.force_examples
        and example_indices
        and config.force_examples in example_indices
        # dont do it on follow ups
        and not past_messages
    ):
        result = find_examples(
            managers,
            example_indices,  # type: ignore
            config.force_examples,
            text_input,
            config.random_examples,
            config.num_examples,
            task.provenance.known,
            config.execute_max_rows,
            config.execute_max_columns,
        )

        if isinstance(result, str):
            result = ToolCallResult(formatted=result)

        name = "get_random_examples"
        args = {"kg": config.force_examples, "page": 1}
        if not config.random_examples:
            name = "search_example"
            args["query"] = text_input

        tool_call = ToolCall(
            id=uuid.uuid4().hex,
            name=name,
            args=args,
            result=result,
        )
        message = Message.assistant(
            Response(
                id=f"msg_{uuid.uuid4().hex}",
                tool_calls=[tool_call],
            )
        )
        messages.append(message)
        task.provenance.record(managers, tool_call, messages)

        # yield to user as tool call
        yield {
            "type": "tool",
            "id": tool_call.id,
            "name": name,
            "args": args,
            "result": tool_call.result.model_dump(),
        }

    # log all messages so far
    for msg in messages:
        logger.debug(format_message(msg))

    error: dict | None = None

    # keep track of last serialized message to detect loops
    # if model emits the same message twice, we are stuck
    last_resp_hash: str | None = None
    # number of loops detected so far; we allow up to config.max_loops
    # loops before giving up
    loops = 0
    retries = 0
    # one last step once the step or time limit is reached
    over_limit = False
    while True:
        if limits.reached:
            if over_limit:
                error = {
                    "content": "Step or time limit reached",
                    "reason": "limit",
                }
                logger.error(format_error(**error))
                break

            over_limit = True
            task.last_step = True
            limit_msg = task.limit_message()
            messages.append(Message.user(limit_msg, name="limit"))
            yield {"type": "limit", "content": limit_msg}
            logger.warning(
                f"Limit reached after {limits.steps:,} steps and {limits.elapsed:.1f}s"
            )

            # the last step only offers the task's limit functions, if any
            limit_fns = task.limit_functions()
            if limit_fns is not None:
                fns = [fn for fn in fns if fn.name in limit_fns]

        try:
            response = model(messages, fns)
        except APIConnectionError:
            error = {
                "content": "LLM API timed out or failed to connect",
                "reason": "timeout",
            }
            logger.error("LLM API timed out or failed to connect")
            break
        except Exception as e:
            error = {
                "content": f"Failed to generate response:\n{e}\n\n"
                f"{traceback.format_exc()}",
                "reason": "api",
            }
            logger.error(format_error(**error))
            break

        if response.is_empty:
            error = {
                "content": "Empty response from LLM API",
                "reason": "empty",
            }
            logger.error(format_error(**error))
            break

        messages.append(Message.assistant(response))
        limits.steps += 1

        resp_hash = response.hash()
        if last_resp_hash == resp_hash:
            loops += 1
            if loops > config.max_loops:
                error = {
                    "content": "LLM appears to be stuck in a loop",
                    "reason": "loop",
                }
                logger.error(format_error(**error))
                break

            # the duplicate response's tool calls are not executed; mark
            # their results so the message history stays valid
            for tool_call in response.tool_calls:
                tool_call.result = ToolCallResult(formatted="Not executed due to loop")

            # inform the model that a loop was detected and let it recover
            loop_msg = (
                "A loop was detected: your last response was identical to the "
                "previous one. Please change your approach to make progress."
            )
            messages.append(Message.user(loop_msg, name="loop"))
            yield {"type": "loop", "content": loop_msg}
            logger.warning(f"Loop detected ({loops}/{config.max_loops})")
            # reset so the injected message gets a fresh chance
            last_resp_hash = None
            continue

        last_resp_hash = resp_hash

        # yield message if there is content
        if response.has_content:
            yield {
                "type": "model",
                **response.get_content(),
                "elapsed": response.elapsed,
            }

        # no tool calls mean we should stop
        should_stop = not response.tool_calls

        # execute tool calls
        for tool_call in response.tool_calls:
            fn_start = time.monotonic()
            try:
                result = call_function(
                    config,
                    managers,
                    tool_call.name,
                    tool_call.args,
                    task.provenance.known,
                    task,
                    example_indices,
                    media_inputs,
                )
            except Exception as e:
                tool_call.error = str(e)
                result = f"Call to function {tool_call.name} returned an error:\n{e}"

                # log full tracback for debugging
                # import traceback
                #
                # traceback_str = "".join(traceback.format_exc())
                # logger.error(f"Full traceback:\n{traceback_str}")

            # functions return plain strings unless they have a structured result
            if isinstance(result, str):
                result = ToolCallResult(formatted=result)

            tool_call.result = result
            tool_call.elapsed = time.monotonic() - fn_start
            # where the items in its arguments come from, from the trace only
            provenance = task.provenance.record(managers, tool_call, messages)
            if config.show_limits:
                # shown in the app, and in the formatted result only for the model
                tool_call.limits = limits.usage()
                tool_call.result = result.model_copy(
                    update={
                        "formatted": f"{result.formatted}\n\n{tool_call.limits.format()}"
                    }
                )

            yield {
                "type": "tool",
                "id": tool_call.id,
                "name": tool_call.name,
                "args": tool_call.args,
                "result": result.model_dump(),
                "elapsed": tool_call.elapsed,
                "limits": tool_call.limits.model_dump() if tool_call.limits else None,
                "provenance": provenance,
            }

            if task.done(tool_call.name):
                # we are done
                should_stop = True

        # only log now to show also tool calls results
        logger.debug(format_response(response))

        can_give_feedback = config.feedback and retries < config.max_feedbacks

        if should_stop and not can_give_feedback:
            # done
            break

        elif not should_stop:  # and (choice.message.tool_calls or alternating):
            # not done yet
            continue

        elif not can_give_feedback:
            # no feedback possible, despite answer or cancel
            break

        # get latest output
        output = task.output(messages)
        if output is None or task.feedback_task is None:
            break

        # provide feedback
        try:
            inputs = []
            for message in messages:
                if message.role != "user":
                    continue
                c = message.content
                if isinstance(c, str):
                    inputs.append(c)
                if isinstance(c, list):
                    text = "".join(part.get("text", "") for part in c if part.get("type") == "text")
                    inputs.append(text)

            feedback = generate_feedback(
                task.feedback_task,
                inputs,
                output,
                config,
                managers,
                feedback_kg_notes or kg_notes or {},
                feedback_notes or notes or [],
                example_indices,
                logger,
                custom_model,
            )
        except Exception as e:
            error = {
                "content": f"Failed to generate feedback:\n{e}",
                "reason": "feedback",
            }
            logger.error(format_error(**error))
            break

        # the trace behind the feedback is kept with its message
        messages.append(
            Message(
                name="feedback",
                role="user",
                content=format_feedback(feedback),
                trace=feedback.trace,
            )
        )
        yield {
            "type": "feedback",
            "status": feedback.status,
            "feedback": feedback.feedback,
        }

        if feedback.status == "done":
            break

        # if not done, continue
        retries += 1
        # reset loop detection
        last_resp_hash = None

    output = task.output(messages)

    out_msg = Message(
        role="output",
        content="No output"
        if output is None
        else output.get("formatted", json.dumps(output, indent=2)),
    )
    logger.info(format_message(out_msg))

    end = time.monotonic()
    output = {
        "type": "output",
        "task": task_name,
        "output": output,
        "elapsed": end - limits.start,
        "error": error,
        "messages": [message.model_dump() for message in messages],
        "provenance": task.provenance.state.model_dump(),
    }

    if yield_output:
        yield output

    return output
