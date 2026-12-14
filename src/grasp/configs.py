from typing import Any, Literal
from enum import Enum

from pydantic import BaseModel, Field, conlist, model_validator


class Modality(str, Enum):
    TEXT = "text"
    IMAGE = "image"
    AUDIO = "audio"
    GRASP = "grasp"


class KgInfo(BaseModel):
    prefixes: dict[str, str] | None = None
    description: str | None = None
    endpoint: str | None = None
    headers: dict[str, str] | None = None
    params: dict[str, str] | None = None
    # SPARQL server behind the endpoint
    backend: Literal["qlever", "other"] = "qlever"


class IndexConfig(BaseModel):
    # search params overriding the ones persisted with the index; only fields
    # set here override, and they are validated against the index type on load
    params: dict[str, Any] | None = None


# an index referred to by its type, e.g. entities, properties, literals
class TypedIndexConfig(IndexConfig):
    type: Literal["auto", "fuzzy", "embedding", "keyword"]

    @model_validator(mode="before")
    @classmethod
    def from_type(cls, data: Any) -> Any:
        # a plain index type string stays valid
        return {"type": data} if isinstance(data, str) else data


# an additional index referred to by its name in indices.yaml
class NamedIndexConfig(IndexConfig):
    name: str

    @model_validator(mode="before")
    @classmethod
    def from_name(cls, data: Any) -> Any:
        # a plain index name stays valid
        return {"name": data} if isinstance(data, str) else data


# an example index referred to by its directory
class ExamplesConfig(IndexConfig):
    path: str

    @model_validator(mode="before")
    @classmethod
    def from_path(cls, data: Any) -> Any:
        # a plain directory stays valid
        return {"path": data} if isinstance(data, str) else data


class ShapeConfig(BaseModel):
    # larger classes are profiled from a sample of this many instances,
    # drawn as this many evenly spread windows
    max_profile_instances: int = 100_000
    profile_windows: int = 10
    # ORDER BY makes the windows well-defined; engines with a stable order like
    # QLever can skip it (and must for billions of instances)
    ordered_samples: bool = True
    # shapes computed on request and kept in memory
    cache_size: int = 256
    max_targets_per_property: int = 5
    min_property_share: float = 0.01
    min_target_share: float = 0.01
    sparql_result_max_rows: int = 5_000_000
    request_timeout: float | tuple[float, float] = (6.0, 30.0)
    read_timeout: float = 10.0


class KgConfig(BaseModel):
    kg: str
    entities: TypedIndexConfig | None = Field(
        default_factory=lambda: TypedIndexConfig(type="fuzzy")
    )
    properties: TypedIndexConfig | None = Field(
        default_factory=lambda: TypedIndexConfig(type="embedding")
    )
    literals: TypedIndexConfig | None = Field(
        default_factory=lambda: TypedIndexConfig(type="auto")
    )
    classes: TypedIndexConfig | None = Field(
        default_factory=lambda: TypedIndexConfig(type="auto")
    )
    shapes: ShapeConfig | None = Field(default_factory=ShapeConfig)
    notes_file: str | None = None
    examples: ExamplesConfig | None = None

    # kg info
    info: KgInfo | None = None

    # additional indices to load
    # built via search-rdf and exposed
    # via $GRASP_INDEX_DIR/{kg}/indices.yaml
    indices: list[NamedIndexConfig] = []


class ModelConfig(BaseModel):
    seed: int | None = None

    # model parameters
    model: str = "gpt-6.1-sol"
    model_provider: Literal[
        "openai/completions",
        "openai/responses",
        "anthropic",
    ] = "openai/responses"
    model_endpoint: str | None = None
    model_api_key: str | None = Field(default=None, exclude=True)
    model_timeout: float = 120.0

    # any additional inference parameters
    model_kwargs: dict[str, Any] = {}

    # important inference parameters, supported by almost
    # all providers and models
    parallel_tool_calls: bool = False
    tool_choice: Literal["auto", "required"] = "auto"
    max_completion_tokens: int = 8192  # 8k, leaves enough space for reasoning models
    num_retries: int = 2


class JudgeConfig(ModelConfig):
    # optional knowledge graph; required when judge evaluation is run with
    # --fix-formatted so that SPARQL queries can be executed and selections
    # recomputed during reformatting
    knowledge_graph: KgConfig | None = None


class LLMConfig(ModelConfig):
    modality: list[Modality]
    description: str


class AudioCaptionConfig(BaseModel):
    model: str = "MU-NLPC/whisper-tiny-audio-captioning"
    device: str | None = None
    max_new_tokens: int = Field(default=100, ge=1, le=256)
    # API errors propagate by default; do not silently mask failures.
    fallback_on_error: bool = False


class GraspConfig(BaseModel):
    # function set, notes, and knowledge graphs
    fn_set: Literal[
        "base",
        "search",
        "search_extended",
        "search_filter",
        "search_constraints",
        "all",
    ] = "all"
    notes_file: str | None = None

    seed: int | None = None

    knowledge_graphs: list[KgConfig] = [KgConfig(kg="wikidata")]

    models: list[LLMConfig] = []
    default_model: str = "grasp"

    # for embedding indices and example indices
    embedding_model: str = "Qwen/Qwen3-Embedding-0.6B"
    clip_model: str = "hf-hub:laion/CLIP-ViT-B-32-laion2B-s34B-b79K"
    # Local audio captioning fallback, disabled by default so analyze() is only
    # available when vision/audio models (or an explicit audio_caption) are configured.
    audio_caption: AudioCaptionConfig | None = None

    # optional task specific parameters
    # map[task_name, map[param_name, param_value]]
    task_kwargs: dict[str, dict[str, Any]] = {}

    # sparql query timeouts
    sparql_connection_timeout: float = 6.0
    sparql_query_timeout: float = 30.0
    sparql_read_timeout: float = 10.0

    # kg function parameters
    search_k: int = 10
    # maximum page number allowed for search pagination
    search_max_pages: int = 10
    # 10 total rows, 5 top and 5 bottom
    execute_max_rows: int = 10
    # same for columns
    execute_max_columns: int = 10
    # 10 total results, 10 top
    list_k: int = 10
    # properties per page of a class shape
    shape_k: int = 10
    # force that all IRIs used in a SPARQL query
    # were previously seen
    know_before_use: bool = False

    # interaction parameters
    max_steps: int = 100
    # in seconds, one last step once reached (as for max_steps)
    max_time: float | None = None
    # used and remaining steps and time in function results
    show_limits: bool = True
    # how many times the model is allowed to repeat the same response
    # (loop) before we give up; each repetition counts as one loop
    max_loops: int = 1

    # example parameters
    num_examples: int = 3
    force_examples: str | None = None
    random_examples: bool = False

    # enable feedback loop
    feedback: bool = False
    max_feedbacks: int = 2
    # steps of the feedback task, with one it only gives its feedback,
    # with more it can also use the knowledge graph functions before
    feedback_max_steps: int = 1
    notes_only_for_feedback: bool = False
    load_user_input: bool = False
    answer_in_free_text: bool = False
    # maximum image dimension (longest side in pixels) before rescaling
    max_image_dimension: int = 1024

    @property
    def sparql_request_timeout(self) -> tuple[float, float]:
        return self.sparql_connection_timeout, self.sparql_query_timeout

    @property
    def get_default_model(self) -> LLMConfig:
        grasp_models = [m for m in self.models if "grasp" in m.modality]
        if not grasp_models:
            raise ValueError(
                "No GRASP model configured. Please add a model with modality including 'grasp'."
            )
        return grasp_models[0]

    @property
    def get_vision_models(self) -> list[LLMConfig]:
        return [m for m in self.models if "image" in m.modality]

    @property
    def get_audio_models(self) -> list[LLMConfig]:
        return [m for m in self.models if "audio" in m.modality]


class SpeechToTextConfig(BaseModel):
    model: str = "gpt-transcribe"
    model_endpoint: str | None = None
    model_api_key: str | None = Field(default=None, exclude=True)
    model_timeout: float = 30.0
    num_retries: int = 2
    # 2MB by default
    max_audio_bytes: int = 2 * 1024 * 1024
    rate_limit: int | None = None
    rate_limit_window: int = 60
    # ISO-639-1 language hint for the STT model; None lets it auto-detect
    language: str | None = None


class ServerConfig(GraspConfig):
    port: int = 6789
    max_connections: int = 10
    # generation is always time limited in the server
    max_time: float = 300
    # extra time for the last step before aborting
    grace_time: float = 120
    max_idle_time: int = 300
    log_outputs: str | None = None
    log_file: str | None = None
    share: str | None = None
    rate_limit: int | None = None
    rate_limit_window: int = 60
    speech_to_text: SpeechToTextConfig | None = None


class NotesConfig(GraspConfig):
    # additional parameters specific to taking notes with GRASP
    max_notes: int = 16
    max_note_length: int = 512
    num_rounds: int = 10


class NoteTakingConfig(NotesConfig):
    # optional model config for the note taking step;
    # if set, fully replaces the parent GraspConfig's model config
    # for note taking (parent fields are not inherited)
    note_taking_model: ModelConfig | None = None


class NotesFromSamplesInput(BaseModel):
    kg: str
    file: str


class NotesFromSamplesConfig(NoteTakingConfig):
    # files with task examples
    samples: conlist(NotesFromSamplesInput, min_length=1)  # type: ignore
    samples_per_round: int = 1
    samples_per_file: int | None = None
    ignore_ground_truth: bool = False
    # if True (default), run the task agent on each sample and take notes on its
    # trace; if False, give the note-taker only the samples (input + reference)
    # and let it explore the knowledge graphs itself on top of them
    run_agent: bool = True


class NotesFromOutputsConfig(NoteTakingConfig):
    # files with outputs only
    outputs: conlist(str, min_length=1)  # type: ignore
    outputs_per_round: int = 1
    outputs_per_file: int | None = None


class NotesFromExplorationConfig(NotesConfig):
    mode: Literal["functional", "structural"] = "structural"
    questions_per_round: int = 1


class NotesGenerateQuestionsConfig(NotesConfig):
    # soft per-round target, surfaced in the system prompt only;
    # generation only stops on the agent's stop call. With num_rounds
    # already on NotesConfig, this implicitly bounds the total via
    # num_rounds * questions_per_round.
    questions_per_round: int = 1
