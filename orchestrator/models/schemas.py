from pydantic import BaseModel, Field
from typing import Optional


class TaskRequirement(BaseModel):
    """Per-task target scores, all on a 0-5 scale (0 = not needed at all,
    5 = critical for this task), one for every capability column in the
    Excel matrix."""
    cost: int = Field(ge=0, le=5, description="0=cost irrelevant, 5=must be free/cheapest option")
    tone: int = Field(ge=0, le=5, description="0=tone doesn't matter, 5=highly conversational needed")
    media_richness: int = Field(ge=0, le=5, description="0=text only, 5=heavy visual/animation")
    speed: int = Field(ge=0, le=5, description="0=latency irrelevant, 5=needs to be fast")
    accuracy: int = Field(ge=0, le=5, description="0=rough draft ok, 5=must be precise")
    privacy: int = Field(ge=0, le=5, description="0=no privacy concern, 5=sensitive data involved")
    creativity: int = Field(ge=0, le=5, description="0=formulaic, 5=needs original/creative output")
    coding_capability: int = Field(ge=0, le=5, description="0=not a code task, 5=complex code needed")
    reliability: int = Field(ge=0, le=5, description="0=experimental ok, 5=must be consistent")
    structured_output: int = Field(ge=0, le=5, description="0=free-form ok, 5=strict schema needed")
    domain_versatility: int = Field(ge=0, le=5, description="0=narrow/simple, 5=needs broad knowledge")
    safety_compliance: int = Field(ge=0, le=5, description="0=low stakes, 5=must be compliant/safe")
    context_handling: int = Field(ge=0, le=5, description="0=short context fine, 5=needs long context")
    text_generation: int = Field(ge=0, le=5, description="0=no text needed, 5=heavy text generation")
    image_generation: int = Field(ge=0, le=5, description="0=no images, 5=core image task")
    real_time_info_access: int = Field(ge=0, le=5, description="0=static info fine, 5=needs live data")


class TaskMsg(BaseModel):
    task_id: str
    task_name: str
    description: str
    requirements: TaskRequirement

    assigned_model: Optional[str] = None
    match_score: Optional[float] = None
    output: Optional[str] = None